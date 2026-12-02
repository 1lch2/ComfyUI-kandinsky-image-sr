"""ComfyUI nodes for Kandinsky ImageSR 2.0."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import folder_paths
import torch
from comfy import model_management, model_patcher
from comfy_api.latest import ComfyExtension, io
from diffusers import __version__ as diffusers_version
from diffusers.models.attention_dispatch import attention_backend
from packaging.version import Version
from torch.utils._triton import has_triton

from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.attention import AttentionBackend, configure_attention

MODEL_FOLDER = "kandinsky-image-sr"
ImageSRModel = io.Custom("KANDINSKY_IMAGESR_MODEL")


def _transformer_weights(bundle: Path) -> Path | None:
    weights = [path for path in bundle.iterdir() if path.suffix.lower() in {".gguf", ".safetensors"} and path.is_file()]
    fp8 = bundle / "transformer_fp8"
    if fp8.is_dir():
        weights.append(fp8)
    if len(weights) > 1:
        raise ValueError(f"Keep one quantized Transformer in the Kandinsky ImageSR model folder {bundle.name!r}.")
    return weights[0] if weights else None


@dataclass(frozen=True)
class LoadedImageSR:
    pipeline: KandinskyImageSRPipeline
    patcher: model_patcher.ModelPatcher


class LoadKandinskyImageSR(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LoadKandinskyImageSR",
            display_name="Load Kandinsky ImageSR 2.0",
            category="Kandinsky/ImageSR",
            inputs=[
                io.Boolean.Input("compile_vae_decoder", default=False, tooltip="Compile the decoder on the first run"),
                io.Boolean.Input(
                    "compile_vae_encoder",
                    default=False,
                    optional=True,
                    tooltip="Compile the VAE encoder on the first run",
                ),
                io.Boolean.Input(
                    "compile_dit", default=False, optional=True, tooltip="Compile the repeated transformer blocks"
                ),
                io.Combo.Input(
                    "attention",
                    options=[backend.value for backend in AttentionBackend],
                    default=AttentionBackend.NATIVE.value,
                    optional=True,
                    tooltip="PyTorch SDPA by default. Select FlashAttention-3 on a supported Hopper GPU",
                ),
            ],
            outputs=[ImageSRModel.Output("imagesr_model")],
        )

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def execute(
        cls,
        compile_vae_decoder: bool,
        compile_vae_encoder: bool = False,
        compile_dit: bool = False,
        attention: str = AttentionBackend.NATIVE.value,
    ) -> io.NodeOutput:
        if Version(diffusers_version) < Version("0.41.0"):
            raise RuntimeError(
                f"Kandinsky ImageSR requires Diffusers 0.41.0 or newer (found {diffusers_version}). "
                "Update Diffusers in ComfyUI's Python environment, then restart ComfyUI."
            )
        bundle = Path(folder_paths.models_dir) / MODEL_FOLDER
        if not (bundle / "model_index.json").is_file():
            raise FileNotFoundError(f"Place the Kandinsky ImageSR model files in {bundle} (missing model_index.json).")
        weights = _transformer_weights(bundle)
        device = model_management.get_torch_device()
        if device.type != "cuda":
            raise ValueError("Kandinsky ImageSR currently requires a CUDA device with bfloat16 support.")
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError(f"Kandinsky ImageSR requires native bfloat16 on {torch.cuda.get_device_name(device)}.")
        if (compile_vae_decoder or compile_vae_encoder or compile_dit) and not has_triton():
            logging.warning("Kandinsky ImageSR: Triton is unavailable. Running without compilation.")
            compile_vae_decoder = compile_vae_encoder = compile_dit = False
        if weights is not None:
            from kandinsky_image_sr.quantization import load_quantized_pipeline

            if weights.is_dir():
                model_management.free_memory(12 << 30, device)
                pipe = load_quantized_pipeline(str(bundle), weights, device)
            else:
                pipe = load_quantized_pipeline(str(bundle), weights, "cpu")
        else:
            pipe = KandinskyImageSRPipeline.from_pretrained(bundle, dtype=torch.bfloat16)
        # Diffusers also sets a process-wide default. Restore it for other ComfyUI models.
        with attention_backend():
            configure_attention(pipe.transformer, AttentionBackend(attention), device)
        if compile_vae_decoder:
            pipe.compile_vae_decoder()
        if compile_vae_encoder:
            pipe.compile_vae_encoder()
        if compile_dit:
            pipe.compile_transformer_blocks()
        module = torch.nn.ModuleDict({"transformer": pipe.transformer, "vae": pipe.vae})
        patcher = model_patcher.ModelPatcher(module, load_device=device, offload_device=torch.device("cpu"))
        return io.NodeOutput(LoadedImageSR(pipe, patcher))


class KandinskyImageSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KandinskyImageSRUpscale",
            display_name="Upscale with Kandinsky ImageSR 2.0",
            category="Kandinsky/ImageSR",
            inputs=[
                ImageSRModel.Input("imagesr_model"),
                io.Image.Input("image"),
                io.Combo.Input("scale", options=["x1", "x2", "x4"], default="x4"),
                io.Int.Input("creativity", default=4, min=0, max=8),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def execute(cls, imagesr_model: LoadedImageSR, image: torch.Tensor, scale: str, creativity: int) -> io.NodeOutput:
        factor = {"x1": 1, "x2": 2, "x4": 4}[scale]
        if factor not in imagesr_model.pipeline.upscale_factors:
            raise ValueError(f"Choose a model bundle that supports {scale}.")
        _, height, width, _ = image.shape
        output_pixels = height * width * factor**2
        # Reserve room for the tile activations and full-resolution blend buffers.
        memory_required = (4 << 30) + 32 * output_pixels
        model_management.load_models_gpu([imagesr_model.patcher], memory_required=memory_required, force_full_load=True)
        results = []
        for item in image.unbind(0):
            model_management.throw_exception_if_processing_interrupted()
            result = imagesr_model.pipeline(
                item.movedim(-1, 0), upscale_factor=factor, creativity=creativity, output_type="pt"
            )
            results.append(result.images.movedim(1, -1))
        output = results[0] if len(results) == 1 else torch.cat(results, dim=0)
        return io.NodeOutput(output.to(model_management.intermediate_device()))


class KandinskyImageSRExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [LoadKandinskyImageSR, KandinskyImageSRUpscale]


async def comfy_entrypoint() -> ComfyExtension:
    return KandinskyImageSRExtension()
