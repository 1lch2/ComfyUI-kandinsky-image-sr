"""Export the ImageSR transformer as GGUF Q8_0 or Diffusers TorchAO FP8 Safetensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel
from kandinsky_image_sr.quantization import GGUF_ARCHITECTURE, GGUF_CONFIG, gguf_config


def export_gguf(source: Path, output: Path) -> None:
    import gguf

    cls = KandinskyImageSRBakedTransformer3DModel
    config = cls.load_config(source, subfolder="transformer")
    with torch.device("meta"):
        model = cls.from_config(config)
    quantizable = {
        f"{name}.weight"
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.startswith("visual_transformer_blocks.")
        and not any(key in name.split(".") for key in cls._keep_in_fp32_modules)
    }
    root = source / "transformer"
    index = root / "diffusion_pytorch_model.safetensors.index.json"
    shards = (
        sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if index.is_file()
        else ["diffusion_pytorch_model.safetensors"]
    )
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / output.name
        writer = gguf.GGUFWriter(path, GGUF_ARCHITECTURE, use_temp_file=True)
        writer.add_name("Kandinsky ImageSR 2.0 transformer")
        writer.add_string(GGUF_CONFIG, gguf_config(config))
        for shard in shards:
            with safe_open(root / shard, framework="pt", device="cpu") as state:
                names = state.keys()
                for name in names:
                    tensor = state.get_tensor(name)
                    if name in quantizable:
                        array = gguf.quantize(tensor.float().numpy(), gguf.GGMLQuantizationType.Q8_0)
                        writer.add_tensor(name, array, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                    else:
                        dtype = torch.float16 if tensor.dtype in (torch.float16, torch.bfloat16) else torch.float32
                        writer.add_tensor(name, tensor.to(dtype).numpy())
            print(f"Converted {shard}", flush=True)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        path.replace(output)


def export_fp8(source: Path, output: Path) -> None:
    from diffusers import TorchAoConfig
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, PerTensor

    config = TorchAoConfig(
        Float8DynamicActivationFloat8WeightConfig(granularity=PerTensor()),
        modules_to_not_convert=["visual_embeddings", "out_layer"],
    )
    model = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
        source, subfolder="transformer", dtype=torch.bfloat16, device_map={"": "cuda"}, quantization_config=config
    )
    with TemporaryDirectory(dir=output.parent) as temporary:
        path = Path(temporary) / output.name
        model.save_pretrained(path, safe_serialization=True, max_shard_size="20GB")
        path.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=("q8_0", "fp8"))
    parser.add_argument("--source", type=Path, required=True, help="Local Diffusers ImageSR snapshot")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.format == "q8_0":
        if args.output.suffix.lower() != ".gguf":
            parser.error("q8_0 requires a .gguf output file")
        export_gguf(args.source, args.output)
    else:
        export_fp8(args.source, args.output)


if __name__ == "__main__":
    main()
