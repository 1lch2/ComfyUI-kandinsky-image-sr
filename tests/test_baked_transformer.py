from __future__ import annotations

import json

import pytest
import torch
from diffusers import AutoencoderKL
from diffusers.models.attention import AttentionModuleMixin
from diffusers.models.attention_dispatch import AttentionBackendName
from safetensors.torch import save_file

from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel, KandinskyImageSRPipeline
from kandinsky_image_sr.quantization import (
    GGUF_CONFIG,
    W4A8_FORMAT,
    _load_convrot_transformer,
    gguf_config,
    image_sr_linear_weights,
)


def tiny_baked_transformer(*, baked_visual_modulation: bool = False) -> KandinskyImageSRBakedTransformer3DModel:
    return KandinskyImageSRBakedTransformer3DModel(
        in_visual_dim=2,
        out_visual_dim=2,
        time_dim=8,
        patch_size=(1, 2, 2),
        model_dim=12,
        ff_dim=24,
        num_visual_blocks=1,
        axes_dims=(2, 2, 2),
        visual_cond=False,
        attention_type="regular",
        baked_timesteps=(0.1, 0.2),
        baked_latent_size=4,
        baked_visual_modulation=baked_visual_modulation,
    )


def model_inputs(timestep: float) -> dict[str, object]:
    return {
        "hidden_states": torch.randn(1, 1, 4, 4, 2),
        "encoder_hidden_states": None,
        "timestep": torch.tensor([timestep * 1000.0]),
        "pooled_projections": None,
        "visual_rope_pos": (torch.arange(1), torch.arange(2), torch.arange(2)),
        "text_rope_pos": None,
        "return_dict": False,
    }


def test_baked_transformer_round_trip_and_forward(tmp_path) -> None:
    model = tiny_baked_transformer().eval()
    model.time_embed_table.normal_()
    model.visual_transformer_blocks[0].xattn_bias_table.normal_()
    inputs = model_inputs(0.2)
    expected = model(**inputs)

    model.save_pretrained(tmp_path, safe_serialization=True)
    loaded = KandinskyImageSRBakedTransformer3DModel.from_pretrained(tmp_path).eval()
    actual = loaded(**inputs)

    torch.testing.assert_close(actual, expected)
    keys = set(loaded.state_dict())
    assert "time_embed_table" in keys
    assert "visual_transformer_blocks.0.xattn_bias_table" in keys
    assert not any("cross_attention" in key or key.startswith("text_") for key in keys)

    mixed = KandinskyImageSRBakedTransformer3DModel.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert mixed.time_embed_table.dtype == torch.float32
    assert mixed.visual_transformer_blocks[0].xattn_bias_table.dtype == torch.float32


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple Silicon MPS")
def test_baked_modulation_runs_under_mps_autocast(tmp_path) -> None:
    tiny_baked_transformer(baked_visual_modulation=True).save_pretrained(tmp_path, safe_serialization=True)
    model = KandinskyImageSRBakedTransformer3DModel.from_pretrained(tmp_path, dtype=torch.bfloat16).to("mps")
    inputs = model_inputs(0.1)
    inputs["hidden_states"] = inputs["hidden_states"].to("mps", torch.bfloat16)
    inputs["timestep"] = inputs["timestep"].to("mps")
    inputs["visual_rope_pos"] = tuple(position.to("mps") for position in inputs["visual_rope_pos"])
    with torch.inference_mode(), torch.autocast("mps", dtype=torch.bfloat16):
        output = model(**inputs)
    assert output.device.type == "mps"
    assert output.shape == inputs["hidden_states"].shape
    assert torch.isfinite(output.float()).all()


def test_baked_transformer_rejects_unavailable_timestep() -> None:
    model = tiny_baked_transformer().eval()
    with pytest.raises(ValueError, match="not baked"):
        model(**model_inputs(0.15))


@pytest.mark.parametrize("timestep", [0.1, 0.2])
def test_precomputed_timestep_matches_direct_transformer_lookup(timestep: float) -> None:
    model = tiny_baked_transformer().eval()
    model.time_embed_table.normal_()
    model.visual_transformer_blocks[0].xattn_bias_table.normal_()
    inputs = model_inputs(timestep)
    with torch.inference_mode():
        expected = model(**inputs)
        index = model._timestep_indices(inputs["timestep"])
        actual = model(**inputs, baked_timestep_indices=index)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_visual_modulation_table_round_trip(tmp_path) -> None:
    cls = KandinskyImageSRBakedTransformer3DModel
    model = tiny_baked_transformer(baked_visual_modulation=True)
    block = model.visual_transformer_blocks[0]
    table = torch.arange(144).view(2, 72).bfloat16()
    block.visual_modulation_table.copy_(table)
    model.save_pretrained(tmp_path, safe_serialization=True)

    loaded = cls.from_pretrained(tmp_path, dtype=torch.bfloat16)
    block = loaded.visual_transformer_blocks[0]
    assert loaded.config.baked_visual_modulation is True
    assert block.visual_modulation is None
    torch.testing.assert_close(block.visual_modulation_table, table)
    inputs = model_inputs(0.1)
    inputs["hidden_states"] = inputs["hidden_states"].bfloat16()
    with pytest.raises(ValueError, match="requires BF16 autocast"):
        loaded(**inputs)


def test_baked_bf16_pipeline_runs_on_cpu(tmp_path) -> None:
    transformer = tiny_baked_transformer(baked_visual_modulation=True)
    transformer.visual_transformer_blocks[0].visual_modulation_table.normal_(std=0.1)
    vae = AutoencoderKL(
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(8,) * 4,
        layers_per_block=1,
        latent_channels=2,
        norm_num_groups=4,
        sample_size=32,
    )
    timesteps = {"1": 0.1, "2": 0.1, "4": 0.2}
    pipeline = KandinskyImageSRPipeline(transformer, vae, tile_size=32, one_step_t_by_factor=timesteps)
    pipeline.save_pretrained(tmp_path, safe_serialization=True)
    loaded = KandinskyImageSRPipeline.from_pretrained(tmp_path, dtype=torch.bfloat16).to("cpu")

    image = torch.rand(1, 3, 5, 9)
    for scale in (1, 2, 4):
        output = loaded(image, upscale_factor=scale, output_type="pt").images
        assert output.device.type == "cpu"
        assert output.shape == (1, 3, 5 * scale, 9 * scale)
        assert torch.isfinite(output).all()


def test_convrot_load_preserves_tables_and_checks_the_base_config(tmp_path) -> None:
    pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.tensor import QuantizedTensor

    model = tiny_baked_transformer(baked_visual_modulation=True)
    model.visual_transformer_blocks[0].visual_modulation_table.fill_(3)
    model.visual_transformer_blocks[0].xattn_bias_table.fill_(0.125)
    model.save_config(tmp_path / "transformer")
    tensors = model.state_dict()
    name = min(image_sr_linear_weights(model))
    layer = name.removesuffix(".weight")
    tensors[name] = torch.zeros_like(tensors[name], dtype=torch.int8)
    tensors[f"{layer}.weight_scale"] = torch.ones(tensors[name].shape[0], 1)
    marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}
    tensors[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
    path = tmp_path / "convrot.safetensors"
    save_file(tensors, path, metadata={GGUF_CONFIG: gguf_config(model.config)})
    loaded = _load_convrot_transformer(str(tmp_path), path, torch.device("cpu"))
    assert isinstance(loaded.get_submodule(layer).weight, QuantizedTensor)
    with torch.inference_mode():
        assert isinstance(loaded.state_dict()[name], QuantizedTensor)
    block = loaded.visual_transformer_blocks[0]
    torch.testing.assert_close(
        block.visual_modulation_table, tensors["visual_transformer_blocks.0.visual_modulation_table"]
    )
    torch.testing.assert_close(block.xattn_bias_table, tensors["visual_transformer_blocks.0.xattn_bias_table"])

    incompatible = tmp_path / "incompatible.safetensors"
    save_file(tensors, incompatible, metadata={GGUF_CONFIG: "{}"})
    with pytest.raises(ValueError, match="matching ImageSR transformer configuration"):
        _load_convrot_transformer(str(tmp_path), incompatible, torch.device("cpu"))


def test_w4a8_round_trip_preserves_baked_tables_and_runs_on_cpu(tmp_path) -> None:
    pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.tensor import AsymW4A8Int8Layout, QuantizedTensor

    torch.manual_seed(0)
    config = dict(tiny_baked_transformer(baked_visual_modulation=True).config)
    config.update(model_dim=64, ff_dim=128, axes_dims=(2, 2, 4))
    model = KandinskyImageSRBakedTransformer3DModel.from_config(config).eval()
    model.time_embed_table.normal_()
    model.visual_transformer_blocks[0].xattn_bias_table.normal_()
    model.save_config(tmp_path / "transformer")
    tensors = model.state_dict()
    name = min(image_sr_linear_weights(model))
    layer = name.removesuffix(".weight")
    weight = tensors[name].to(torch.bfloat16)
    data, params = AsymW4A8Int8Layout.quantize(weight, group_size=16, convrot_groupsize=64)
    marker = {"format": W4A8_FORMAT, "convrot": True, "group_size": 16, "convrot_groupsize": 64}
    tensors[name] = data
    tensors[f"{layer}.weight_s_rel"] = params.scale
    tensors[f"{layer}.weight_s_channel"] = params.s_channel
    tensors[f"{layer}.weight_codebook"] = params.codebook
    tensors[f"{layer}.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
    path = tmp_path / "w4a8.safetensors"
    metadata = {GGUF_CONFIG: gguf_config(model.config)}
    save_file(tensors, path, metadata=metadata)

    loaded = _load_convrot_transformer(str(tmp_path), path, torch.device("cpu"))
    quantized_weight = loaded.get_submodule(layer).weight
    assert isinstance(quantized_weight, QuantizedTensor)
    reference = QuantizedTensor(data, "AsymW4A8Int8Layout", params)
    torch.testing.assert_close(quantized_weight.dequantize(), reference.dequantize())
    for name in ("time_embed_table", "visual_transformer_blocks.0.xattn_bias_table"):
        torch.testing.assert_close(loaded.state_dict()[name], tensors[name])
    inputs = model_inputs(0.1)
    inputs["hidden_states"] = inputs["hidden_states"].to(torch.bfloat16)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = loaded(**inputs)
    assert output.shape == (1, 1, 4, 4, 2)
    assert torch.isfinite(output).all()

    tensors[f"{layer}.weight_codebook"] = params.codebook[:8].clone()
    save_file(tensors, path, metadata=metadata)
    with pytest.raises(ValueError, match="Invalid W4A8 ConvRot"):
        _load_convrot_transformer(str(tmp_path), path, torch.device("cpu"))


def test_baked_transformer_switches_attention_backend() -> None:
    torch.manual_seed(0)
    model = tiny_baked_transformer().eval()
    model.time_embed_table.normal_()
    inputs = model_inputs(0.1)
    with torch.inference_mode():
        expected = model(**inputs)[0]
        model.set_attention_backend("_native_math")
        actual = model(**inputs)[0]

    backends = {
        module.processor._attention_backend for module in model.modules() if isinstance(module, AttentionModuleMixin)
    }
    assert backends == {AttentionBackendName._NATIVE_MATH}
    torch.testing.assert_close(actual, expected)
