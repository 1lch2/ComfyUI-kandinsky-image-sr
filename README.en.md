# Kandinsky ImageSR 2.0 for ComfyUI

[简体中文](README.md)

This ComfyUI fork of Kandinsky ImageSR 2.0 improves local model loading and switching between Kandinsky and other ComfyUI models. It supports native-resolution enhancement (×1) and ×2 or ×4 upscaling. See the [upstream repository and original README](https://github.com/kandinskylab/kandinsky-image-sr#readme) for model releases, command-line usage, and benchmarks.

## Install

The nodes require an NVIDIA CUDA GPU with native BF16 support. Run these commands from `ComfyUI/custom_nodes`.

```bash
git clone https://github.com/1lch2/ComfyUI-kandinsky-image-sr.git kandinsky-image-sr
cd kandinsky-image-sr
```

Install with ComfyUI’s Python. This command includes the INT8 and W4A8 ConvRot dependencies.

```bash
python -m pip install -e ".[convrot]"
```

For ComfyUI Windows Portable, use `uv` from the same directory.

```powershell
uv pip install --python ..\..\..\python_embeded\python.exe -e '.[convrot]'
```

## Models and usage

The loader reads `ComfyUI/models/kandinsky-image-sr`. An INT8 ConvRot installation looks like this:

```text
ComfyUI/models/kandinsky-image-sr/
├── model_index.json
├── transformer/
│   └── config.json
├── vae/
│   ├── config.json
│   └── diffusion_pytorch_model.safetensors
└── Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors
```

Get `model_index.json`, `transformer/config.json`, and `vae/` from the base model. Place an existing INT8 ConvRot file at the top level to reuse it. For BF16, put the original Transformer weights under `transformer/`. For quantized loading, keep a single GGUF, ConvRot, or FP8 Transformer in the model directory. [Base model](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/main) · [INT8 ConvRot weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) · [Other model formats](comfyui/README.md#models)

Restart ComfyUI and open the example workflow. Select an input in **Load Image**, then set the scale and `creativity` (0–8, default 4) in **Upscale with Kandinsky ImageSR 2.0**. If an older workflow still has model paths saved in the loader, replace **Load Kandinsky ImageSR 2.0** and reconnect its model output. [Example workflow](comfyui/example_workflows/Kandinsky%20ImageSR%202.0%20-%20INT8%20ConvRot.json)

## Node changes

- ComfyUI discovers the nodes from the root of the repository when cloned into `custom_nodes`.
- The loader finds the model and quantized weights in the fixed model directory, with the model name and weight path fields removed.
- The loader skips optional compilation when Triton is unavailable and continues inference.
- ConvRot weights can be sized and offloaded by ComfyUI without triggering `Cannot set version_counter for inference tensor` when switching to a built-in DAT upscaler.
