# Kandinsky ImageSR 2.0 for ComfyUI

Enhance images at their original resolution (1x) or upscale by 2x or 4x with
creativity levels 0 through 8. The workflow uses ComfyUI's `IMAGE` type for
input and output. ComfyUI manages GPU residency for the ImageSR transformer and VAE.

For video upscaling, see **Kandinsky 6.0 Video Super-Resolution**.
[Demo](https://huggingface.co/spaces/kandinskylab/Kandinsky-6.0-VSR-Demo) · [Model](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) · [GitHub](https://github.com/kandinskylab/kandinsky-video-sr)

## Install

The node requires a CUDA GPU with native bfloat16 support.

### ComfyUI Manager

In ComfyUI Manager, search for **Kandinsky ImageSR 2.0** (`kandinsky-imagesr`) and install it.
[Package on Comfy Registry](https://registry.comfy.org/nodes/kandinsky-imagesr).

Do not pick **nightly**: it clones the whole repository, where the extension lives in `comfyui/`,
so ComfyUI finds no `__init__.py` in `custom_nodes/kandinsky-imagesr/` and skips the extension.

Or install it with Comfy CLI.

```bash
comfy node registry-install kandinsky-imagesr
```

If the loader reports an older Diffusers version, run
`python -m pip install "diffusers>=0.41.0"` with ComfyUI's Python, then restart ComfyUI.

### Install from source

Run these commands from the ImageSR repository root using ComfyUI's Python.

```bash
python -m pip install -e .
cp -r comfyui /path/to/ComfyUI/custom_nodes/kandinsky-imagesr
```

## Run the example workflow

Restart ComfyUI after installation. Open [Kandinsky ImageSR 2.0](example_workflows/Kandinsky%20ImageSR%202.0.json)
and select an input in **Load Image**. Choose the scale and creativity in
**Upscale with Kandinsky ImageSR 2.0**. Level 4 is the model default and
uses a timestep of 0.05 at ×1.

## Models

**Load Kandinsky ImageSR 2.0** accepts the published Hugging Face model ID or an
absolute path to a local Diffusers bundle containing `model_index.json`. The
first run downloads the model when using a Hub ID. For local weights, enter the
local directory in the loader.

The published model ID supports all three scales. To pin the model for local use,
download the [BF16 bundle with baked modulation](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/44f95143faaac940723baba66e82ad01e8f0cba7)
and enter its local path in **model**. Use the same Python environment as ComfyUI.

```bash
hf download kandinskylab/Kandinsky-ImageSR-2.0 \
  --revision 44f95143faaac940723baba66e82ad01e8f0cba7 \
  --include model_index.json --include 'transformer/*' --include 'vae/*' \
  --local-dir ./imagesr-bf16
```

For the separately released GGUF, download the `Q8_0.gguf` file from
[Kandinsky ImageSR 2.0 GGUF](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF).
Set **model** to that repo ID and **transformer_weights** to the downloaded
file. The GGUF repository supplies the matching VAE and configuration.

For repeated work on a CUDA GPU, enable **compile_vae_decoder** to compile the
VAE decoder on the first image and reuse it on later executions. Add
**compile_dit** to compile the repeated transformer blocks. The optional
**compile_vae_encoder** gives higher throughput and can change fine detail.
Use **attention** to select the backend. **native** uses PyTorch SDPA.
**flash3** requires the `flash3` extra and a supported Hopper GPU.

The optional **transformer_weights** field accepts a local ImageSR GGUF file,
an INT8 or W4A8 ConvRot Safetensors file, or a TorchAO FP8 transformer directory. The Registry package includes the GGUF
loader. For a source install, use `pip install -e '.[gguf]'` for GGUF or
`pip install -e '.[fp8]'` for FP8. Keep the same base model in
the **model** field to supply the VAE and the pipeline settings.
Use the matching BF16 modulation bundle with weights exported from it.

### INT8 ConvRot

Update **Kandinsky ImageSR 2.0** to version **0.1.1** or newer in ComfyUI
Manager. Download the [INT8 ConvRot weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) and open the
[ConvRot workflow](example_workflows/Kandinsky%20ImageSR%202.0%20-%20INT8%20ConvRot.json).
In the loader, keep `kandinskylab/Kandinsky-ImageSR-2.0` in **model** and set
**transformer_weights** to the local Safetensors file. Choose ×1, ×2 or ×4
and a Creativity level from 0 to 8.

The Registry package includes Comfy Kitchen 0.2.42 or newer as a dependency.
For a source install, install the `convrot` extra with ComfyUI's Python.

```bash
python -m pip install -e '.[convrot]'
```

### W4A8 ConvRot

Install the node from source using the instructions above and install the
`convrot` extra in ComfyUI's Python environment. Download the
[W4A8 ConvRot weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot).
Open the ConvRot workflow and set **transformer_weights** to the local W4A8
Safetensors file. Keep `kandinskylab/Kandinsky-ImageSR-2.0` in **model**.
The checkpoint supports ×1, ×2 and ×4 with Creativity levels 0 through 8.

The transformer uses packed 4-bit weights and INT8 activations in its block
projections. The VAE runs in BF16. See the model card for memory and timings.

## H100 inference time

The standalone pipeline benchmark uses a 1024 × 1024 input, 25% overlap,
compiled DiT and VAE decoder, and FlashAttention-3. It used `t = 0.025` at ×1
and Creativity 4 at ×2 and ×4. Values are medians of three warmed runs
before PNG export.

| Weights | ×1 | ×2 | ×4 | ×4 peak PyTorch VRAM |
|---|---:|---:|---:|---:|
| BF16 with baked modulation | 0.172 s | 1.46 s | 4.04 s | 9.35 GiB |
| GGUF Q8_0 | 0.178 s | 1.52 s | 4.25 s | 5.92 GiB |

For ×4 from 2K to 8K, the paired standalone BF16 run took 19.56 s on one
H100 and 11.88 s on two H100s.
See the [full benchmark and compilation settings](https://github.com/kandinskylab/kandinsky-image-sr/blob/main/docs/optimizations.md#native-resolution-release).

## Publish to Comfy Registry

Create or select your team publisher at [Comfy Registry](https://registry.comfy.org)
and generate a publishing API key for that publisher. The package ID is
`kandinsky-imagesr`. Update the version in `comfyui/pyproject.toml` for every
subsequent release.

From this checkout, use Python 3.11 or newer to stage the standalone package.
The output directory includes the matching ImageSR runtime and the example
workflow.

```bash
python comfyui/prepare_registry.py /path/to/kandinsky-imagesr --publisher YOUR_PUBLISHER_ID
cd /path/to/kandinsky-imagesr
git init
git add .
git commit -m "Prepare Kandinsky ImageSR for Comfy Registry"
python -m pip install comfy-cli
comfy node publish
```

Paste the API key at the CLI prompt. See the
[official publishing guide](https://docs.comfy.org/registry/publishing).
