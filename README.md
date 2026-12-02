# Kandinsky ImageSR 2.0 for ComfyUI

[English](README.en.md)

这是 Kandinsky ImageSR 2.0 的 ComfyUI fork，主要改进了本地模型加载和量化模型切换。支持原尺寸增强（×1）和 ×2、×4 放大。模型发布、命令行用法和基准测试见[上游仓库与原始 README](https://github.com/kandinskylab/kandinsky-image-sr#readme)。

## 安装

节点需要原生支持 BF16 的 NVIDIA CUDA 显卡。在 `ComfyUI/custom_nodes` 下运行以下命令。

```bash
git clone https://github.com/1lch2/ComfyUI-kandinsky-image-sr.git kandinsky-image-sr
cd kandinsky-image-sr
```

使用 ComfyUI 的 Python 环境安装依赖。下面的命令包含 INT8 和 W4A8 ConvRot 所需的依赖。

```bash
python -m pip install -e ".[convrot]"
```

Windows 便携版从同一目录用 `uv` 安装依赖。

```powershell
uv pip install --python ..\..\..\python_embeded\python.exe -e '.[convrot]'
```

## 模型与用法

加载节点固定读取 `ComfyUI/models/kandinsky-image-sr`。以 INT8 ConvRot 为例，目录结构如下。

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

从基础模型获取 `model_index.json`、`transformer/config.json` 和 `vae/`，把已有的 INT8 ConvRot 权重放到目录顶层即可复用。使用 BF16 时，把原始 Transformer 权重放在 `transformer/`。使用量化模型时，目录中只放一份 GGUF、ConvRot 或 FP8 Transformer。 [基础模型](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/main) · [INT8 ConvRot 权重](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) · [其他格式的目录说明](comfyui/README.md#models)

重启 ComfyUI，打开示例工作流，在 **Load Image** 选择输入图片，在 **Upscale with Kandinsky ImageSR 2.0** 选择倍率和 `creativity`（0–8，默认 4）。旧工作流还保存着模型路径时，重新添加 **Load Kandinsky ImageSR 2.0** 节点并接回模型输出。 [示例工作流](comfyui/example_workflows/Kandinsky%20ImageSR%202.0%20-%20INT8%20ConvRot.json)

## 节点改动

- 仓库根目录提供 ComfyUI 节点入口，克隆到 `custom_nodes` 后即可被发现。
- 加载节点自动从固定目录读取模型和量化权重，界面移除了模型名称和权重路径输入。
- Triton 不可用时，节点跳过可选编译并继续推理。
- 修复 ConvRot 权重在 ComfyUI 统计显存和卸载时触发的 `Cannot set version_counter for inference tensor`，避免切换到内置 DAT 放大模型时中断。
