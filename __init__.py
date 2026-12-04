"""ComfyUI entry point for installs from a Git checkout."""

import sys
from pathlib import Path


async def comfy_entrypoint():
    # Make the runtime in this checkout available without an editable install.
    source_path = str(Path(__file__).resolve().parent / "src")
    sys.path.insert(0, source_path)
    try:
        from .comfyui import comfy_entrypoint as create_extension
    finally:
        sys.path.remove(source_path)
    return await create_extension()
