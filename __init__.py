"""ComfyUI entry point for a source checkout in custom_nodes."""

__all__ = ["comfy_entrypoint"]


async def comfy_entrypoint():
    from .comfyui import comfy_entrypoint as create_extension

    return await create_extension()
