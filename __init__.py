"""ComfyUI custom nodes for Sperid Labs iris-360.

The model runs in its own isolated Python environment (torch 2.13 / transformers 5.15)
so the ComfyUI environment is not modified. Generation calls that environment through
a subprocess; the pure-geometry patch/perspective nodes run directly in ComfyUI.
"""
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
