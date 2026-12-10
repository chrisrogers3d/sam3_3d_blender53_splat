bl_info = {
    "name": "SAM3 Splat Segmentation",
    "author": "Chris Rogers and Claude",
    "version": (0, 6, 0),
    "blender": (5, 3, 0),
    "location": "3D Viewport > Sidebar > SAM3 Splat",
    "description": "Segment Gaussian splat point clouds with SAM3 (via ComfyUI) from text or clicked points",
    "category": "Object",
}

try:
    import bpy  # noqa: F401
except ImportError:          # core / comfy / pngio are usable outside Blender
    bpy = None

if bpy is not None:
    if "ops" in locals():
        import importlib
        for _m in (pngio, plyio, export, core, cleanup, groundfill, comfy, splatio, props, draw, locators, ops, ui, keymap, about):  # noqa: F821
            importlib.reload(_m)
    else:
        from . import (about, cleanup, comfy, core, draw, export, groundfill, keymap, locators, ops, plyio, pngio, props,
                       splatio, ui)

    _modules = (about, props, draw, ops, locators, ui, keymap)

    def register():
        for m in _modules:
            m.register()

    def unregister():
        for m in reversed(_modules):
            m.unregister()
