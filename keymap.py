"""Hotkey for Zoom to Click (unassigned by default) and the add-on preferences that expose it."""
import bpy

IDNAME = "splat_sam3.focus_click"
_keymaps = []


def _find_kmi(kc, name="3D View"):
    km = kc.keymaps.get(name) if kc else None
    kmi = next((k for k in km.keymap_items if k.idname == IDNAME), None) if km else None
    return km, kmi


class SPLATSAM_Prefs(bpy.types.AddonPreferences):
    bl_idname = __package__

    def draw(self, context):
        lay = self.layout
        lay.label(text="Zoom to Click hotkey (works in the 3D viewport)")
        kc = context.window_manager.keyconfigs.user
        km, kmi = _find_kmi(kc)
        if kmi is None:
            lay.label(text="Not in the keymap yet: disable and re-enable the add-on", icon="ERROR")
            return
        import rna_keymap_ui
        rna_keymap_ui.draw_kmi([], kc, km, kmi, lay, 0)
        lay.label(text="Click the key field, then press the key you want. Panel buttons also take "
                       "Right-click > Assign Shortcut.", icon="INFO")


def register():
    bpy.utils.register_class(SPLATSAM_Prefs)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:                      # None when Blender runs in the background
        km = kc.keymaps.new(name="3D View", space_type="VIEW_3D")
        _keymaps.append((km, km.keymap_items.new(IDNAME, "NONE", "PRESS")))


def unregister():
    for km, kmi in _keymaps:
        km.keymap_items.remove(kmi)
    _keymaps.clear()
    bpy.utils.unregister_class(SPLATSAM_Prefs)
