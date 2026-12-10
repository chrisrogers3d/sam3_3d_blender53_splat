import json

import bpy

from .ops import STATUS, fmt_elapsed, lights_on, lights_targets, removed_objects, stat_lines


class SPLATSAM_UL_segments(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index=0):
        row = layout.row(align=True)
        sw = row.row()
        sw.ui_units_x = 1.2
        sw.prop(item, "color", text="")
        row.prop(item, "name", text="", emboss=False)
        if item.locked:
            row.label(text="", icon="LOCKED")
        npos = sum(p.positive for p in item.points)
        clicks = f"+{npos} -{len(item.points) - npos}"
        if item.mode == "POINTS":
            row.label(text=clicks)
        else:
            row.label(text=clicks if len(item.points) else "text", icon="FONT_DATA")


class SPLATSAM_UL_stats(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index=0):
        layout.label(text=item.name)


class _Base:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3 Splat"


def _pc(context):
    o = context.active_object
    return o is not None and o.type == "POINTCLOUD"


def _active_segment(context):
    d = context.active_object.splat_sam3
    return d, (d.segments[d.index] if 0 <= d.index < len(d.segments) else None)


class _Child(_Base):
    bl_parent_id = "SPLATSAM_PT_main"
    bl_icon = "NONE"

    @classmethod
    def poll(cls, context):
        return _pc(context)

    def draw_header(self, context):
        self.layout.label(text="", icon=self.bl_icon)


class SPLATSAM_PT_main(_Base, bpy.types.Panel):
    bl_label = "SAM3 Splat Segmentation"

    def draw_header_preset(self, context):
        self.layout.operator("splat_sam3.about", text="", icon="INFO", emboss=False)

    def draw(self, context):
        lay = self.layout
        if not _pc(context):
            lay.label(text="Select a splat (point cloud) object", icon="INFO")
            return
        obj = context.active_object
        lay.label(text=f"{obj.name}: {len(obj.data.points):,} splats", icon="OUTLINER_OB_POINTCLOUD")
        lay.operator("splat_sam3.focus_click", icon="ZOOM_SELECTED")


class SPLATSAM_PT_segments(_Child, bpy.types.Panel):
    bl_label = "Segments"
    bl_icon = "OUTLINER_COLLECTION"
    bl_order = 0

    def draw(self, context):
        lay = self.layout
        st = context.scene.splat_sam3
        d, s = _active_segment(context)

        row = lay.row()
        row.template_list("SPLATSAM_UL_segments", "", d, "segments", d, "index", rows=3)
        col = row.column(align=True)
        col.operator("splat_sam3.segment_add", text="", icon="ADD")
        col.operator("splat_sam3.segment_remove", text="", icon="REMOVE")

        if s is not None:
            box = lay.box()
            row = box.row(align=True)
            sw = row.row()
            sw.ui_units_x = 1.6
            sw.prop(s, "color", text="")
            row.prop(s, "name", text="")
            row.prop(s, "locked", text="", icon="LOCKED" if s.locked else "UNLOCKED")
            if s.locked:
                box.label(text="Result kept: Segment Splat skips this prompt", icon="LOCKED")
            box.row().prop(s, "mode", expand=True)
            if s.mode == "TEXT":
                col = box.column(align=True)
                col.prop(s, "text", text="Positive", icon="ADD")
                col.prop(s, "exclude", text="Negative", icon="REMOVE")
            row = box.row(align=True)
            row.operator("splat_sam3.pick", icon="RESTRICT_SELECT_OFF",
                         text="Click Points" if s.mode == "POINTS" else "Helper Clicks")
            row.operator("splat_sam3.points_clear", text="", icon="TRASH")
            if s.mode == "TEXT":
                box.label(text="LMB adds a part   Ctrl+LMB removes one", icon="MOUSE_LMB")
            else:
                box.label(text="LMB +   Ctrl+LMB -   Backspace undo", icon="MOUSE_LMB")
                if STATUS["picking"]:
                    box.label(text="Finish: Right-click / Esc / Enter", icon="CHECKMARK")

        if STATUS["running"]:
            lay.progress(factor=STATUS["frac"],
                         text=f"{STATUS['msg'][:50]}  {fmt_elapsed(STATUS['elapsed'])}")
            lay.label(text="Esc in the viewport to cancel", icon="CANCEL")
        else:
            row = lay.row()
            row.scale_y = 1.6
            row.operator("splat_sam3.run", icon="PLAY")


class SPLATSAM_PT_stats(_Child, bpy.types.Panel):
    bl_label = ""
    bl_order = 1

    @classmethod
    def poll(cls, context):
        return _pc(context) and bool(STATUS.get("last"))

    def draw_header(self, context):
        last = STATUS.get("last") or ""
        icon = "ERROR" if last.startswith("Failed") else "TIME"
        self.layout.label(text="Stats: " + last.split(":", 1)[0][:40], icon=icon)

    def draw(self, context):
        lay = self.layout
        last = STATUS.get("last") or ""
        wm = context.window_manager
        lines = stat_lines(last)
        box = lay.box()
        if [i.name for i in wm.splat_sam3_stats] == lines:
            box.template_list("SPLATSAM_UL_stats", "", wm, "splat_sam3_stats", wm, "splat_sam3_stats_index",
                              rows=min(len(lines), 6), maxrows=6)
        else:                                   # stale or empty (e.g. after a file load): plain labels
            col = box.column(align=True)
            col.scale_y = 0.8
            for line in lines:
                col.label(text=line)
        row = lay.row()
        row.operator("splat_sam3.open_workdir", icon="FILE_FOLDER")


class SPLATSAM_PT_refine(_Child, bpy.types.Panel):
    bl_label = "Refine Result"
    bl_icon = "MOD_REMESH"
    bl_order = 2

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.use_property_decorate = False
        st = context.scene.splat_sam3
        attrs = context.active_object.data.attributes
        d, s = _active_segment(context)
        seg_ref = st.voxel_ref == "SEGMENT"

        box = lay.box()
        box.use_property_split = True
        box.use_property_decorate = False
        box.prop(st, "cleanup")
        col = box.column(align=True)
        col.active = st.cleanup
        col.prop(st, "voxel_ref")
        col.prop(st, "seg_voxel" if seg_ref else "voxel_frac")
        col.prop(st, "fill_iters")
        col.prop(st, "smooth")
        col.prop(st, "min_island")
        col.prop(st, "click_bound")
        row = col.row()
        row.active = st.click_bound
        row.prop(st, "bound_pad")

        box = lay.box()
        box.use_property_split = True
        box.use_property_decorate = False
        if s is not None:
            box.prop(s, "strays", text=f"Include Strays: {s.name}")
            col = box.column(align=True)
            col.active = s.strays
            col.prop(st, "stray_enclose")
            box.prop(st, "show_strays")
        else:
            box.label(text="Pick a segment", icon="INFO")

        box = lay.box()
        box.use_property_split = True
        box.use_property_decorate = False
        box.prop(st, "instances")
        col = box.column(align=True)
        col.active = st.instances
        col.prop(st, "inst_density" if seg_ref else "instance_voxel")

        row = lay.row()
        row.scale_y = 1.2
        row.enabled = attrs.get(".sam3_raw") is not None
        row.operator("splat_sam3.cleanup", icon="FILE_REFRESH")


class SPLATSAM_PT_hand(_Child, bpy.types.Panel):
    bl_label = "Edit Results"
    bl_icon = "RESTRICT_SELECT_OFF"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        lay = self.layout
        st = context.scene.splat_sam3
        attrs = context.active_object.data.attributes
        row = lay.row(align=True)
        row.prop(st, "show_hull", toggle=True, icon="MESH_ICOSPHERE")
        row.operator("splat_sam3.select_hull", icon="RESTRICT_SELECT_OFF")
        row = lay.row()
        row.enabled = attrs.get("sam3_label") is not None
        row.operator("splat_sam3.select", icon="RESTRICT_SELECT_OFF")
        col = lay.column(align=True)
        col.label(text="Select splats in Edit Mode, then:")
        row = col.row(align=True)
        row.operator("splat_sam3.assign", text="Add Selection", icon="ADD").remove = False
        row.operator("splat_sam3.assign", text="Remove Selection", icon="REMOVE").remove = True


class SPLATSAM_PT_fill(_Child, bpy.types.Panel):
    bl_label = "Ground Fill (experimental)"
    bl_icon = "MESH_GRID"
    bl_order = 5
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = False
        obj = context.active_object
        st = context.scene.splat_sam3
        todo = removed_objects(context, obj)
        col = lay.column()
        box = col.box().column(align=True)
        box.label(text=f"Repair ground in: {obj.name}", icon="POINTCLOUD_DATA")
        if todo:
            picked = any(o.select_get() for o in todo)
            box.label(text=f"Where this was removed{' (selected)' if picked else ''}:", icon="MOD_EXPLODE")
            for o in todo[:6]:
                box.label(text=o.name, icon="BLANK1")
            if len(todo) > 6:
                box.label(text=f"and {len(todo) - 6} more", icon="BLANK1")
        else:
            box.label(text="Nothing has been extracted from it yet.", icon="INFO")
            box.label(text="Extract an object, or select one that was.", icon="BLANK1")
        col.prop(st, "fill_margin")
        row = col.row(align=True)
        row.prop(st, "fill_shadow")
        sub = row.row(align=True)
        sub.enabled = st.fill_shadow
        sub.prop(st, "fill_shadow_level", text="")
        col.prop(st, "fill_recolor")
        col.prop(st, "fill_keep_junk")
        if len(todo) == 1:
            text = f"Fill under {todo[0].name}"
        elif todo:
            text = f"Fill under {len(todo)} objects"
        else:
            text = "Fill Ground"
        row = col.row()
        row.scale_y = 1.4
        row.enabled = bool(todo)
        op = row.operator("splat_sam3.fill_ground", text=text, icon="MESH_GRID")
        op.margin = st.fill_margin
        op.shadow = st.fill_shadow
        op.shadow_level = st.fill_shadow_level
        op.recolor = st.fill_recolor
        op.keep_junk = st.fill_keep_junk


class SPLATSAM_PT_extract(_Child, bpy.types.Panel):
    bl_label = "Extract"
    bl_icon = "MOD_EXPLODE"
    bl_order = 4

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = False
        obj = context.active_object
        st = context.scene.splat_sam3
        attrs = obj.data.attributes
        d, seg = _active_segment(context)
        has_inst = attrs.get("sam3_instance") is not None
        per_inst = has_inst and st.extract_split == "INSTANCE"
        keep = st.extract_keep

        col = lay.column()
        col.enabled = attrs.get("sam3_label") is not None
        col.row(align=True).prop(st, "extract_which", expand=True)
        row = col.row(align=True)
        row.enabled = has_inst
        row.prop(st, "extract_split", expand=True)
        row = col.row()
        row.prop(st, "extract_keep")
        row.prop(st, "extract_locator")

        verb = "Copy" if keep else "Extract"
        if st.extract_which == "ACTIVE":
            if seg is None:
                text = f"{verb} Active"
            elif per_inst:
                text = f"{verb} instances of {seg.name}"
                try:
                    k = json.loads(obj.get("sam3_pieces", "[]"))[d.index]
                    text = f"{verb} {k} instances of {seg.name}"
                except (ValueError, TypeError, IndexError):
                    pass
            else:
                text = f"{verb} {seg.name}"
        elif per_inst:
            text = f"{verb} all segments per instance"
        else:
            text = f"{verb} all {len(d.segments)} segments"
        row = col.row()
        row.scale_y = 1.4
        op = row.operator("splat_sam3.extract", text=text, icon="DUPLICATE" if keep else "MOD_EXPLODE")
        op.which = st.extract_which
        op.remove = not keep
        op.per_instance = per_inst
        op.locator = st.extract_locator

        col = lay.column(align=True)
        col.operator("splat_sam3.locators", icon="EMPTY_AXIS")
        col.separator()
        col.operator("splat_sam3.clear_result", icon="X")


class SPLATSAM_PT_display(_Child, bpy.types.Panel):
    bl_label = "Display"
    bl_icon = "OVERLAY"
    bl_order = 6
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        lay = self.layout
        st = context.scene.splat_sam3
        row = lay.row(align=True)
        row.prop(st, "show_prompts", toggle=True)
        row.prop(st, "show_result", toggle=True)
        row.prop(st, "show_hull", text="Click Hull", toggle=True)
        row = lay.row(align=True)
        row.prop(st, "overlay_size")
        row.prop(st, "overlay_max", text="Max")
        obj = context.active_object
        if obj and obj.type == "POINTCLOUD" and hasattr(obj.data, "type"):
            lay.label(text="Draw %s as:" % obj.name)
            lay.row(align=True).prop(obj.data, "type", expand=True)
        targets = lights_targets(context)
        on = bool(targets) and all(lights_on(o) for o in targets)
        row = lay.row(align=True)
        row.operator("splat_sam3.scene_lights", depress=on, icon="LIGHT")
        sub = row.row(align=True)
        sub.enabled = on
        sub.prop(st, "lights_amount", slider=True)
        row = lay.row(align=True)
        row.enabled = on
        row.prop(st, "lights_roughness", slider=True)
        row.prop(st, "lights_metallic", slider=True)
        row = lay.row(align=True)
        row.enabled = on
        sub = row.row(align=True)
        sub.enabled = bool(obj and obj.type == "POINTCLOUD" and obj.data.attributes.get("sam3_label"))
        sub.operator("splat_sam3.lights_surface", text="Set on Segment").scope = "SEGMENT"
        row.operator("splat_sam3.lights_surface", text="Set on Object").scope = "OBJECT"


class SPLATSAM_PT_settings(_Child, bpy.types.Panel):
    bl_label = "Settings"
    bl_icon = "PREFERENCES"
    bl_order = 7
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return True

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.use_property_decorate = False
        st = context.scene.splat_sam3

        def group(title, icon="NONE"):
            box = lay.box()
            box.use_property_split = True
            box.use_property_decorate = False
            box.label(text=title, icon=icon)
            return box.column()

        col = group("ComfyUI", "URL")
        row = col.row(align=True)
        row.prop(st, "server", text="")
        row.operator("splat_sam3.check_server", text="", icon="URL")
        col.prop(st, "backend")
        if st.backend == "NATIVE":
            col.prop(st, "native_model")
            col.prop(st, "native_refine")
        else:
            col.prop(st, "model_path")
        col.prop(st, "workdir")

        col = group("View")
        col.prop(st, "focus_size")

        col = group("Crop")
        col.prop(st, "crop_mode")
        if st.crop_mode == "AUTO":
            col.prop(st, "crop_percentile")
        elif st.crop_mode == "BOX":
            col.prop(st, "box_object")
        col.prop(st, "alpha_min")

        col = group("Views")
        col.prop(st, "n_azimuth")
        col.prop(st, "arc")
        row = col.row(align=True)
        row.prop(st, "elev_low")
        row.prop(st, "elev_high")
        col.prop(st, "top_view")
        col.prop(st, "resolution")
        col.prop(st, "splat_px")
        col.prop(st, "render_alpha")
        col.prop(st, "depth_tol")
        col.prop(st, "zoom")
        row = col.row()
        row.active = st.zoom
        row.prop(st, "zoom_pad")
        row = col.row(align=True)
        row.active = st.zoom
        row.prop(st, "grow_rounds")
        row.prop(st, "grow_touch")

        col = group("SAM3")
        col.prop(st, "confidence")
        col.prop(st, "min_frac")
        col.prop(st, "min_views")
        col.prop(st, "propagate")
        col.prop(st, "others_negative")


classes = (SPLATSAM_UL_segments, SPLATSAM_UL_stats, SPLATSAM_PT_main, SPLATSAM_PT_segments, SPLATSAM_PT_stats,
           SPLATSAM_PT_refine, SPLATSAM_PT_hand, SPLATSAM_PT_fill, SPLATSAM_PT_extract, SPLATSAM_PT_display,
           SPLATSAM_PT_settings)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
