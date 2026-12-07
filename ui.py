import bpy

from .ops import STATUS, fmt_elapsed


class SPLATSAM_UL_segments(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index=0):
        row = layout.row(align=True)
        row.prop(item, "color", text="")
        row.prop(item, "name", text="", emboss=False)
        npos = sum(p.positive for p in item.points)
        clicks = f"+{npos} -{len(item.points) - npos}"
        if item.mode == "POINTS":
            row.label(text=clicks)
        else:
            row.label(text=clicks if len(item.points) else "text", icon="FONT_DATA")


class _Base:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SAM3 Splat"


class SPLATSAM_PT_main(_Base, bpy.types.Panel):
    bl_label = "SAM3 Splat Segmentation"

    def draw_header(self, context):
        self.layout.operator("splat_sam3.about", text="", icon="INFO", emboss=False)

    def draw(self, context):
        lay = self.layout
        st = context.scene.splat_sam3
        obj = context.active_object
        lay.label(text="ComfyUI Server")
        row = lay.row(align=True)
        row.prop(st, "server", text="")
        row.operator("splat_sam3.check_server", text="", icon="URL")
        if obj is None or obj.type != "POINTCLOUD":
            lay.label(text="Select a splat (point cloud) object", icon="INFO")
            return
        d = obj.splat_sam3
        lay.label(text=f"{obj.name}: {len(obj.data.points):,} splats", icon="OUTLINER_OB_POINTCLOUD")
        lay.operator("splat_sam3.focus_click", icon="ZOOM_SELECTED")

        row = lay.row()
        row.template_list("SPLATSAM_UL_segments", "", d, "segments", d, "index", rows=3)
        col = row.column(align=True)
        col.operator("splat_sam3.segment_add", text="", icon="ADD")
        col.operator("splat_sam3.segment_remove", text="", icon="REMOVE")

        if 0 <= d.index < len(d.segments):
            s = d.segments[d.index]
            box = lay.box()
            box.row().prop(s, "mode", expand=True)
            if s.mode == "TEXT":
                box.prop(s, "text", text="")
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
            box.prop(s, "exclude", text="Not", icon="REMOVE")
            box.prop(s, "strays")
            row = box.row(align=True)
            row.prop(st, "show_hull", toggle=True, icon="MESH_ICOSPHERE")
            row.operator("splat_sam3.select_hull", icon="RESTRICT_SELECT_OFF")

        lay.separator()
        if STATUS["running"]:
            lay.progress(factor=STATUS["frac"],
                         text=f"{STATUS['msg'][:50]}  {fmt_elapsed(STATUS['elapsed'])}")
            lay.label(text="Esc in the viewport to cancel", icon="CANCEL")
        else:
            lay.operator("splat_sam3.run", icon="PLAY")
        last = STATUS.get("last")
        if last:
            head, body = lay.panel("splat_sam3_stats", default_closed=False)
            head.label(text=last.split(":", 1)[0][:40], icon="INFO")
            if body:
                for line in _wrap(last, 46):
                    body.label(text=line)


class SPLATSAM_PT_result(_Base, bpy.types.Panel):
    bl_label = "Result"
    bl_parent_id = "SPLATSAM_PT_main"

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return o is not None and o.type == "POINTCLOUD"

    def draw(self, context):
        lay = self.layout
        st = context.scene.splat_sam3
        row = lay.row(align=True)
        row.prop(st, "show_prompts", toggle=True)
        row.prop(st, "show_result", toggle=True)
        lay.prop(st, "show_strays")
        row = lay.row(align=True)
        row.prop(st, "overlay_size")
        row.prop(st, "overlay_max", text="Max")
        attrs = context.active_object.data.attributes
        has = attrs.get("sam3_label") is not None
        box = lay.box()
        box.use_property_split = True
        box.use_property_decorate = False
        box.prop(st, "cleanup")
        sub = box.column(align=True)
        sub.active = st.cleanup
        sub.prop(st, "voxel_ref")
        seg_ref = st.voxel_ref == "SEGMENT"
        sub.prop(st, "seg_voxel" if seg_ref else "voxel_frac")
        sub.prop(st, "fill_iters")
        sub.prop(st, "smooth")
        sub.prop(st, "min_island")
        box.prop(st, "stray_enclose")
        sub.prop(st, "click_bound")
        row = sub.row()
        row.active = st.click_bound
        row.prop(st, "bound_pad")
        box.prop(st, "instances")
        sub = box.column(align=True)
        sub.active = st.instances
        sub.prop(st, "inst_density" if seg_ref else "instance_voxel")
        row = box.row()
        row.enabled = attrs.get(".sam3_raw") is not None
        row.operator("splat_sam3.cleanup", icon="FILE_REFRESH")
        col = lay.column(align=True)
        col.label(text="Fix by hand (select in Edit Mode):")
        row = col.row(align=True)
        row.operator("splat_sam3.assign", text="Add Selection", icon="ADD").remove = False
        row.operator("splat_sam3.assign", text="Remove Selection", icon="REMOVE").remove = True
        col = lay.column(align=True)
        col.enabled = has
        col.operator("splat_sam3.select", icon="RESTRICT_SELECT_OFF")
        row = col.row(align=True)
        op = row.operator("splat_sam3.extract", text="Extract Active", icon="MOD_EXPLODE")
        op.which = "ACTIVE"
        op.remove = True
        op = row.operator("splat_sam3.extract", text="Extract All")
        op.which = "ALL"
        op.remove = True
        row = col.row(align=True)
        op = row.operator("splat_sam3.extract", text="Copy Active", icon="DUPLICATE")
        op.which = "ACTIVE"
        op.remove = False
        op = row.operator("splat_sam3.extract", text="Copy All")
        op.which = "ALL"
        op.remove = False
        if attrs.get("sam3_instance") is not None:
            row = col.row(align=True)
            op = row.operator("splat_sam3.extract", text="Extract Instances", icon="OUTLINER_OB_POINTCLOUD")
            op.which = "ACTIVE"
            op.per_instance = True
            op = row.operator("splat_sam3.extract", text="All Instances")
            op.which = "ALL"
            op.per_instance = True
        col.operator("splat_sam3.locators", icon="EMPTY_AXIS")
        row = col.row(align=True)
        row.operator("splat_sam3.clear_result", icon="X")
        row.operator("splat_sam3.open_workdir", icon="FILE_FOLDER")


class SPLATSAM_PT_settings(_Base, bpy.types.Panel):
    bl_label = "Settings"
    bl_parent_id = "SPLATSAM_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        lay = self.layout
        lay.use_property_split = True
        lay.use_property_decorate = False
        st = context.scene.splat_sam3
        col = lay.column(heading="View")
        col.prop(st, "focus_size")
        col = lay.column(heading="Crop")
        col.prop(st, "crop_mode")
        if st.crop_mode == "AUTO":
            col.prop(st, "crop_percentile")
        elif st.crop_mode == "BOX":
            col.prop(st, "box_object")
        col.prop(st, "alpha_min")
        col = lay.column(heading="Views")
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
        col = lay.column(heading="SAM3")
        col.prop(st, "confidence")
        col.prop(st, "min_frac")
        col.prop(st, "min_views")
        col.prop(st, "propagate")
        col.prop(st, "others_negative")
        col.prop(st, "backend")
        if st.backend == "NATIVE":
            col.prop(st, "native_model")
            col.prop(st, "native_refine")
        else:
            col.prop(st, "model_path")
        col.prop(st, "workdir")


def _wrap(text, n):
    out, cur = [], ""
    for w in text.split():
        if len(cur) + len(w) + 1 > n and cur:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


classes = (SPLATSAM_UL_segments, SPLATSAM_PT_main, SPLATSAM_PT_result, SPLATSAM_PT_settings)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
