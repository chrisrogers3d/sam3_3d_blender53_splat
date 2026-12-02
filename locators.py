"""Locators + oriented boxes for segmented splats.

fit_box() is pure numpy; the Blender pieces (make_locator, the operator) are only defined
when bpy is importable.
"""
import math

import numpy as np

try:
    import bpy
except ImportError:          # fit_box is usable outside Blender
    bpy = None


def fit_box(pos, weight=None, trim=1.0):
    """Oriented (about world Z) bounding box of a point set.

    Returns dict: centre (3,) weighted centroid; yaw (rad, in (-pi/2, pi/2]) from a 2D PCA of XY;
    box_centre (3,) world-space centre of the box; half (3,) half extents along the yaw-rotated
    axes (local X, local Y, world Z), from the trim / (100 - trim) percentiles.
    """
    pos = np.asarray(pos, np.float64).reshape(-1, 3)
    n = len(pos)
    if n == 0:
        z = np.zeros(3)
        return {"centre": z, "yaw": 0.0, "box_centre": z.copy(), "half": z.copy()}
    if weight is None:
        w = np.ones(n)
    else:
        w = np.clip(np.asarray(weight, np.float64).reshape(-1), 0.0, None)
        if len(w) != n or not np.isfinite(w).all() or w.sum() <= 0:
            w = np.ones(n)
    centre = (pos * w[:, None]).sum(axis=0) / w.sum()

    yaw = 0.0
    if n >= 3:
        d = pos[:, :2] - centre[:2]
        cov = (d * w[:, None]).T @ d / w.sum()
        if np.isfinite(cov).all() and (abs(cov[0, 1]) > 1e-18 or abs(cov[0, 0] - cov[1, 1]) > 1e-18):
            yaw = 0.5 * math.atan2(2.0 * cov[0, 1], cov[0, 0] - cov[1, 1])   # major axis angle
            # normalise into (-pi/2, pi/2]
            if yaw <= -math.pi / 2 + 1e-12:
                yaw += math.pi
            elif yaw > math.pi / 2:
                yaw -= math.pi

    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])    # columns = box axes in world
    local = pos @ R
    t = float(np.clip(trim, 0.0, 49.0))
    lo = np.percentile(local, t, axis=0)
    hi = np.percentile(local, 100.0 - t, axis=0)
    return {
        "centre": centre,
        "yaw": float(yaw),
        "box_centre": R @ ((lo + hi) * 0.5),
        "half": (hi - lo) * 0.5,
    }


if bpy is not None:
    from mathutils import Matrix, Vector

    from . import splatio

    LOC_COLLECTION = "SAM3 Locators"

    def parent_keep_world(child, parent_world_matrix, parent):
        """Parent child to parent keeping the child's world transform, without depsgraph reliance.

        The child's world matrix is taken from matrix_basis if it has no parent yet (the case after
        assigning matrix_world on an unparented object); otherwise from matrix_world.
        """
        world = child.matrix_basis.copy() if child.parent is None else child.matrix_world.copy()
        child.parent = parent
        child.parent_type = "OBJECT"
        child.matrix_parent_inverse = Matrix(parent_world_matrix).inverted_safe()
        child.matrix_basis = world

    def _get_collection(context, name):
        col = bpy.data.collections.get(name)
        if col is None:
            col = bpy.data.collections.new(name)
        if col.name not in context.scene.collection.children and \
                not any(col.name in c.children for c in bpy.data.collections) and \
                col not in context.scene.collection.children_recursive:
            context.scene.collection.children.link(col)
        return col

    def _get_empty(name, col):
        ob = bpy.data.objects.get(name)
        if ob is None or ob.type != "EMPTY":
            ob = bpy.data.objects.new(name, None)
        if ob.name not in col.objects:
            col.objects.link(ob)
        return ob

    def make_locator(context, name, fit, collection_name=LOC_COLLECTION):
        """Create/reuse `<name>_loc` (plain axes) and `<name>_bbox` (cube, parented to the locator)."""
        col = _get_collection(context, collection_name)
        loc = _get_empty(name + "_loc", col)
        bbox = _get_empty(name + "_bbox", col)

        rot = Matrix.Rotation(float(fit["yaw"]), 4, "Z")
        loc_world = Matrix.Translation(Vector(fit["centre"])) @ rot
        half = [max(float(h), 1e-4) for h in fit["half"]]
        # fit["box_centre"] is already in world space
        bbox_world = Matrix.Translation(Vector(fit["box_centre"])) @ rot @ Matrix.Diagonal(Vector((*half, 1.0)))

        loc.parent = None
        bbox.parent = None
        loc.empty_display_type = "PLAIN_AXES"
        bbox.empty_display_type = "CUBE"
        bbox.empty_display_size = 1.0
        loc.matrix_world = loc_world
        bbox.matrix_world = bbox_world
        parent_keep_world(bbox, loc_world, loc)
        return loc, bbox

    class SPLATSAM_OT_locators(bpy.types.Operator):
        bl_idname = "splat_sam3.locators"
        bl_label = "Add Locators + Boxes"
        bl_description = "Create an Empty locator and an oriented bounding-box Empty for each segment (or instance)"
        bl_options = {"REGISTER", "UNDO"}

        which: bpy.props.EnumProperty(
            name="Segments", default="ALL",
            items=[("ACTIVE", "Active", "Only the active segment"), ("ALL", "All", "Every segment")])
        per_instance: bpy.props.BoolProperty(
            name="Per Instance", default=True,
            description="One locator per connected instance when a segment has several")
        trim: bpy.props.FloatProperty(
            name="Trim %", default=1.0, min=0.0, max=20.0,
            description="Percentile trimmed from each side of the box so stray splats do not inflate it")

        @classmethod
        def poll(cls, context):
            ob = context.active_object
            return ob is not None and ob.type == "POINTCLOUD"

        def execute(self, context):
            obj = context.active_object
            pc = obj.data
            label = splatio.read_attr(pc, "sam3_label")
            if label is None:
                self.report({"ERROR"}, "No segmentation result (sam3_label) on this point cloud")
                return {"CANCELLED"}
            inst = splatio.read_attr(pc, "sam3_instance") if self.per_instance else None
            pos, _rgb, opacity, _sig = splatio.splat_arrays(obj)
            segs = obj.splat_sam3.segments
            if self.which == "ACTIVE":
                labels = [obj.splat_sam3.index] if 0 <= obj.splat_sam3.index < len(segs) else []
            else:
                labels = range(len(segs))

            made = 0
            for li in labels:
                m = label == li
                if not m.any():
                    continue
                seg_name = segs[li].name
                base = f"{obj.name}_{seg_name}"
                ids = []
                if inst is not None:
                    ids = [int(i) for i in np.unique(inst[m]) if i >= 0]
                if len(ids) > 1:
                    for i in ids:
                        mi = m & (inst == i)
                        fit = fit_box(pos[mi], opacity[mi], self.trim)
                        make_locator(context, f"{base}_{i + 1:02d}", fit)
                        made += 1
                else:
                    fit = fit_box(pos[m], opacity[m], self.trim)
                    make_locator(context, base, fit)
                    made += 1
            self.report({"INFO"}, f"Made {made} locator(s) + box(es)")
            return {"FINISHED"}

    classes = (SPLATSAM_OT_locators,)

    def register():
        for c in classes:
            bpy.utils.register_class(c)

    def unregister():
        for c in reversed(classes):
            bpy.utils.unregister_class(c)
else:
    classes = ()

    def register():
        pass

    def unregister():
        pass
