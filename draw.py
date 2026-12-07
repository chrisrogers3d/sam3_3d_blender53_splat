"""Viewport overlay: prompt points (green +, red -) and labelled splat points by segment colour."""
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

_handle = None
_cache = {}          # object name -> (key, batch)


def invalidate():
    _cache.clear()


def _shader(name, fallback):
    try:
        return gpu.shader.from_builtin(name)
    except (ValueError, TypeError):
        return gpu.shader.from_builtin(fallback)


def _result_batch(obj, settings, shader):
    pc = obj.data
    a = pc.attributes.get("sam3_label")
    if a is None:
        return None
    key = (pc.session_uid, len(pc.points), settings.overlay_max, settings.show_strays,
           tuple(tuple(s.color) for s in obj.splat_sam3.segments))
    hit = _cache.get(obj.name)
    if hit and hit[0] == key:
        return hit[1]
    from .splatio import read_attr
    lab = read_attr(pc, "sam3_label")
    idx = np.nonzero(lab >= 0)[0]
    if len(idx) > settings.overlay_max:
        idx = np.random.default_rng(0).choice(idx, settings.overlay_max, replace=False)
    segs = obj.splat_sam3.segments
    pal = np.array([tuple(s.color) + (1.0,) for s in segs] or [(1, 1, 1, 1)], np.float32)
    pos = read_attr(pc, "position")[idx].astype(np.float32)
    col = pal[np.clip(lab[idx], 0, len(pal) - 1)]
    kind = read_attr(pc, ".sam3_stray") if settings.show_strays else None
    if kind is not None:
        col[kind[idx] == 1] = (1.0, 1.0, 1.0, 1.0)
        col[kind[idx] == 2] = (1.0, 0.1, 0.9, 1.0)
    batch = batch_for_shader(shader, "POINTS", {"pos": pos, "color": col}) if len(idx) else None
    _cache[obj.name] = (key, batch)
    return batch


def click_hull(points):
    """Convex hull of object-local points. Returns (line vertices (2m,3) float32,
    planes (k,4): n.p + d <= 0 inside) or None with fewer than 4 points or a flat set."""
    import bmesh
    if len(points) < 4:
        return None
    bm = bmesh.new()
    try:
        for p in points:
            bm.verts.new(p)
        bmesh.ops.convex_hull(bm, input=list(bm.verts))
        if not len(bm.faces):
            return None
        bm.normal_update()
        lines = np.array([tuple(v.co) for e in bm.edges for v in e.verts], np.float32)
        planes = np.array([tuple(f.normal) + (-f.normal.dot(f.verts[0].co),) for f in bm.faces], np.float64)
    finally:
        bm.free()
    c = np.append(np.mean(np.array(points, np.float64), axis=0), 1.0)
    planes[planes @ c > 0] *= -1                       # normals point outwards
    return lines, planes


_hull_cache = {}


def _hull_lines(seg):
    pts = tuple(tuple(p.co) for p in seg.points if p.positive)
    if _hull_cache.get("key") != pts:
        _hull_cache["key"] = pts
        try:
            h = click_hull(pts)
        except Exception:
            h = None
        _hull_cache["lines"] = None if h is None else h[0]
    return _hull_cache["lines"]


def _draw():
    ctx = bpy.context
    obj = ctx.active_object
    if obj is None or obj.type != "POINTCLOUD" or ctx.scene is None:
        return
    st = ctx.scene.splat_sam3
    data = obj.splat_sam3
    rv3d = getattr(ctx.space_data, "region_3d", None)
    if rv3d is None:
        return
    # drawn in POST_PIXEL (after splat viewers that composite in screen space) with the
    # 3D projection loaded back in
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("ALPHA")
    gpu.matrix.push_projection()
    gpu.matrix.push()
    gpu.matrix.load_projection_matrix(rv3d.perspective_matrix)
    gpu.matrix.load_identity()
    gpu.matrix.multiply_matrix(obj.matrix_world)
    try:
        if st.show_result:
            sh = _shader("POINT_FLAT_COLOR", "FLAT_COLOR")
            b = _result_batch(obj, st, sh)
            if b is not None:
                gpu.state.point_size_set(st.overlay_size)
                b.draw(sh)
        if st.show_hull and 0 <= data.index < len(data.segments):
            s = data.segments[data.index]
            lines = _hull_lines(s)
            if lines is not None:
                sh = _shader("UNIFORM_COLOR", "UNIFORM_COLOR")
                b = batch_for_shader(sh, "LINES", {"pos": lines})
                sh.bind()
                gpu.state.line_width_set(2.0)
                sh.uniform_float("color", tuple(s.color) + (0.9,))
                b.draw(sh)
                gpu.state.line_width_set(1.0)
        if st.show_prompts and len(data.segments):
            sh = _shader("POINT_UNIFORM_COLOR", "UNIFORM_COLOR")
            for i, s in enumerate(data.segments):
                active = i == data.index
                for positive, rgb in ((True, (0.1, 1.0, 0.2)), (False, (1.0, 0.15, 0.1))):
                    pts = [tuple(p.co) for p in s.points if p.positive == positive]
                    if not pts:
                        continue
                    b = batch_for_shader(sh, "POINTS", {"pos": pts})
                    gpu.state.point_size_set(14 if active else 8)
                    sh.uniform_float("color", (0, 0, 0, 1))
                    b.draw(sh)
                    gpu.state.point_size_set(10 if active else 5)
                    sh.uniform_float("color", rgb + ((1.0,) if active else (0.6,)))
                    b.draw(sh)
    finally:
        gpu.matrix.pop()
        gpu.matrix.pop_projection()
        gpu.state.point_size_set(1)
        gpu.state.blend_set("NONE")


def register():
    global _handle
    _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    invalidate()
