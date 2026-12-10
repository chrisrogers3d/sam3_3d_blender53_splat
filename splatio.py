"""Point cloud attribute <-> numpy helpers (main thread only)."""
import numpy as np

# attribute data_type -> numpy dtype for foreach_get/set
_DT = {"BOOLEAN": bool, "INT": np.int32, "INT8": np.int32, "INT32_2D": np.int32}


def _key_and_width(attr):
    """Element property name ('value' / 'vector' / 'color') and component count."""
    if len(attr.data) == 0:
        return None, 0
    for p in attr.data[0].bl_rna.properties:
        if p.identifier != "rna_type":
            return p.identifier, max(1, getattr(p, "array_length", 0) or 1)
    return None, 0


def read_attr(pc, name):
    a = pc.attributes.get(name)
    if a is None:
        return None
    key, w = _key_and_width(a)
    if key is None:
        return None
    n = len(a.data)
    buf = np.empty(n * w, _DT.get(a.data_type, np.float32))
    a.data.foreach_get(key, buf)
    return buf.reshape(n, w) if w > 1 else buf


def write_attr(pc, name, data_type, values):
    a = pc.attributes.get(name)
    if a is not None and (a.data_type != data_type or a.domain != "POINT"):
        pc.attributes.remove(a)
        a = None
    if a is None:
        a = pc.attributes.new(name, data_type, "POINT")
    key, _ = _key_and_width(a)
    a.data.foreach_set(key, np.ascontiguousarray(values, _DT.get(data_type, np.float32)).ravel())
    return a


def export_arrays(obj):
    """The splat data of obj as an export.py splat set, in the object's own frame."""
    pc = obj.data
    base = read_attr(pc, "radiance:base")
    k = 0
    while pc.attributes.get("radiance:sh_%d" % k) is not None:
        k += 1
    n = len(base)
    sh = np.stack([read_attr(pc, "radiance:sh_%d" % i) for i in range(k)], axis=1) if k else np.zeros((n, 0, 3), np.float32)
    return {"pos": read_attr(pc, "position"), "dc": base[:, :3], "alpha": base[:, 3],
            "scale": read_attr(pc, "scale"), "rot": read_attr(pc, "rotation"), "sh": sh}


def splat_arrays(obj):
    """World positions (n,3), uint8 colors (n,3), opacity (n,), world sigma (n,) or None."""
    from . import core
    pc = obj.data
    pos = read_attr(pc, "position").astype(np.float64)
    mw = np.array(obj.matrix_world)
    pos = pos @ mw[:3, :3].T + mw[:3, 3]
    n = len(pos)
    sc = read_attr(pc, "scale") if pc.attributes.get("scale") else None
    if sc is not None and sc.ndim == 2:
        s = np.sort(np.abs(sc), axis=1)                 # footprint ~ geometric mean of the 2 largest axes
        sc = np.sqrt(s[:, 1] * s[:, 2]) * float(np.linalg.norm(mw[:3, :3], axis=0).max())
    else:
        sc = None
    base = read_attr(pc, "radiance:base")
    if base is not None and base.ndim == 2 and base.shape[1] >= 4:
        return pos, core.colors_from_dc(base), base[:, 3], sc
    col = read_attr(pc, "Col") if pc.attributes.get("Col") else None
    if col is not None and col.ndim == 2:
        rgb = (np.clip(col[:, :3], 0, 1) * 255).astype(np.uint8)
    else:
        rgb = np.full((n, 3), 160, np.uint8)
    op = read_attr(pc, "opacity")
    return pos, rgb, (op if op is not None else np.ones(n, np.float32)), sc


def extract(obj, mask, name, context, hidden=False):
    """New point cloud object holding the masked points, all public attributes copied
    (hidden '.' attributes too when hidden=True). The sam3_label copy lets the Result Overlay
    draw on the extracted object as well."""
    import bpy
    src = obj.data
    k = int(mask.sum())
    pc = bpy.data.pointclouds.new(name)
    pc.resize(k)
    if hasattr(src, "type"):            # 5.3: GAUSSIAN_SPLAT vs POINTS decides how the cloud is drawn
        try:
            pc.type = src.type
        except (TypeError, AttributeError):
            pass
    for a in src.attributes:
        if (a.name.startswith(".") and not hidden) or a.domain != "POINT":
            continue
        vals = read_attr(src, a.name)
        if vals is None:
            continue
        write_attr(pc, a.name, a.data_type, vals[mask])
    for m in src.materials:
        pc.materials.append(m)
    ob = bpy.data.objects.new(name, pc)
    ob.matrix_world = obj.matrix_world.copy()
    for c in obj.users_collection:
        c.objects.link(ob)
        break
    else:
        context.scene.collection.objects.link(ob)
    return ob


def remove_points(obj, mask, context):
    """Replace obj.data with a copy that lacks the masked points (undoable, old data orphaned)."""
    import bpy
    tmp = extract(obj, ~mask, obj.data.name, context, hidden=True)
    old = obj.data
    obj.data = tmp.data
    bpy.data.objects.remove(tmp)
    if old.users == 0:
        bpy.data.pointclouds.remove(old)


def rebuild(obj, idx, context, edit=None):
    """Replace obj.data with a copy made of rows idx (repeats allowed) of every point attribute,
    hidden ones included. edit(name, values) may return changed values. Undoable, old data orphaned."""
    import bpy
    src = obj.data
    pc = bpy.data.pointclouds.new(src.name)
    pc.resize(len(idx))
    if hasattr(src, "type"):
        try:
            pc.type = src.type
        except (TypeError, AttributeError):
            pass
    for a in src.attributes:
        if a.domain != "POINT":
            continue
        vals = read_attr(src, a.name)
        if vals is None:
            continue
        v = vals[idx]
        if edit is not None:
            v = edit(a.name, v)
        write_attr(pc, a.name, a.data_type, v)
    for m in src.materials:
        pc.materials.append(m)
    name = src.name
    obj.data = pc
    if src.users == 0:
        bpy.data.pointclouds.remove(src)
        pc.name = name
