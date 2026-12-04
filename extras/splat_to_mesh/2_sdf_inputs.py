"""Feed the SDF with opacity-filtered splats and a per-splat radius (active object's geometry nodes).
Run 1_color_transfer.py first: this reuses its 'ST drop faint splats' / 'ST opacity < 0.2' nodes."""
import bpy

out = {}
o = bpy.context.view_layer.objects.active
mod = next(m for m in o.modifiers if m.type == "NODES")
g = mod.node_group
N, L = g.nodes, g.links
gin = N["Group Input"]
p2s = N["Points to SDF"]
bbox = N["Bounding Box"]
dele = N["ST drop faint splats"]
cmp_ = N["ST opacity < 0.2"]


def sock(col, name):
    return next(s for s in col if s.name == name and s.enabled)


def node(idname, label, x, y, **props):
    old = N.get("SR " + label)
    if old is not None:
        N.remove(old)
    n = N.new(idname)
    n.label = label
    n.name = "SR " + label
    n.location = (x, y)
    for k, v in props.items():
        setattr(n, k, v)
    return n


def param(name, default, lo, hi, desc):
    it = next((i for i in g.interface.items_tree if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == name), None)
    if it is None:
        it = g.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat")
        it.default_value = default
        it.min_value, it.max_value = lo, hi
        it.description = desc
        mod[it.identifier] = default
    return next(s for s in gin.outputs if s.identifier == it.identifier)


p_op = param("Min Opacity", 0.2, 0.0, 1.0, "Splats fainter than this are ignored for the surface and the colour")
p_rs = param("Radius Scale", 2.0, 0.1, 10.0, "Splat radius = this x the splat's footprint size")
p_lo = param("Min Radius", 0.02, 0.0, 1.0, "Smallest radius; keep near the voxel size or small splats leave holes")
p_hi = param("Max Radius", 0.08, 0.0, 5.0, "Largest radius, so big stray splats don't balloon")

# 1. faint splats are dropped before the SDF, the bounds and the colour sampling
L.new(p_op, cmp_.inputs[1])
cmp_.label = "opacity < Min Opacity"
for l in list(L):
    if l.from_node == gin and l.to_node in (p2s, bbox):
        L.remove(l)
L.new(sock(dele.outputs, "Geometry"), sock(p2s.inputs, "Points"))
L.new(sock(dele.outputs, "Geometry"), sock(bbox.inputs, "Geometry"))

# 2. per-splat radius: footprint = sqrt(the two largest scale axes), scaled and clamped
X, Y = -1100, 420
sc = node("GeometryNodeInputNamedAttribute", "scale", X, Y, data_type="FLOAT_VECTOR")
sock(sc.inputs, "Name").default_value = "scale"
ab = node("ShaderNodeVectorMath", "abs", X + 180, Y, operation="ABSOLUTE")
L.new(sock(sc.outputs, "Attribute"), ab.inputs[0])
sp = node("ShaderNodeSeparateXYZ", "xyz", X + 360, Y)
L.new(ab.outputs[0], sp.inputs[0])


def math(label, op, x, y, a, b=None):
    n = node("ShaderNodeMath", label, x, y, operation=op)
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            L.new(v, n.inputs[i])
    return n.outputs[0]


mx = math("max xy", "MAXIMUM", X + 540, Y + 60, sp.outputs[0], sp.outputs[1])
mx = math("largest", "MAXIMUM", X + 720, Y + 60, mx, sp.outputs[2])
mn = math("min xy", "MINIMUM", X + 540, Y - 120, sp.outputs[0], sp.outputs[1])
mn = math("smallest", "MINIMUM", X + 720, Y - 120, mn, sp.outputs[2])
sm = math("x + y", "ADD", X + 540, Y - 300, sp.outputs[0], sp.outputs[1])
sm = math("x + y + z", "ADD", X + 720, Y - 300, sm, sp.outputs[2])
mid = math("minus largest", "SUBTRACT", X + 900, Y - 200, sm, mx)
mid = math("middle", "SUBTRACT", X + 1080, Y - 200, mid, mn)
fp = math("largest x middle", "MULTIPLY", X + 1260, Y, mx, mid)
fp = math("footprint", "SQRT", X + 1440, Y, fp)
r = math("x Radius Scale", "MULTIPLY", X + 1620, Y, fp, p_rs)
r = math("at least Min", "MAXIMUM", X + 1800, Y, r, p_lo)
r = math("at most Max", "MINIMUM", X + 1980, Y, r, p_hi)
L.new(r, sock(p2s.inputs, "Radius"))

dg = bpy.context.evaluated_depsgraph_get()
dg.update()
m2 = o.evaluated_get(dg).evaluated_geometry().mesh
out["verts"], out["faces"] = (len(m2.vertices), len(m2.polygons)) if m2 is not None else (0, 0)
out["attrs"] = [a.name for a in m2.attributes if not a.name.startswith(".")] if m2 is not None else []
out["params"] = {i.name: round(float(mod[i.identifier]), 4) for i in g.interface.items_tree
                 if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.socket_type == "NodeSocketFloat"}
result = out
