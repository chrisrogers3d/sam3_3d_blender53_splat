"""One Detail control: voxel size = median splat footprint x Detail (capped by a grid budget);
per-splat radius = 2 x footprint clamped to 1..3 voxels. Run after 1_color_transfer.py and
2_sdf_inputs.py (reuses their nodes) on the active object's geometry nodes."""
import bpy

out = {}
o = bpy.context.view_layer.objects.active
mod = next(m for m in o.modifiers if m.type == "NODES")
g = mod.node_group
N, L = g.nodes, g.links
gin = N["Group Input"]
p2s = N["Points to SDF"]
s2m = N["SDF to Mesh"]
bbox = N["Bounding Box"]
dele = N["ST drop faint splats"]
fp = N["SR footprint"].outputs[0]


def sock(col, name):
    return next(s for s in col if s.name == name and s.enabled)


def node(idname, label, x, y, **props):
    old = N.get("SD " + label)
    if old is not None:
        N.remove(old)
    n = N.new(idname)
    n.label = label
    n.name = "SD " + label
    n.location = (x, y)
    for k, v in props.items():
        setattr(n, k, v)
    return n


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


def param(name, default, lo, hi, desc):
    it = next((i for i in g.interface.items_tree if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == name), None)
    if it is None:
        it = g.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat")
        it.default_value = default
        it.min_value, it.max_value = lo, hi
        it.description = desc
        mod[it.identifier] = default
    return next(s for s in gin.outputs if s.identifier == it.identifier)


# old per-value radius inputs and their nodes go
for nm in ("SR x Radius Scale", "SR at least Min", "SR at most Max"):
    if N.get(nm) is not None:
        N.remove(N[nm])
for nm in ("Radius Scale", "Min Radius", "Max Radius"):
    it = next((i for i in g.interface.items_tree if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.name == nm), None)
    if it is not None:
        g.interface.remove(it)

p_det = param("Detail", 2.5, 0.5, 20.0, "Voxel size = the median splat footprint x this. Lower = finer, heavier mesh")
p_max = param("Max Grid (M voxels)", 60.0, 1.0, 500.0,
              "Budget for the distance grid in millions of voxels; the voxel size grows to stay under it")

X, Y = 760, 760
stat = node("GeometryNodeAttributeStatistic", "splat footprint stats", X, Y, data_type="FLOAT", domain="POINT")
L.new(sock(dele.outputs, "Geometry"), sock(stat.inputs, "Geometry"))
L.new(fp, sock(stat.inputs, "Attribute"))
v0 = math("median x Detail", "MULTIPLY", X + 220, Y, sock(stat.outputs, "Median"), p_det)
# grid budget: voxel >= cbrt(bounds volume / max voxels)
ext = node("ShaderNodeVectorMath", "bounds size", X - 200, Y - 260, operation="SUBTRACT")
L.new(sock(bbox.outputs, "Max"), ext.inputs[0])
L.new(sock(bbox.outputs, "Min"), ext.inputs[1])
sx = node("ShaderNodeSeparateXYZ", "size xyz", X - 20, Y - 260)
L.new(ext.outputs[0], sx.inputs[0])
vol = math("x * y", "MULTIPLY", X + 160, Y - 260, sx.outputs[0], sx.outputs[1])
vol = math("volume", "MULTIPLY", X + 340, Y - 260, vol, sx.outputs[2])
bud = math("budget voxels", "MULTIPLY", X + 160, Y - 440, p_max, 1.0e6)
per = math("volume / budget", "DIVIDE", X + 520, Y - 260, vol, bud)
vmin = math("cube root", "POWER", X + 700, Y - 260, per, 1.0 / 3.0)
vox = math("voxel size", "MAXIMUM", X + 880, Y, v0, vmin)
L.new(vox, sock(s2m.inputs, "Voxel Size"))
sock(s2m.inputs, "Bounds Padding").default_value = 3.0      # in voxels = the largest radius

r = math("2 x footprint", "MULTIPLY", X + 880, Y + 200, fp, 2.0)
r = math("at least 1 voxel", "MAXIMUM", X + 1060, Y + 200, r, vox)
r3 = math("3 voxels", "MULTIPLY", X + 1060, Y + 20, vox, 3.0)
r = math("at most 3 voxels", "MINIMUM", X + 1240, Y + 200, r, r3)
L.new(r, sock(p2s.inputs, "Radius"))

# expose the voxel size that was used, for reading back
st = node("GeometryNodeStoreNamedAttribute", "store voxel size", s2m.location.x + 200, s2m.location.y + 160,
          data_type="FLOAT", domain="POINT")
sock(st.inputs, "Name").default_value = "sdf_voxel"
mesh_link = next(l for l in L if l.from_node == s2m)
dst = mesh_link.to_socket
L.new(s2m.outputs[0], sock(st.inputs, "Geometry"))
L.new(vox, sock(st.inputs, "Value"))
L.new(sock(st.outputs, "Geometry"), dst)

out["params"] = {i.name: round(float(mod[i.identifier]), 4) for i in g.interface.items_tree
                 if i.item_type == "SOCKET" and i.in_out == "INPUT" and i.socket_type == "NodeSocketFloat"}
result = out
