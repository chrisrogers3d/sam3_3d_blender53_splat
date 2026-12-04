"""Add colour + alpha transfer (splat points -> SDF mesh) to the active object's geometry nodes."""
import bpy
import numpy as np

out = {}
o = bpy.context.view_layer.objects.active
mod = next(m for m in o.modifiers if m.type == "NODES")
g = mod.node_group
N, L = g.nodes, g.links
gin = N["Group Input"]
gout = N["Group Output"]
sdf = N["SDF to Mesh"]
pts_out = gin.outputs[0]
mesh_out = sdf.outputs[0]


def sock(col, name, i=0):
    hits = [s for s in col if s.name == name and s.enabled]
    return hits[i]


def node(idname, label, x, y, **props):
    n = N.new(idname)
    n.label = label
    n.name = "ST " + label
    n.location = (x, y)
    for k, v in props.items():
        setattr(n, k, v)
    return n


for n in [n for n in N if n.name.startswith("ST ")]:      # re-runnable
    N.remove(n)

X = 420
# source points: read colour data, drop near-transparent splats so they don't tint the surface
attr = node("GeometryNodeInputNamedAttribute", "radiance:base", X - 260, -260, data_type="FLOAT_COLOR")
sock(attr.inputs, "Name").default_value = "radiance:base"
sep = node("FunctionNodeSeparateColor", "split dc + opacity", X - 60, -260)
L.new(sock(attr.outputs, "Attribute"), sep.inputs[0])
cmp_ = node("FunctionNodeCompare", "opacity < 0.2", X + 140, -420, data_type="FLOAT", operation="LESS_THAN")
L.new(sep.outputs[3], cmp_.inputs[0])
cmp_.inputs[1].default_value = 0.2
dele = node("GeometryNodeDeleteGeometry", "drop faint splats", X + 340, -300, domain="POINT")
L.new(pts_out, sock(dele.inputs, "Geometry"))
L.new(cmp_.outputs[0], sock(dele.inputs, "Selection"))

# colour = clamp(0.5 + 0.2820948 * dc), then sRGB -> linear
comb = node("ShaderNodeCombineXYZ", "dc rgb", X + 140, -200)
for i in range(3):
    L.new(sep.outputs[i], comb.inputs[i])
mul = node("ShaderNodeVectorMath", "x SH_C0", X + 340, -120, operation="SCALE")
L.new(comb.outputs[0], mul.inputs[0])
sock(mul.inputs, "Scale").default_value = 0.2820948
add = node("ShaderNodeVectorMath", "+ 0.5", X + 520, -120, operation="ADD")
L.new(mul.outputs[0], add.inputs[0])
add.inputs[1].default_value = (0.5, 0.5, 0.5)
mx = node("ShaderNodeVectorMath", "clamp low", X + 700, -120, operation="MAXIMUM")
L.new(add.outputs[0], mx.inputs[0])
mx.inputs[1].default_value = (0.0, 0.0, 0.0)
mn = node("ShaderNodeVectorMath", "clamp high", X + 880, -120, operation="MINIMUM")
L.new(mx.outputs[0], mn.inputs[0])
mn.inputs[1].default_value = (1.0, 1.0, 1.0)
lin = node("ShaderNodeVectorMath", "sRGB to linear", X + 1060, -120, operation="POWER")
L.new(mn.outputs[0], lin.inputs[0])
lin.inputs[1].default_value = (2.2, 2.2, 2.2)

# nearest kept splat for every mesh vertex
near = node("GeometryNodeSampleNearest", "nearest splat", X + 560, -340, domain="POINT")
L.new(sock(dele.outputs, "Geometry"), sock(near.inputs, "Geometry"))
s_col = node("GeometryNodeSampleIndex", "sample colour", X + 1260, -200, data_type="FLOAT_VECTOR", domain="POINT")
L.new(sock(dele.outputs, "Geometry"), sock(s_col.inputs, "Geometry"))
L.new(lin.outputs[0], sock(s_col.inputs, "Value"))
L.new(sock(near.outputs, "Index"), sock(s_col.inputs, "Index"))
s_a = node("GeometryNodeSampleIndex", "sample opacity", X + 1260, -440, data_type="FLOAT", domain="POINT")
L.new(sock(dele.outputs, "Geometry"), sock(s_a.inputs, "Geometry"))
L.new(sep.outputs[3], sock(s_a.inputs, "Value"))
L.new(sock(near.outputs, "Index"), sock(s_a.inputs, "Index"))

# write on the mesh: Col (rgba colour attribute) and opacity (float)
sepv = node("ShaderNodeSeparateXYZ", "rgb", X + 1440, -200)
L.new(sock(s_col.outputs, "Value"), sepv.inputs[0])
rgba = node("FunctionNodeCombineColor", "rgba", X + 1620, -200)
for i in range(3):
    L.new(sepv.outputs[i], rgba.inputs[i])
L.new(sock(s_a.outputs, "Value"), rgba.inputs[3])
st_c = node("GeometryNodeStoreNamedAttribute", "store Col", X + 1820, 60, data_type="FLOAT_COLOR", domain="POINT")
sock(st_c.inputs, "Name").default_value = "Col"
L.new(mesh_out, sock(st_c.inputs, "Geometry"))
L.new(rgba.outputs[0], sock(st_c.inputs, "Value"))
st_a = node("GeometryNodeStoreNamedAttribute", "store opacity", X + 2020, 60, data_type="FLOAT", domain="POINT")
sock(st_a.inputs, "Name").default_value = "opacity"
L.new(sock(st_c.outputs, "Geometry"), sock(st_a.inputs, "Geometry"))
L.new(sock(s_a.outputs, "Value"), sock(st_a.inputs, "Value"))

mat = bpy.data.materials.get("SplatMeshColor") or bpy.data.materials.new("SplatMeshColor")
mat.use_nodes = True
nt = mat.node_tree
bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
if bsdf is not None:
    an = next((n for n in nt.nodes if n.type == "ATTRIBUTE"), None) or nt.nodes.new("ShaderNodeAttribute")
    an.attribute_name = "Col"
    an.location = (bsdf.location.x - 260, bsdf.location.y)
    nt.links.new(an.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8
setm = node("GeometryNodeSetMaterial", "material", X + 2220, 60)
L.new(sock(st_a.outputs, "Geometry"), sock(setm.inputs, "Geometry"))
sock(setm.inputs, "Material").default_value = mat
gout.location = (X + 2420, 60)
L.new(sock(setm.outputs, "Geometry"), gout.inputs[0])

# check on the evaluated mesh
dg = bpy.context.evaluated_depsgraph_get()
dg.update()
ev = o.evaluated_get(dg)
me = None
try:
    me = ev.to_mesh()
except RuntimeError as e:
    out["to_mesh"] = str(e)
gs = ev.evaluated_geometry()
m2 = gs.mesh
if m2 is not None:
    out["verts"], out["faces"] = len(m2.vertices), len(m2.polygons)
    out["mesh_attrs"] = [(a.name, a.data_type, a.domain) for a in m2.attributes if not a.name.startswith(".")]
    ca = m2.attributes.get("Col")
    if ca is not None:
        buf = np.empty(len(ca.data) * 4, np.float32)
        ca.data.foreach_get("color", buf)
        buf = buf.reshape(-1, 4)
        out["col_mean"] = [round(float(v), 3) for v in buf.mean(0)]
        out["col_std"] = [round(float(v), 3) for v in buf.std(0)]
        out["col_min"] = [round(float(v), 3) for v in buf.min(0)]
        out["col_max"] = [round(float(v), 3) for v in buf.max(0)]
# reference: what the source says
b = o.data.attributes["radiance:base"]
key = next(p.identifier for p in b.data[0].bl_rna.properties if p.identifier != "rna_type")
src = np.empty(len(b.data) * 4, np.float32)
b.data.foreach_get(key, src)
src = src.reshape(-1, 4)
keep = src[:, 3] >= 0.2
ref = np.clip(0.5 + 0.2820948 * src[keep, :3], 0, 1) ** 2.2
out["src_linear_mean"] = [round(float(v), 3) for v in ref.mean(0)]
out["src_opacity_mean"] = round(float(src[keep, 3].mean()), 3)
out["kept_share"] = round(float(keep.mean()), 3)
result = out
