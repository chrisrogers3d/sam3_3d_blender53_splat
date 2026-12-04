"""Move the splat-to-mesh node group onto a real mesh object so mesh modifiers (Decimate) work.

A point cloud object only accepts Geometry Nodes modifiers. This makes a mesh object
'<splat>_mesh' whose stack is:
  1. 'Splat Source'  - Object Info: pulls in the splat object's points
  2. the splat's own node group (points -> SDF -> mesh, colour transfer)
  3. Decimate (collapse) down to TARGET_TRIS triangles
and switches the node modifier off on the splat itself (it is kept, not deleted).
Run with the splat object active. Re-runnable."""
import bpy

TARGET_TRIS = 48000

out = {}
splat = bpy.context.view_layer.objects.active
if splat.type != "POINTCLOUD":
    raise RuntimeError("Make the splat (point cloud) object active")
smod = next(m for m in splat.modifiers if m.type == "NODES" and m.node_group)
group = smod.node_group

src = bpy.data.node_groups.get("Splat Source")
if src is None:
    src = bpy.data.node_groups.new("Splat Source", "GeometryNodeTree")
    src.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    src.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    it = src.interface.new_socket("Splat", in_out="INPUT", socket_type="NodeSocketObject")
    gi = src.nodes.new("NodeGroupInput")
    go = src.nodes.new("NodeGroupOutput")
    oi = src.nodes.new("GeometryNodeObjectInfo")
    oi.transform_space = "RELATIVE"
    gi.location, oi.location, go.location = (-300, 0), (-80, 0), (160, 0)
    src.links.new(next(s for s in gi.outputs if s.name == "Splat"), oi.inputs["Object"])
    src.links.new(oi.outputs["Geometry"], go.inputs[0])
obj_sock = next(i for i in src.interface.items_tree if i.item_type == "SOCKET" and i.name == "Splat")

name = splat.name + "_mesh"
ob = bpy.data.objects.get(name)
if ob is None:
    ob = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    (splat.users_collection[0] if splat.users_collection else bpy.context.scene.collection).objects.link(ob)
ob.matrix_world = splat.matrix_world.copy()
ob.modifiers.clear()
m1 = ob.modifiers.new("Splat Source", "NODES")
m1.node_group = src
m1[obj_sock.identifier] = splat
m2 = ob.modifiers.new("Splat to Mesh", "NODES")
m2.node_group = group
for it in group.interface.items_tree:                     # same settings as on the splat
    if it.item_type == "SOCKET" and it.in_out == "INPUT" and it.socket_type != "NodeSocketGeometry":
        try:
            m2[it.identifier] = smod[it.identifier]
        except (KeyError, TypeError):
            pass
dec = ob.modifiers.new("Decimate", "DECIMATE")
dec.decimate_type = "COLLAPSE"
dec.ratio = 1.0
mat = bpy.data.materials.get("SplatMeshColor")
if mat is not None and not ob.data.materials:
    ob.data.materials.append(mat)

# the splat keeps its modifier, switched off, so Object Info sees the points and it isn't built twice
smod.show_viewport = False
smod.show_render = False

dg = bpy.context.evaluated_depsgraph_get()
dg.update()
me = ob.evaluated_get(dg).data
tris = sum(len(p.vertices) - 2 for p in me.polygons)
out["full_tris"] = tris
if tris > TARGET_TRIS:
    dec.ratio = TARGET_TRIS / tris
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    me = ob.evaluated_get(dg).data
out["object"] = ob.name
out["ratio"] = round(dec.ratio, 4)
out["verts"] = len(me.vertices)
out["tris"] = sum(len(p.vertices) - 2 for p in me.polygons)
out["attrs"] = [a.name for a in me.attributes if not a.name.startswith(".")]
out["materials"] = [m.name if m else None for m in me.materials]
result = out
