"""Run inside Blender (Text editor or the gateway) with the addon enabled: dumps the splat
arrays of the named point cloud objects, joined, to an .npz the other scripts here read.
Uses the raw `position` attribute so objects that were moved apart in the scene line up
again as captured. Edit NAMES and OUT."""
import bpy
import numpy as np
from splat_sam3_seg import splatio

NAMES = ["bike_part1", "bike_part1_leaves"]
OUT = "bike_leaves_joined.npz"

parts = []
for i, name in enumerate(NAMES):
    o = bpy.data.objects[name]
    _, col, alpha, scale = splatio.splat_arrays(o)
    pos = np.array(splatio.read_attr(o.data, "position"), np.float32)
    parts.append((pos, col, alpha, scale, np.full(len(pos), i)))
np.savez(OUT, **{k: np.concatenate([p[j] for p in parts])
                 for j, k in enumerate(("pos", "col", "alpha", "scale", "src"))})
result = [p[0].shape for p in parts]
