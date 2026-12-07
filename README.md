# SAM3 Splat Segmentation (Blender 5.3 addon)

Segment a Gaussian splat (`POINTCLOUD` object with `radiance:base`, `scale`, ...) into parts with
SAM3, prompted by **text** or by **points clicked on the splat**. Pure numpy + stdlib in Blender;
SAM3 runs in ComfyUI.

## Requirements

- Blender 5.3 (the splat must be a point cloud object with `radiance:base` and `scale` attributes).
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) running and reachable from Blender
  (default `http://127.0.0.1:8188`; change it under Settings in the panel).
- The SAM3.1 checkpoint `sam3.1_multiplex_fp16.safetensors` (1.75 GB) from
  [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) in `ComfyUI/models/checkpoints`.

That is all: the addon uses ComfyUI's built-in SAM3 nodes (`SAM3_Detect`), so no custom nodes
are needed. ComfyUI 0.37 has them; older versions may not.

**Older setup.** Settings > **SAM3 Nodes** > *ComfyUI-SAM3* switches back to the custom nodes
[ComfyUI-SAM3](https://github.com/PozzettiAndrea/ComfyUI-SAM3) and
[sam3_3d_blender](https://github.com/chrisrogers3d/sam3_3d_blender) (for `BlenderSAM3SaveMask`),
with the SAM3 checkpoint at `ComfyUI/models/sam3/sam3.pt`.

The addon itself needs no extra Python packages.

## Install

Clone the repo into Blender's addons folder under the name `splat_sam3_seg`:

```
git clone https://github.com/chrisrogers3d/sam3_3d_blender53_splat.git splat_sam3_seg
```

The addons folder is:

- Windows: `%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons`
- macOS: `~/Library/Application Support/Blender/5.3/scripts/addons`
- Linux: `~/.config/blender/5.3/scripts/addons`

Then enable **SAM3 Splat Segmentation** in Edit > Preferences > Add-ons.

If you download the ZIP from GitHub instead, unpack it and rename the folder to `splat_sam3_seg`
before copying it in; the `-main` suffix GitHub adds is not a valid Python module name.

## Use

1. Select the splat. Open the viewport sidebar (N), then the **SAM3 Splat** tab.
2. **+** adds a segment. Pick **Points** or **Text**.
   - Points: **Click Points**, then LMB adds a positive point and Ctrl+LMB a negative one.
     Backspace undoes the last point. RMB, Esc or Enter finishes. You can still navigate while
     clicking. Each click snaps to the front-most splat under the cursor.
   - Text: type a prompt. Comma-separate synonyms (`bucket, shovel`).
3. **Segment Splat**. It runs in the background and shows progress in the panel and status bar.
   Esc cancels.
4. **Result**: a coloured overlay per segment. **Select Segment** sets the edit-mode selection.
   **Extract** moves segments into new point cloud objects with all attributes. Choose
   **Active** or **All** segments, and **Whole** or **Per Instance** (one object per connected
   piece, e.g. every figure of a `nutcracker` text segment). **Keep in Original** copies
   instead of moving. The button's label says what it will do.
5. **Spatial Cleanup / Split Instances** (Result panel) post-process the vote. Change the settings
   and press **Re-apply Cleanup**; this takes about 1 s and doesn't re-run SAM.

The result is stored on the point cloud as `sam3_label` (INT, -1 = none), `sam3_conf` (FLOAT) and
`sam3_instance` (INT, per segment, largest piece = 0). The raw vote is kept in the hidden
attributes `.sam3_raw` (-2 = outside the crop) and `.sam3_seen`, with the run's segment names, modes
and seed clicks in the object property `sam3_run`.

Segments compete for splats. A clicked (Points) segment beats a Text segment wherever both pass
the vote, so a broad `nutcracker` text segment and a clicked figure can run together. Between
two segments of the same kind the higher vote wins.

**Clicks define the object's region.** With 3 or more positive clicks, a Points segment gets a
padded box around them (**Zoom to Clicks**, Settings > Views):
- its SAM views render only the splats inside that box, so the object fills the image and
  things in front of the box no longer hide it;
- if the result presses against a face of the box, that face moves out and the segment runs
  again (up to 3 times), so clicks bunched in one spot still work, at the cost of time;
- the segment cannot hold splats outside the final box (**Bound by Clicks**).

Spread the clicks over the whole object. Clicks on one part (only the head) select that part.

**Locators.** **Add Locators + Boxes** makes, per segment or instance, an Empty at the
opacity-weighted centre and a cube Empty fitted to the middle 98% of the splats, turned about Z
to the footprint. They go in the `SAM3 Locators` collection. With **Locator + Box** on, Extract
parents each new object to its locator. A box Empty also works as the crop's **Box Object**.

## How it works (`core.py`)

1. **Crop:** Auto (percentile, drops floaters), a box object, or the edit-mode selection.
2. **Render:** an orbit of orthographic views. Each splat is an isotropic Gaussian, sigma taken
   from the geometric mean of its two largest scale axes. Splats are composited front to back in
   depth slices with `bincount`, which takes about 4 s for each 1k view of ~1M splats. Each view
   keeps a per-splat pixel map and a visibility flag: is the splat at or in front of the depth
   where the pixel reaches 50% opacity, plus a tolerance?
3. **SAM3:** every view goes through `SAM3_Detect`. Text segments pass the prompt as conditioning
   (up to 100 objects per prompt; write `chair:5` to set the limit yourself). Point segments
   project the clicked splats into every view where they are visible and pass them as point
   prompts. Other segments' clicks act as negative points.
4. **Vote:** for each label, the fraction of the views where a splat is visible that also mask it.
   A splat needs at least `Min Vote` of those views and at least `Min Views` views in total.
5. **Propagate** (points only): for views where no click was visible, prompt again with points
   already voted into the segment, then vote again.
6. **Cleanup** (`cleanup.py`, sparse voxel grid). Each segment is cleaned on its own grid: the
   voxel is 2.5% of the size of the segment's typical object, kept between the sizes that hold 2
   and 60 splats per voxel. So the result doesn't depend on how much of the scene the crop
   covers. (**Voxel Size From** > *Crop* gives the older single grid at 1% of the crop.) Each splat is
   *labelled*, *background* (seen in enough views, or seen at all and never masked) or *unknown*.
   - Fill: unknown splats take a label when most of their 3×3×3 voxel neighbourhood has it. Two
     steps by default, which fills hidden interiors without spreading over unseen walls.
   - Smooth: a judged splat flips when 70% of its neighbourhood is another class.
   - Islands: point segments keep only the connected pieces holding their clicks; text segments
     drop pieces under 5% of their largest.
   - Contested: a splat that two clicked segments both claim (votes within 0.3) goes to the one
     whose clicks are nearer, measured through labelled voxels.
   - Instances: connected pieces on a finer grid whose voxels hold about 4 splats on average,
     so it follows the segment's own splat spacing; fragments join the nearest piece.

   On the nutcracker shelf this takes about 3 s for 950k splats. The clicked figure lost its
   specks and gained 4k filled splats. "nutcracker" split into 20 figures; a few figures that
   touch stay merged.

**Orbit Arc** < 360 spreads the views around the viewport's current direction. Use it for
captures shot from one side, because views from behind are mostly haze.

`core.py`, `comfy.py` and `pngio.py` don't import bpy, so they can be scripted outside Blender.
The renders and masks of each run go in the work dir (default: Blender temp `splat_sam3/<object>/<time>`).
