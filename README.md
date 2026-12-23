# SAM3 Splat Segmentation

**Chris says:**

I was exploring ways to work with splats and adapted a previous tool I made to segment
unstructured meshes, for generative characters, using Meta AI's SAM3 via ComfyUI (local or ComfyCloud could work). This
version uses Blender 5.3+ as a UI/splat display and ComfyUI as the inference manager and SAM3.x + Numpy to do the work, so
it's not dependent on Blender or Comfy, we could make an interface for Omniverse or Unreal.

It seems useful, so I wanted to share.  Please let me know if it is.  MIT Licensed.

Main Features:
- segment by positive and negative text prompt or with just clicks on 3d splats
- refine with positive and negative clicks in 3d space on splats
- finish edit with convex hull from positive clicks
- export to PLY for Unreal or USD for Isaac (Blender 5.3 doesn't export splats)

Future possibilities:

- [x] Inpainting the hole in the ground after something has been removed: see
  [Ground Fill (experimental)](#ground-fill-experimental). Todo: so far the fill has only
  been judged by eye in the color view; check its geometry with a simulated lidar or
  depth render
- [x] Adding lights and shadows to a captured splat: the [Scene Lights (experimental)](#scene-lights-experimental) button
  in the Display section lets the lights in the Blender scene shine on a splat and cast
  shadows on it, in EEVEE and Cycles. This is not true relighting: the sun and shadows from
  the capture stay baked into the colors, and the new light is added on top. Plans for
  removing the captured light are in [docs/LIGHTING_NOTES.md](docs/LIGHTING_NOTES.md)
- [x] Automating more of the interior removal (clicks have more spatial weight, so text could add
  clicks) (uncommitted experimental silhouette based approach, i think a hybrid between 2 will be best)
- [x] Partitioning objects (I tried particulate on the Timberjack, Claude Opus does a good job)
- [x] Segmented object to simready for RBD, MPM, PBD (make the pile of dirt diggable) (I have made the dirt diggable for a RBD/MPM demo with Newton/Warp/Isaac) ([video: splat to sim to splat](https://chrisrogers3d.graphics/videos/volvo_dig_quarry_take5_splat_dirt_shadows.webm))
- [ ] Segmented object to character (this experiment started as an auto-rigger)
- [ ] Frontends for Unreal 5.9 (native splats), Omniverse, Houdini, HuggingFace
- [x] WebGPU backend with a three.js frontend: ported to the browser as a proof of concept, [sam3_splat_webgpu](https://github.com/chrisrogers3d/sam3_splat_webgpu) ([live demo](https://chrisrogers3d.graphics/sam3splatwebgpu/), [video](https://chrisrogers3d.graphics/videos/car_webgpu_sam3_splat_segmentor.mp4))
- [ ] React frontend for SuperSplat editor, WebXR

**Claude says:**

A Blender 5.3 addon that cuts a Gaussian splat into objects. Type what you want
(`excavator`) or click on it, and the addon marks the splats that belong to it. Then extract
them into their own object that you can move, hide, delete or export. The segmentation model
is Meta AI's [SAM 3](https://ai.meta.com/sam3/).

<!-- MEDIA hero video: excavator_speed_run.mp4 (36 s).
     GitHub plays a video inline only when it is uploaded through the web editor: edit this
     README on github.com, drag the MP4 into the text box, and GitHub inserts a
     https://github.com/user-attachments/assets/... line. Put that line here, on its own.
     The file must be under 10 MB on a free account (100 MB on a paid one). -->

<!-- Under the video, once it is on the website:
     **[More examples and the full walkthrough](https://chrisrogers3d.graphics)** -->

- **Text or clicks.** Prompt with words, with points clicked on the splat, or both.
- **Fix it without starting over.** Positive and negative clicks, a negative text prompt,
  and hand edits correct a result (Chris: you can use the convex hull tool after a solve)
- **Real objects, not just a mask.** Extract gives new point cloud objects with every splat
  attribute intact, each with a locator and a fitted bounding box.
- **Nothing to install in Blender (except this addon).** The addon is plain Python and numpy. SAM3 runs in
  ComfyUI with its built-in nodes.

## Who it is for

- **Site scans, robotics and simulation.** Take vehicles and equipment out of a captured
  site, or pull one out as a separate asset with a pivot and bounds.
- **Scan cleanup for content.** Remove the bystander, the tripod or the car from a capture,
  or isolate the one object you scanned.

[![An excavator in a splat scan of a construction site, highlighted orange by the text prompt "excavator" in the SAM3 Splat panel](https://chrisrogers3d.graphics/sam3_splat/speed_run_title.jpg)](https://chrisrogers3d.graphics/sam3_splat/excavator_speed_run_v3.mp4)

[Watch the 40 second demo](https://chrisrogers3d.graphics/sam3_splat/excavator_speed_run_v3.mp4)

## Quick start

### You need

- [Blender 5.3](https://www.blender.org/download/) and a splat imported as a point cloud object (it has `radiance:base` and
  `scale` attributes). The
  [SuperSplat Blender addon](https://github.com/playcanvas/supersplat-blender-extension)
  imports scenes from [superspl.at](https://superspl.at) in that form.
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 0.37 or newer, running. The addon
  talks to `http://127.0.0.1:8188` unless you change it under Settings > ComfyUI.
- The SAM3.1 checkpoint `sam3.1_multiplex_fp16.safetensors` (1.75 GB) from
  [Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1), placed in
  `ComfyUI/models/checkpoints`.

No ComfyUI custom nodes and no extra Python packages are needed.

### Install

**From the release ZIP (easiest).** Download `splat_sam3_seg-<version>.zip` from the
[Releases page](https://github.com/chrisrogers3d/sam3_3d_blender53_splat/releases/latest)
and install it with Edit > Preferences > Add-ons > Install from Disk. That also enables the
addon.

Use that file, not the **Source code** ZIP on the same page or the green **Code > Download
ZIP** button. Those unpack to a folder ending in `-main` or a version number, which is not a
valid Python module name, so Blender cannot load it. If you have one of those, unpack it and
rename the folder to `splat_sam3_seg` before copying it into the addons folder.

**From a clone (to follow the latest code).** Clone the repo into Blender's addons folder
under the name `splat_sam3_seg`:

```
git clone https://github.com/chrisrogers3d/sam3_3d_blender53_splat.git splat_sam3_seg
```

| System | Addons folder |
|---|---|
| Windows | `%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons` |
| macOS | `~/Library/Application Support/Blender/5.3/scripts/addons` |
| Linux | `~/.config/blender/5.3/scripts/addons` |

Then enable **SAM3 Splat Segmentation** in Edit > Preferences > Add-ons.

Setting this up with an AI coding agent? Point it at [INSTALL.md](INSTALL.md), which has
the same steps with a check after each one.

### First segment

1. Select the splat. Open the sidebar (N) and the **SAM3 Splat** tab.
2. Under **Segments**, press **+**, choose **Text** and type a prompt in **Positive**.
3. Press **Segment Splat**. Progress shows in the panel; Esc in the viewport cancels.
4. The segment appears as a colored overlay. Under **Extract**, press the button to move
   it into its own object.

To check the connection first, press the button next to the server address under
Settings > ComfyUI.

<!-- MEDIA: docs/media/panel.png
     Screenshot of the whole panel with Segments, Refine Result and Extract open. -->

## Examples

<!-- MEDIA stills: three images per example in docs/media/, each about 1200 px wide, JPG.
     Remove the comment markers around the table when the files are in the repo.

| | Before | Prompt | After |
|---|---|---|---|
| **Bike in leaves** | ![](docs/media/bike_before.jpg) | ![](docs/media/bike_prompt.jpg) | ![](docs/media/bike_after.jpg) |
| **Nutcrackers** | ![](docs/media/nutcracker_before.jpg) | ![](docs/media/nutcracker_prompt.jpg) | ![](docs/media/nutcracker_after.jpg) |
| **Car museum** | ![](docs/media/museum_before.jpg) | ![](docs/media/museum_prompt.jpg) | ![](docs/media/museum_after.jpg) |

     Under the table, one line per example saying what the prompt was (text and clicks),
     and the credit and license for each capture that is not your own. -->

Worked examples with screenshots are under [Workflows](#workflows). The Blender files to
try them on are under [Example files](#example-files).

## Workflows

### A vehicle out of a site scan

1. **Text first.** A Text segment with `excavator` gets most of the machine.
2. **Add what it missed.** Press **Helper Clicks** and click the parts left out (boom, cab).
   Each click adds the part it hits.
3. **Remove what it should not have.** Ctrl+click on the ground shadow or anything else
   that came along. Run **Segment Splat** again.
4. **Pick up the interior with the click hull.** SAM only sees surfaces, so the splats shut
   inside the machine, such as the seat in a closed cab, are not in the result. Left
   behind, they show as a ghost of the vehicle when you move it. After the solve, add
   positive clicks on the outer corners of the part that holds them (4 or more). Under
   **Edit Results**, turn on **Show Click Hull** to see the convex hull of those clicks,
   press **Select Inside**, then **Add Selection**. Everything inside the hull joins the
   segment, without running SAM again.
5. **Extract.** The vehicle is now its own object with a locator at its center.
6. **Fill the ground.** The ground under the vehicle was never captured, so a dark hole
   stays where it stood. With the scene splat active, open **Ground Fill (experimental)**
   and press **Fill under ...**. It clears what is left above the ground and covers the
   spot with ground copied from nearby. See [Ground Fill](#ground-fill-experimental).

**Include Strays** under [Refine Result](#refine-result) tries to find the interior splats
automatically. The click hull is what was used for the examples here.

### Many of the same thing

![Blender viewport with 23 trucks in a splat scan of a mine site highlighted in yellow by a text prompt](https://chrisrogers3d.graphics/sam3_splat/truck.jpg)

![The truck instances extracted from the scan as separate objects](https://chrisrogers3d.graphics/sam3_splat/truck_chopped.jpg)

A Text segment finds every match, up to 100 per prompt. With **Split Instances** on (the
default), each connected piece gets its own number. In **Extract**, choose **Per Instance**
to get one object per piece; the button says how many it will make. Objects that touch can
stay merged; lower **Instance Density** under Refine Result to separate them.

![Nutcracker crowns and hats segmented out of a splat scan in Blender](https://chrisrogers3d.graphics/sam3_splat/crowns.jpg)

### One object in clutter

Text alone struggles when the object is small in the scene or tangled with its
surroundings. Use the tools in sequence:

1. A **Points** segment with clicks spread over the whole object. With 3 or more clicks the
   addon zooms its views to the clicked region, so a small object fills the image.
2. **Extract** it. It will bring some of its surroundings along.
3. On the extracted object, a Text segment for the clutter: **Positive** `leaves`,
   **Negative** `bicycle`. The negative prompt protects the parts of the object that look
   like clutter to SAM (spokes, brake discs). Extract the clutter and delete it.

   ![A mountain bike among fallen leaves, with the leaves outlined by the text prompt](https://chrisrogers3d.graphics/sam3_splat/bike1.jpg)

![The leaf-covered ground with two bare patches where the bike stood, and the clicked points](https://chrisrogers3d.graphics/sam3_splat/hole_bike.jpg)

### Several segments, one at a time

When one segment is right and another needs work, press the padlock next to the good
segment's name (**Keep Result**). Segment Splat then skips it, and neither a new run nor
Re-apply Cleanup changes its splats.

### Example files

Blender files with the segmented result, to open and try. All need Blender 5.3 or newer.
They are on Google Drive, which shows a "can't scan for viruses" notice before large
downloads.

| File | Size | Source splat |
|---|---|---|
| [Excavator](https://drive.google.com/file/d/1wkjFsSSSa1s_l7E40yGXEn9a4TACoMnN/view) | 157 MB | ["Excavator1.3"](https://superspl.at/scene/7736373e) by Tyler Flannery ([@atlasrecon](https://superspl.at/user/atlasrecon)), CC BY 4.0 |
| [Trucks at a mine](https://drive.google.com/file/d/1nSBPRIclX6DoC1eHoRuocxfnp7X2wBcJ/view) | 779 MB | ["Gold King Mine Ghost Town - Lower Truck Loop - Jerome, Arizona"](https://superspl.at/scene/bb5062d1) by Paolo Tosolini ([@tosolini](https://superspl.at/user/tosolini)), CC BY 4.0 |
| [Rally car](https://drive.google.com/file/d/1ofXGZPbomkMVghwS3XuMQQ7vFNsaelV8/view) | 462 MB | ["Toyota 222D rally car at The Loh Collection museum"](https://superspl.at/scene/fdfbc1f7) by Goran ([@gorank](https://superspl.at/user/gorank)), CC BY 4.0 |
| [Nutcracker crowns](https://drive.google.com/file/d/1o0AjaDhB7kEPz6RFcmZyeAG7OQDZhoDO/view) | 200 MB | ["Nutcracker Shelf"](https://superspl.at/scene/a94a2656) by Chris Rogers ([@crocro](https://superspl.at/user/crocro)), MIT |

The splats belong to their authors. The first three are licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and are shared here with
segmentation results added; credit the author if you share renders or exports of them. The
nutcracker scene is by the author of this addon and is under the MIT license, like this
repository.

## The panel

Every section except the top lines folds away.

### Segments

Each entry in the list is a **segment prompt**; the segment is what it produces.

| Control | What it does |
|---|---|
| **+** / **-** | Add or remove a segment prompt |
| Color, name, padlock | Overlay color, name of the extracted object, Keep Result |
| **Points** / **Text** | How the prompt is given |
| **Positive** | Text prompt. Separate synonyms with commas (`bucket, shovel`). `chair:5` limits the number of objects found |
| **Negative** | Text for things that must not end up in the segment. SAM3 itself takes only a positive prompt; the addon runs the negative text as a second prompt and cuts its mask out |
| **Click Points** / **Helper Clicks** | LMB adds a positive point, Ctrl+LMB a negative one, Backspace undoes the last. RMB, Esc or Enter finishes. You can navigate while clicking |
| **Segment Splat** | Run every prompt that is not kept |

When several segments want the same splat, a Points segment beats a Text segment, and
between two of the same kind the stronger vote wins.

For a Points segment, the clicks also define where the object is. Spread them over the
whole object: clicks on the head alone select the head.

### Stats

What the last run did, one line per item, and **Open Work Folder** for the views and masks
SAM saw. Look there first when a result is odd.

### Refine Result

These settings work on the stored vote. Change them and press **Re-apply Cleanup**; it
takes about a second and does not run SAM again.

- **Spatial Cleanup** fills splats no view could see from their neighbors, smooths
  speckle and drops small separate pieces.
- **Include Strays** (per segment, off by default) adds the faint splats sitting among
  the segment's own and the ones shut inside it, such as the seat in a closed cab.
  **Enclosure** sets how surrounded a splat must be: lower takes more (open cabs,
  undersides). **Show Strays** draws what was added, white for faint and magenta for
  enclosed.
- **Split Instances** numbers the connected pieces of each segment.

### Edit Results

For what the automatic steps miss.

- **Show Click Hull** draws the convex hull of the active segment's positive clicks (4 or
  more). **Select Inside** selects the splats in it. Clicks on the outer corners of a cab
  make a hull that holds everything inside the cab.
- **Select Segment** puts the segment in the edit-mode selection.
- **Add Selection** / **Remove Selection** force the selected splats into or out of the
  active segment. Select by any means in Edit Mode first. Hand edits survive Re-apply
  Cleanup.

### Extract

| Control | What it does |
|---|---|
| **Active** / **All** | The segment selected in the list, or every segment |
| **Whole** / **Per Instance** | One object per segment, or one per connected piece |
| **Keep in Original** | Copy instead of move |
| **Locator + Box** | Parent each new object to an Empty at its center, with a fitted box Empty |
| **Add Locators + Boxes** | Make the locators and boxes without extracting |
| **Export PLY** / **Export USD** | Write the selected splats to a file; see below |
| **Clear Result** | Remove the result from the splat |

The main button's label says what it will do. Locators sit at the opacity-weighted center;
boxes fit the middle 98% of the splats and are turned about Z to the footprint. They go in
the `SAM3 Locators` collection. A box Empty also works as the crop's **Box Object**.

**Export.** Blender 5.3 reads splats but does not write them: its PLY export comes out
empty and its USD export writes plain points. These two buttons, also under
**File > Export**, write the selected splats (or the active one):

- **Export PLY** writes one standard Gaussian splat PLY, the format splat viewers and
  training tools use. **Up Axis** defaults to -Y, the usual convention for these files.
- **Export USD** writes one `ParticleField3DGaussianSplat` prim per object under `/World`,
  the splat type added in OpenUSD 26.03, in a Z-up stage in meters.

Both write the splats where the objects stand in the scene, with the view-dependent color
turned along with them. Switch **Apply Object Transforms** off to write each object's data
unchanged (USD then puts the transform on the prim). Objects scaled differently along
their axes are refused. The `sam3_*` attributes are not written.

Checked so far: both files read back into Blender 5.3 with the same values and render the
same as the scene. A 4.7 million splat car loaded in Unreal Engine 5.9 from the PLY (its
built-in Gaussian splat plugin) and in Isaac Sim 6.2 from the USD.

![A splat of a rally car with its rear cover raised, on a black background in the Isaac Sim viewport](https://chrisrogers3d.graphics/sam3_splat/export_isaac.jpg)
![The same car in Unreal Engine, parked next to an excavator in a splat of a construction site](https://chrisrogers3d.graphics/sam3_splat/export_unreal.jpg)

The car in Isaac Sim, from the USD file, and in Unreal Engine with a second splat, from
the PLY file.

In Unreal, two splats that overlap are drawn one over the other by default. Enter
`r.GaussianSplat.Depth 2` in the console, or select both objects and export them as one PLY.

If the splats look washed out in Unreal, that is Unreal's auto exposure and film tone curve,
not the file. Turn on **Invert UE Tone Curve** on each splat component and add an unbound
Post Process Volume with manual exposure (compensation 0, physical camera exposure off).

### Ground Fill (experimental)

Repairs the ground where an extracted object stood. It runs after **Extract** (with
**Keep in Original** off) and uses no model: it copies real ground splats, so the fill
looks like the ground around it from every angle. About 6 seconds on a 2 million splat
scene.  This forest scene took about 40.  Its all NumPy.

![Blender viewport of a forest Gaussian splat with a large dark hole in the leaf-covered ground where the harvester was removed, with the SAM3 panel and its Ground Fill settings on the right.](https://chrisrogers3d.graphics/sam3_splat/fill_forest_before.jpg)

![The same forest view after Ground Fill, with the hole covered by leaf litter that matches the surrounding ground.](https://chrisrogers3d.graphics/sam3_splat/fill_forest_after.jpg)

The forest splat is ["Timberjack forestry harvester"](https://superspl.at/scene/e318cb3c) by Pavel Tanhäuser ([@tanha](https://superspl.at/user/tanha)), [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).

Make the scene splat the active object. The box at the top of the section names the splat
that will be repaired and the extracted objects it will fill under. It finds them by
itself; if you select extracted objects, only those are used. An object is filled once.

What it does:

1. Takes the outline of the extracted object seen from above, grown by the margin. The
   object's captured position is used, so it works after the object has been moved.
2. Measures the ground height around that outline and fills it in smoothly across it.
3. Removes the scene splats left above the ground inside the outline.
4. Covers the area with patches of ground copied from nearby, matched on color and
   blended into the rim. Scans often carry most of the ground's opacity in large splats
   below the surface, so those are copied too.

| Control | What it does |
|---|---|
| **Margin** | How far the repair reaches past the object's outline |
| **Replace Shadow** | Also replace dark ground next to the object, which is its baked shadow. The level sets how dark counts: higher replaces more |
| **Match Brightness** | How strongly each copied patch is brightened or darkened to fit its new place |
| **Flatten** | How flat the repaired ground is. 0 follows the heights of the ground around the spot, 1 lays it on a flat plane through them |
| **Keep Leftovers** | Put the splats removed from above the ground in a hidden object ending in `_under`, instead of deleting them |

Known limits: copies are not turned to match a slope, so steep ground will look wrong.
Shadow detection is a brightness threshold and can take naturally dark ground.

### Display and Settings

**Display** toggles the prompt points, the result overlay and the click hull. Under them,
**Draw as** switches the active splat between **3D Gaussian Splat** and **Points**, which
shows where the splat centers are. [Scene Lights](#scene-lights-experimental) is below. **Settings** holds the
ComfyUI connection, the crop, the views and the SAM3 thresholds. The ones worth knowing:

- **Text Confidence** (0.2). Raise it when a text prompt takes too much.
- **Min Opacity** (0.02). Fainter splats are left out of segmentation. Include Strays
  brings them back per segment.
- **Orbit Arc**. Below 360 the views spread around the viewport's current direction. Use
  it for captures shot from one side, where views from behind are mostly haze.
- **Crop**. Auto drops far floaters; Box Object or Selection limits the run to part of
  the scene.

**Zoom to Click** (top of the panel) frames the view on the splat you click. Its hotkey is
set in the addon's preferences. The **i** in the panel's title bar shows the version, links
and **Reload Local Addon** for trying code changes without restarting Blender.

### Scene Lights (experimental)

At the bottom of **Display**. Press **Scene Lights (experimental)** and the lights in the
Blender scene shine on the splat and cast shadows on it, in EEVEE and Cycles. Press it again
to go back to the splat as captured. The viewport mode must be on "Viewport Shading: Rendered" for EEVEE and Cycles. Cycles can use DLSS denoising.

[![A splat of an old linotype machine against a brick wall, with Scene Lights on and a shadow cast behind the machine](https://chrisrogers3d.graphics/sam3_splat/scene_lights_linotype.jpg)](https://chrisrogers3d.graphics/sam3_splat/scene_lights_linotype.webm)

Click the image for a 5 second video of a moving light being changed from a point light to a spotlight in EEVEE. The linotype splat is ["Antique Machinery - Goldfield Ghost Town, Apache Junction, Arizona"](https://superspl.at/scene/4a82a2ef) by Paolo Tosolini ([@tosolini](https://superspl.at/user/tosolini)), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).   Chris: At my first job in a printshop there was a Linotype, but it wasnt as old as this one.

![A splat of a race car with its engine cover raised, lit by one point light placed off to the side: most of the car is dark](https://chrisrogers3d.graphics/sam3_splat/scene_lights_car_a.jpg)

![The same splat with the point light moved into the engine bay: the engine and the cover's struts are lit](https://chrisrogers3d.graphics/sam3_splat/scene_lights_car_b.jpg)

![A truck yard splat drawn as plain gray points and lit by a sun light: the trucks and the ground take light and cast shadows](https://chrisrogers3d.graphics/sam3_splat/scene_lights_points.jpg)

The gray image shows the whole scene drawn as **Points**. It shows how this works: every
splat is a small flat disc that faces some direction, and the lights shade those discs.

**How it works.** A splat normally acts like a tiny glowing sticker: it shows the color
that was captured and ignores the lights in the scene. Scene Lights makes each sticker
partly glowing and partly painted:

1. Each splat's base color is copied into a point attribute, `sam3_color`.
2. The splat gets a material that feeds that color into two shaders: an Emission shader,
   which glows with the color whatever the lights do, and a Diffuse shader, which is matte
   paint of that color and only shows where a light hits it.
3. **Amount** mixes the two. At 0 it is all glow, the captured look. At 1 it is all paint,
   black where no light reaches.
4. Blender supplies the direction each splat faces: it uses the splat's thinnest axis,
   turned toward the viewer. The addon adds nothing there.

Many splats are soft and partly see-through, so lit surfaces can look speckled up close.

- It acts on the selected splats, or on every splat in the scene when none is selected.
- **Amount** blends between the captured look (0) and scene lights only (1).
- It shows in **Rendered** view, and the scene needs at least one light. With no light the
  splats render black.
- The splat stays a splat. Switching it off removes everything it added.

This adds light; it does not remove any. The sun and shadows from the capture stay baked
into the colors, so new shadows appear next to the old ones. It suits a headlight or work
light, a change of mood, or a shadow from an object you add to the scene. The view-dependent
color of the capture is not used while it is on. What it does underneath, and the plans for
removing the captured light, are in [docs/LIGHTING_NOTES.md](docs/LIGHTING_NOTES.md).

## Headless (no Blender)

The same pipeline runs from the command line: Gaussian splat PLY files in, PLY files out.
It suits batch and render-farm jobs. `segment` needs a running ComfyUI with SAM3, as the
addon does; `fill` needs only Python and numpy. Run it from the folder above the addon:

```
python -m splat_sam3_seg.cli segment scene.ply --text excavator --fill --out-dir out
python -m splat_sam3_seg.cli fill scene_rest.ply scene_excavator.ply --out scene_filled.ply
```

- `segment` writes the object, the scene without it, and with `--fill` the scene with the
  ground repaired, plus a `result.json` with counts, timings and each object's center and
  box.
- `fill` is [Ground Fill](#ground-fill-experimental) on its own.
- Input is the standard binary 3DGS PLY. Output files stay in the input's frame; `--up`
  names the up axis (default `-y`, the usual frame of 3DGS training output).
- One text prompt per run: no clicks or hand edits.
- On a 2.5 million splat scene, `segment --fill` took about 70 seconds and `fill` about 10.

Options, outputs and limits are in [HEADLESS.md](HEADLESS.md).

## If something goes wrong

| Symptom | Try |
|---|---|
| Run fails at once | ComfyUI is not running or not at the address under Settings > ComfyUI |
| Text finds nothing | Lower Text Confidence, try a synonym, or use clicks |
| Text takes too much | Raise Text Confidence, add a Negative prompt or negative clicks |
| Small object is missed | Use a Points segment with 3 or more clicks, or crop to a box |
| Thin parts merge into solid shapes | The object is too small in the views: crop tighter |
| Ghost left after moving an object | Click hull: Select Inside, then Add Selection. Or Include Strays |
| Dark hole where an extracted object stood | Ground Fill |
| Touching objects count as one instance | Lower Instance Density |
| Splats go black with Scene Lights on | Add a light to the scene and use Rendered view |

## What is stored on the splat

| Attribute | Type | Meaning |
|---|---|---|
| `sam3_label` | INT | Segment index, -1 = none |
| `sam3_conf` | FLOAT | Share of views that agreed |
| `sam3_instance` | INT | Piece number within the segment, largest = 0 |

Hidden attributes keep what Re-apply Cleanup needs: `.sam3_raw` (the vote before cleanup,
-2 = outside the crop), `.sam3_seen`, `.sam3_stray`, `.sam3_manual` (hand edits) and
`.sam3_lock` (kept segments). The run's segment names, modes and clicks are in the object
property `sam3_run`.

Extracted objects carry the object property `sam3_removed_from` (the splat they were taken
out of) and, once Ground Fill has run under them, `sam3_ground_filled`.

While Scene Lights is on, a splat also has a `sam3_color` attribute (its base color) and
the shared material `SAM3 Scene Lights`. Both are removed when it is switched off.

## How it works

1. **Crop.** Auto (percentile, drops floaters), a box object, or the edit-mode selection.
2. **Render.** An orbit of orthographic views, rendered by the addon itself in numpy. Each
   splat is drawn as a round Gaussian and composited front to back, about 4 s per 1k view
   of 1M splats. Each view records which pixel every splat lands on and whether it is
   visible there.
3. **SAM3.** Every view goes through ComfyUI's `SAM3_Detect`. Text segments pass the
   prompt; Points segments project the clicked splats into each view where they are
   visible. Other segments' clicks act as negative points.
4. **Vote.** A splat gets a label when enough of the views that see it also mask it
   (**Min Vote**, **Min Views**).
5. **Propagate** (points only). Views where no click was visible are prompted again with
   splats already voted in.
6. **Cleanup** on a sparse voxel grid sized per segment, so the result does not depend on
   how much of the scene the crop covers:
   - Fill: unseen splats take the label most of their 3×3×3 voxel neighborhood has.
   - Smooth: a splat flips when 70% of its neighborhood is another class.
   - Islands: Points segments keep the pieces holding their clicks; Text segments drop
     pieces under 5% of their largest.
   - Contested: a splat two clicked segments both claim goes to the one whose clicks are
     nearer, measured through labeled voxels.
   - Strays (optional): faint splats join when their judged neighbors are mostly the
     segment; unjudged splats join when rays in 26 directions mostly hit the segment.
   - Instances: connected pieces on a finer grid.

**Zoom to Clicks.** A Points segment with 3 or more positive clicks gets a padded box
around them. Its views render only the splats in that box, so things in front no longer
hide the object. If the result presses against a face of the box, the box grows and the
segment runs again (up to 3 times). The segment cannot hold splats outside the final box.

`core.py`, `comfy.py` and `pngio.py` do not import `bpy` and can be scripted outside
Blender.

## Limits and what is next

- **The hole.** Moving an object out leaves the ground it stood on empty, and dark splats
  from under a vehicle can stay behind. [Ground Fill](#ground-fill-experimental) is a
  first answer for flat and gently sloped ground. Steep or patterned ground, and deciding
  which leftover splats belong to the vehicle, are still open; notes are in
  [docs/FEATURE_NOTES.md](docs/FEATURE_NOTES.md).
- **Touching objects** of the same kind can come out as one instance.
- **Per-view prompting.** Each view is prompted on its own, so a prompt that is ambiguous
  in some views gives a soft vote there. The cleanup settles most of it.
- **Speed** depends on the number of views, the resolution and the number of prompts.

Measured results on real scenes, including what failed, are in
[docs/TEST_RESULTS.md](docs/TEST_RESULTS.md).

## Older ComfyUI setups

Settings > ComfyUI > **SAM3 Nodes** > *ComfyUI-SAM3* switches to the custom nodes
[ComfyUI-SAM3](https://github.com/PozzettiAndrea/ComfyUI-SAM3) and
[sam3_3d_blender](https://github.com/chrisrogers3d/sam3_3d_blender) (for
`BlenderSAM3SaveMask`), with the checkpoint at `ComfyUI/models/sam3/sam3.pt`.

## Credits

By Chris Rogers and Claude. [chrisrogers3d.graphics](https://chrisrogers3d.graphics)

Segmentation by [SAM 3](https://github.com/facebookresearch/sam3) from Meta
([project page](https://ai.meta.com/sam3/)), run through
[ComfyUI](https://github.com/comfyanonymous/ComfyUI). MIT license, see [LICENSE](LICENSE).

Thanks to [SuperSplat](https://github.com/playcanvas/supersplat) (PlayCanvas) for the splat
editor and hosting at [superspl.at](https://superspl.at). The example splats were brought
into Blender with the
[SuperSplat Blender addon](https://github.com/playcanvas/supersplat-blender-extension).

The linotype splat in the Scene Lights section is by Paolo Tosolini ([@tosolini](https://superspl.at/user/tosolini)), CC BY 4.0. 

The bike in leaves is ["Autumn in the woods (Windberg, Freital/Germany)"](https://superspl.at/scene/8615117a) by Marc ([@hollmar](https://superspl.at/user/hollmar)), CC BY 4.0.
