# Lighting notes: what Scene Lights does now, and plans for de-lighting

Working notes, not user documentation.

## What exists now

**Scene Lights (experimental)**, in the Display section, adds light to a captured splat. It does
not remove any.

- It writes each splat's base color (the SH DC term, converted to scene-linear) to a
  `sam3_color` point attribute and assigns one shared material, `SAM3 Scene Lights`.
- The material mixes two shaders that use that color: an emission shader (the splat as
  captured) and a Principled BSDF (the same color lit by the lights in the scene). The
  **Amount** slider is the mix: 0 is the capture, 1 is scene lights only.
- Roughness and metallic of the Principled BSDF come from a per-splat `sam3_surface`
  attribute (x = roughness, y = metallic). Switching Scene Lights on fills it with the
  slider values (default 1 and 0, matte). **Set on Object** writes the sliders to all
  splats of the selected objects; **Set on Segment** writes them to the splats of the
  active segment (`sam3_label` equal to the segment index).
- The object stays a Gaussian splat, so it keeps the soft splat look. It works in EEVEE and
  Cycles, in Rendered view. Splats cast and receive shadows; Cycles traces them, EEVEE's
  are subtler.
- Switching it off removes the attribute and the material.

What it is not:

- **Not relighting in the research sense.** The capture's own sun, sky and shadows are
  baked into the splat colors. New light multiplies colors that are already lit, so new
  shadows appear next to the old ones.
- **No view-dependent color.** Only the base color is used; the higher SH bands are ignored
  while it is on.
- **No material estimate.** Roughness and metallic are set by hand, per object or per
  segment. Nothing is measured from the capture.

Good for: a headlight or work light, a mood or time-of-day tint, a contact shadow from an
object added to the scene. Seen once, by eye, on one scene (a truck yard, 20 million
splats).

Related: the **Points / 3D Gaussian Splat** switch above it draws a splat as plain points.
Points take the same light, as hard spheres (Cycles) or squares (EEVEE). It is a diagnostic
view of where the splat centers are, not part of this feature.

## Normals: tested December 2026

Question: would lighting improve if each splat got a normal from its thin axis, the way
the relighting papers do it?

Answer: Blender 5.3 already does this. A splat object is shaded with its thin axis as the
normal, flipped to face the viewer.

- Test: the excavator splat (421k splats) in a headless Blender 5.3. The thin axis (the
  rotation's axis with the smallest scale) was written to a point attribute, flipped toward
  the viewer in the shader, and rendered as a color next to the Geometry node's Normal.
- Result: the two pictures agree. Median angle between them 0.0 degrees in Cycles and in
  EEVEE; 90% of pixels within 0.0 degrees (Cycles) and 0.8 degrees (EEVEE).
- So a thin-axis normal attribute adds nothing, and none was added to the addon.

Other things the test showed:

- A custom normal can be fed in. A FLOAT_VECTOR point attribute read with an Attribute
  node works as the BSDF's Normal input in both engines.
- The Vector Transform node (object to world) returned unusable values on a splat object,
  with type Normal and with type Vector. A custom normal has to be stored in world space,
  and rewritten when the object is rotated.
- Roughness and metallic respond to the light direction: in both engines on the excavator,
  and in Cycles on one extracted group of trucks (1.5 million splats). The highlight is speckled:
  neighboring splats point in slightly different directions. Half of the excavator's
  splats have a thin axis under 4% of the middle axis, so they are flat discs, but one in
  ten is above 65% and has no clear normal.

If cleaner highlights are wanted, the next step is smoother normals in a world-space
attribute: either each splat's normal averaged with its neighbors', or normals transferred
from the mesh that `extras/splat_to_mesh` builds. Not started.

## Materials: where this could go

Now: hand-set values per segment (above). Tested headless on the excavator with a made-up
segment (half of the splats): only that half changed, in Cycles and EEVEE.

### Result on a real scene: a race car (2026-12-10)

Run by the owner in the Blender 5.3 viewport, on a race car splat with glass, painted
metal, bare metal and rubber. Judged by eye from one screenshot of the rear of the car.

- Segmentation by material word worked well enough. SAM3 separated the materials on this
  scene.
- The look did not hold up. With Metallic at 1 the bare metal shows blotches and does not
  read as shiny metal. Judged not worth pursuing in this form.

Why, as far as we can tell (reasoning, not measured):

- A metal look needs a reflection that moves smoothly over a curved surface. Each splat
  has its own direction, so neighboring splats reflect different things. Patches that
  happen to face the light sit next to patches that do not.
- The capture's own highlights are baked into the splat colors. The metallic reflection
  is tinted by that color, so old and new highlights stack.
- The scene had little to reflect: lights and a plain world.

What would have to come first: smoother normals (from a mesh, or averaged over neighbors)
and a de-lit base color. Both are in the sections below. Until then, Roughness at
moderate values gives a wet or satin look (seen on the truck group); Metallic is not
useful.

Status: the sliders and the Set on Segment / Set on Object buttons exist only on the
`splat-normals` branch. The branch is kept and not merged.

Ideas, none started:

- Opacity. A splat surface is several half-transparent layers, so light is shaded on
  splats behind the visible surface too. Untested how much of the speckle this causes; a
  first check is to light only splats above an opacity threshold.
- Roughness from the capture's view-dependent color (the higher SH bands): a splat whose
  color changes a lot with the view is shiny. Numpy only; would also read sun glints as
  shininess.
- A model that predicts roughness and metallic maps from rendered views, voted back onto
  the splats through the existing render and vote pipeline. See the research below.

## Future research: materials from a model, and splats in USD

From a web search on 2026-12-09 by a research agent. It reported only pages it opened; the
findings were not rechecked, and no model below has been run here.

### Models that estimate material maps from an image

| Model | Outputs | License as stated on its pages | Notes |
|---|---|---|---|
| [DiffusionRenderer, Cosmos version](https://github.com/nv-tlabs/cosmos1-diffusion-renderer) (NVIDIA) | base color, roughness, metallic, normal, depth | code Apache 2; weights NVIDIA Open Model License, card says commercial use allowed | The only one with all four maps and trained partly on real video. About 16 GB VRAM for images, about 56 GB of weights. ComfyUI node: [comfyui-materia](https://github.com/NicholaiVogel/comfyui-materia) (GPL-3.0) |
| [Marigold V2](https://github.com/huawei-bayerlab/marigold-v2) | albedo, depth, normals | Apache 2 (base model Qwen-Image-Edit has its own license) | No roughness or metallic. Indoor synthetic training. Native in ComfyUI |
| [Marigold-IID appearance](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) | albedo, roughness, metallic | code Apache 2; weights CreativeML Open RAIL++-M | Indoor synthetic training |
| [RGB-X](https://github.com/zheng95z/rgbx) (Adobe) | albedo, roughness, metallic, lighting | noncommercial research only | Indoor training |

Checked and set aside: the first DiffusionRenderer release (non-commercial, no roughness or
metallic listed), Intrinsic Image Diffusion (indoor), IntrinsicAnything (no roughness or
metallic), IDArb (no weights released), Material Anything (takes a mesh). No LoRA for
Qwen-Image-Edit or FLUX that produces material maps could be confirmed.

Not verified for any of them: quality on outdoor scans.

### The same idea, published

[MatSpray](https://arxiv.org/abs/2512.18314) predicts base color, roughness and metallic
per view with a diffusion model (DiffusionRenderer in its experiments) and projects them
onto the Gaussians, with a step that makes the views agree. No code was found. This is the
render, predict and vote loop the addon already runs with SAM3, with a different model and
a `sam3_surface` attribute as the target.

Possible experiment: run the Cosmos DiffusionRenderer on the views the addon renders, vote
roughness and metallic per splat, and compare with hand-set values per segment.

### Splats in USD

The end goal is splats in USD files that Omniverse and other tools load.

- OpenUSD 26.03 ships a splat schema, `ParticleField3DGaussianSplat` (UsdVol), with
  `positions`, `orientations`, `scales`, `opacities`,
  `radiance:sphericalHarmonicsDegree` and `radiance:sphericalHarmonicsCoefficients`
  ([docs](https://openusd.org/dev/user_guides/schemas/usdVol/ParticleField.html)).
- Isaac Sim 6.x loads it; NVIDIA's NuRec format is being replaced by it. NVIDIA's asset
  rule for it needs Kit 110.1 or later.
- Omniverse treats splats as self-emissive: lights do not brighten them, they receive
  shadows from other geometry, casting shadows is opt-in
  ([docs](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html)).
- No convention was found, in USD, PLY, SPZ or glTF, for roughness, metallic or normals
  per splat. The glTF extension KHR_gaussian_splatting says the material must be ignored.
  Custom primvars are valid USD, but no tool is known to read them.
- Blender 5.3 imports USD splats and reportedly has no splat export. This comes from two
  news articles; the official Blender pages could not be opened. Check in Blender first.

What follows: a USD exporter for segmented, extracted splats would fill a gap. Scene
Lights and materials cannot travel to Omniverse as data today; a lit look would have to be
baked into the splat colors before export.

## Plans for de-lighting (removing the captured light)

State of the field, from a search in December 2026 (search summaries only, papers not
read): published methods remove lighting while the splat is trained from the source photos.
Nothing was found that de-lights a finished splat.

### Step 1: divide out the sun with the geometry we already have

Outdoor captures have one sun.

1. Estimate the sun direction from the shadows in the capture.
2. For every splat, work out whether it sees the sun. This is the shadow pass Cycles
   already produces when a sun light is placed in the scene.
3. Fit a sun color and a sky color so that shadowed and sunlit ground of the same material
   come out equal.
4. Divide: base color = captured color / (sun x visibility + sky).

Numpy plus one bake. No model, no source photos. Expected to handle hard sun shadows well
and soft bounce light and reflections poorly. Scene Lights would then add light to a splat
whose sun has been removed, so the two no longer stack.

### Step 2: a de-lighting model through the existing pipeline

The addon already renders views, sends them to a model and votes the answer back onto the
splats. Replace SAM3 with a model that returns base color, such as NVIDIA's
[DiffusionRenderer](https://research.nvidia.com/labs/toronto-ai/DiffusionRenderer)
([code](https://github.com/nv-tlabs/diffusion-renderer)), and vote a de-lit color per
splat. Risks: views that disagree with each other, and the license (NVIDIA source license,
check before any commercial use).

### Step 3: full inverse rendering

Needs the source photos and a retrain.

- Outdoor methods that split sun, sky and bounce light while fitting the splat:
  [ROS-GS](https://arxiv.org/abs/2509.11275), [GaRe](https://arxiv.org/abs/2507.20512).
- Indirect light: [RadioGS](https://arxiv.org/abs/2603.01491).
- Differentiable renderers that can ray trace Gaussian primitives (Mitsuba 3, NVIDIA's
  ray-traced splat renderers) could optimize a sun, a sky and per-splat base color against
  the capture. A research project: slow, and sensitive to the starting guess. Not verified
  beyond general knowledge.

The arXiv links above were built from search results and have not been opened.
