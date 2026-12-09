# Lighting notes: what Scene Lights does now, and plans for de-lighting

Working notes, not user documentation.

## What exists now

**Scene Lights (experimental)**, in the Display section, adds light to a captured splat. It does
not remove any.

- It writes each splat's base color (the SH DC term, converted to scene-linear) to a
  `sam3_color` point attribute and assigns one shared material, `SAM3 Scene Lights`.
- The material mixes two shaders that use that color: an emission shader (the splat as
  captured) and a diffuse shader (the same color lit by the lights in the scene). The
  **Amount** slider is the mix: 0 is the capture, 1 is scene lights only.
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
- **No material estimate.** Every splat is a fully rough diffuse surface.

Good for: a headlight or work light, a mood or time-of-day tint, a contact shadow from an
object added to the scene. Seen once, by eye, on one scene (a truck yard, 20 million
splats).

Related: the **Points / 3D Gaussian Splat** switch above it draws a splat as plain points.
Points take the same light, as hard spheres (Cycles) or squares (EEVEE). It is a diagnostic
view of where the splat centers are, not part of this feature.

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
