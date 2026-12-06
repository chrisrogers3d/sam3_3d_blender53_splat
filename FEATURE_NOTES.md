# Feature notes (not built)

## Clean up after removing a vehicle (construction-site splats)

Problem: after a parked vehicle is segmented and moved, the spot it stood on shows
- black splats that stick up from the ground under where the vehicle was, and
- a hole or smeared ground, because the capture never saw that area.

Some of the black splats belong to the vehicle (axles, underbody). Most are probably
shadow filler: the dark, rarely seen volume under the vehicle is poorly constrained in
training. Unverified on a real vehicle splat.

### 1. Find the under-vehicle splats by rendering

Once the vehicle segment exists, they are easy to find by rendering (user's idea):
- Render the scene with and without the vehicle segment from the same views, top-down first.
- Splats that only become visible once the vehicle is gone, inside its footprint, are the candidates.
- Extra tests if needed: dark colour, above the fitted ground plane, large or elongated scale.

### 2. Assign them

- Candidates enclosed by the vehicle's hull (the splat-to-mesh group in `extras/splat_to_mesh`,
  or the voxel fill in `cleanup.py`) go with the vehicle so they move with it.
- The rest are deleted.

### 3. Fill the ground

Goal: good enough not to stand out, not a faithful reconstruction. The ground where a
vehicle was parked is locally flat even on a sloped site.
- Fit a local plane to the ground splats around the footprint.
- Render the footprint straight down the plane normal, inpaint that one image
  (Qwen Image Edit or similar through ComfyUI), spawn flat splats on the plane from the
  inpainted pixels. One view, so no multi-view consistency problem.
- Cheaper fallback: clone nearby ground splats into the footprint.

## Highlight nearby splats on click

In Click Points mode a click already sticks to the splat under the cursor. Idea (user):
the click also highlights the splats spatially close to it, so the user sees what the
click "touches" before running SAM.
- Open questions: radius (fixed, or from local density / the segment voxel size), plain
  distance vs connected neighbours only, and whether the highlight is just feedback or
  also becomes a seed/region for the segment.

## Regression tests

Proper regression tests so a new feature cannot quietly break an old one (user,
2026-12-06: "crown" could be selected before, now it seems to act as a negative prompt;
examples to follow).
- A few small saved splats with known-good prompts (text, clicks, text + clicks, Not) and
  the expected segment per prompt.
- Run headless (background Blender or plain Python on dumped arrays, as the scratch tests
  do now) against ComfyUI and compare labels with the stored result: splat-count and
  overlap thresholds, not exact equality, since SAM output shifts slightly.
- Cached masks for the pure-logic parts (vote, cleanup, zoom box growth) so those tests
  run without ComfyUI.

## Save debug views

Option to save debug views for debugging a solve.
- Already saved per run in the work dir: every rendered view and every mask.
- Missing: an on/off option and a chosen folder, the prompt points drawn on the views,
  the Not masks next to the segment mask, the zoom box per segment, one contact sheet per
  segment, and the settings used for the run.

## Related findings (2026-12-05, bike in leaves)

- `SAM3_VideoTrack` over a 48-frame orbit gives much steadier masks than per-view prompts
  (1.6% vs 31% of splats with a split vote, 15 s vs 37 s) but tracks whatever the first
  detection contains, leaves included. Seeding it with a first-frame mask returned empty
  masks; cause not found.
- A watertight hull per segment would be a useful debug view ("Show Hull").
