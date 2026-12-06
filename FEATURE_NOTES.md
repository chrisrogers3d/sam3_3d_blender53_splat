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

## Ground tools: cleaning up where an object was removed (plan, 2026-12-06)

Next phase. Main test case: the bike in leaves. Second: the truck scene, which has many
vehicles. After an object is extracted the ground under it has vague black splats and no
real ground. Wanted: something like Photoshop's clone brush for splats, so the footprint
gets plausible ground including the clutter (leaves, gravel) around it. Unreal is the
final destination, so the smooth ground can become a height field, but the clutter near
the object is painted in as splats.

### Prior art (searched 2026-12-06; read from articles, repos not yet opened)

Splat clone/heal brushes do exist, both very recent:
- **Gaussian Splat Patch** (Tim Fennell, v0.1.12, GPL-3.0, free, Blender 5.3):
  brushes Erase, Select, Clone, Heal, Spot Heal, Bridge, Restore. Clone copies splats and
  rotates them to the target surface normal, keeps SH. Bridge fills an empty hole from
  its rim. Own PLY export. https://github.com/timfennell/blender-splat-patch
- **Splat Repair 0.1.0** (Nicolas Drum, Apache-2.0, standalone, Windows): Clone Stamp,
  Move, floater clean-up; Fast Fill (fits the surrounding surface, copies nearby splats,
  about 1 s) and Deep Fill (renders a view, LaMa inpaint, lifts back to splats, about
  20 s on a 4090). Floors are named as an easy case; strong repeating relief is hard.
  https://github.com/NicolasDrum/splat-repair
- Research needs per-scene optimisation and the training images, which we do not have:
  GScream, InFusion, AuraFusion360, Inpaint360GS, GPGS (AAAI 2026, code released),
  DiGA3D. InstaInpaint is feed-forward but a trained reconstruction model.
- Nothing found on Hugging Face (no Space or model for splat inpainting).

Neither tool is ground-specific and neither knows what was removed. That is the gap:
we have the removed object's segment, so the footprint, the junk under it and the
ground around it can all be found automatically.

Licence note: Splat Patch is GPL-3.0 and this addon is MIT, so use it side by side, do
not copy its code. Splat Repair is Apache-2.0.

### Phase 0: try the existing brushes first (no code)

On the bike scene after extraction: Splat Patch Bridge / Spot Heal / Clone on the
footprint, and Splat Repair Fast Fill and Deep Fill on an exported PLY. Record time,
clicks and a top view and a low-angle view of each. This decides how much to build.

### Phase 1: what we add (automatic, ground-aware)

1. **Footprint.** Project the removed segment straight down onto the ground: the area to
   repair, as a mask in a top-down view.
2. **Junk under the object.** Render with and without the object; splats in the footprint
   that only show once it is gone, sit above the local ground and are dark or stretched
   are the candidates. Enclosed by the object's hull: they go with the object. The rest
   are removed (hidden, restorable).
3. **Local ground surface.** Fit a plane, or a low-order height field for uneven ground,
   to the ground splats in a ring around the footprint.
4. **Fill.** Copy ground splats, clutter included, from the ring into the footprint,
   placed on the fitted surface, rotated to its normal, colour matched to the rim.
   Patch-based so leaves stay whole. Then hand over to a brush (ours or Splat Patch) for
   touch-up.
5. **Height field for Unreal.** Export the fitted ground as a height field with a colour
   texture; the clutter stays as splats on top.

Optional later: a 2D inpaint of the top view (LaMa or Qwen Image Edit through ComfyUI)
as the source for the fill instead of cloning.

### Tests (join the regression set)

- Cases: bike footprint; three or four vehicles in the truck scene.
- Measures: footprint coverage from above (no hole), colour and brightness statistics of
  the fill against the ring, no splat left above ground height plus a tolerance, splat
  density against the ring, time. Plus top and low-angle sheets for a human check, since
  "does not stand out" is a visual judgement.

## Highlight nearby splats on click

In Click Points mode a click already sticks to the splat under the cursor. Idea (user):
the click also highlights the splats spatially close to it, so the user sees what the
click "touches" before running SAM.
- Open questions: radius (fixed, or from local density / the segment voxel size), plain
  distance vs connected neighbours only, and whether the highlight is just feedback or
  also becomes a seed/region for the segment.

## Regression tests (plan, 2026-12-06)

Goal: run the same prompts and clicks on a fixed set of splats after every change and
measure what moved, so a new feature cannot quietly break an old one. First known case:
"crown" could be selected before, later it seemed to act as a negative prompt.

### Test case = splat + prompts + approved result

- `case.json`: splat file, segments (text, clicks in object space, Not, mode), all run
  settings, a short note on what a good result looks like.
- `baseline.npz`: the approved label and instance per splat, plus the masks SAM returned.
- Captured from the panel: a "Save as Test Case" button writes both from the active
  object, so cases come out of normal testing instead of being written by hand.

### Scenes (most variance first)

| Kind | Scene | What it stresses |
|---|---|---|
| Wide open | trucks / excavator yard | zoom box, small object in a big scene, ground |
| Tight, similar objects | nutcracker shelf | touching figures, instances, hair |
| See-through, thin parts | bike in leaves | spokes, Not prompt, helper clicks |
| Tabletop, soft surfaces | fruit bowl | deep splats inside translucent skin (studio light); the case the spatial cleanup was built for |
| Interior | exhibition room | walls, large flat segments |
| Small / macro | carder bee | never gave a good result: kept as a known-fail case to track, not a pass/fail gate |

Splats stay out of the repo (size, other people's captures): a manifest lists where each
came from and a checksum; the files live in a local data folder.

Focus (user, 2026-12-06): two main use cases decide which scenes matter most:
1. industrial site scanning / robotics / simulation (trucks, excavator, construction site);
2. hobbyists and content producers cleaning up scans (nutcracker, bike, fruit).

### Two layers

- **Replay (seconds, no ComfyUI):** the saved masks are fed back in place of SAM. Tests
  vote, cleanup, voxel sizing, instances, zoom box logic. Only valid while the rendered
  views are unchanged; if they change the runner says so and asks for a full run.
- **Full (minutes, needs ComfyUI):** renders, calls SAM3, runs everything. Catches changes
  in rendering, prompting and the ComfyUI workflow.

### What is measured, per segment

- Overlap (IoU) with the approved result, splats gained and lost.
- Instance count, zoom box size, number of SAM calls, run time.
- Hard checks: no segment empty, zoom box within its cap, no crash.
- Pass / warn / fail on IoU (start at 0.95 / 0.85). The noise floor is measured by running
  each baseline twice, since SAM output shifts a little between runs.

### Approved result is not ground truth

A difference can be an improvement. The report shows, per changed segment, a contact
sheet of the splats gained and lost; `--accept` makes the new result the baseline.
For two scenes (one wide, one tight) a hand-corrected result gives a real accuracy figure.

### Build order

1. Save as Test Case + headless runner (full layer) on nutcracker and trucks.
2. Comparison and report (table + sheets), `--accept`.
3. Replay layer.
4. Remaining scenes; "crown" as the first regression case.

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
