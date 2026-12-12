# Test results

Notes from testing the addon on real splats. Each entry says what was run, what came out,
and what is still unverified.

## Forestry harvester: Ground Fill piled the copies into a cone (2026-12-12)

Scene: a harvester in a forest, extracted as 12 objects (whole machine twice, arm, cabs,
wheels), then Fill Ground under all 12.

- Before: the ground height map rose to 3.8 m inside the repair area and the copied leaves
  followed it, a cone about 4.5 m tall. Cause: the height of a cell is taken from whatever
  holds its opacity, so a cell with a leftover of the machine (or a tree trunk) and no
  ground counted as ground, and the smooth fill rose to it.
- Change: cells that stick out more than 0.3 m above (0.6 m below) the local ground level
  are ignored and filled in like the footprint. The local level is the lower quartile of
  the heights in 1 m blocks, relative to a robustly fitted plane. A new **Flatten** control
  (`--flatten`, default 0.5) pulls the repair toward the plane of the ground around it.
- Run: `groundfill.plan()` on the scene's arrays, the 12 objects in turn. Copies more than
  0.5 m above the surrounding ground: about 129,000 before, 0 after; highest copy under 0.2 m
  above the median ground. Then the Fill Ground operator in Blender 5.3 in background mode
  on the same file: finished, 1,507,557 splats copied, no cone in side views of the result.
- Not checked: the rendered look in the viewport, a scene on a slope or with real bumps
  under the object, the excavator and truck scenes with the new code, Flatten at 0 and 1.

## Excavator: ghost left behind after Extract (2026-12-07)

Scene: a construction-site capture, 2.48M splats, one excavator. Text "excavator" plus
8 helper clicks gave a good segment (352k splats). After Extract and moving the excavator,
a ghostly excavator with seat and yellow haze stayed in the original.

Cause: the capture has very low opacities (median 0.03). Min Opacity 0.02 leaves 846k
splats (40% of the scene) out of segmentation, about 155k of them in among the excavator's
own splats. They never get a label, so Extract leaves them. Splats hidden inside the cab
were a much smaller part (thousands).

Fix: the per-segment option **Include Strays** (off by default, runs after cleanup, only
adds splats). On this scene, tested on a temporary copy of the data, not through a fresh
panel run:

| | Splats |
|---|---|
| Excavator without the option | 355,813 |
| Added: faint splats whose judged neighbors are mostly excavator | +160,498 |
| Added: unjudged splats with excavator voxels on all six sides | +5,175 |

Rendered alone, the added splats form a complete faint excavator, cab included. Rendered
without them, the ghost is gone from the original.

Still left: a clump of large dark and yellow splats low under the body (about 6k splats,
many never visible in any view). They are not enclosed on all sides, so the option does
not take them. This is the under-vehicle junk in the ground tools plan.

Second round, against 5,377 leftover splats the user selected by hand as belonging to
the excavator (mostly large splats inside the body, which is open underneath):

- The first enclosed rule (segment voxels on all six axis sides) missed most of them,
  the downward side being the one that failed. It was replaced by rays in 26 directions
  with an **Enclosure** setting (default 0.8). At 0.8 a re-run catches 3,386 of the 5,377
  and 1,458 splats the user had not selected (653 of those at ground level).
- The convex hull of the segment's 8 positive clicks holds 2,764 leftover splats, 2,763
  of them in the user's selection. So a hull of well-placed clicks is a precise manual
  tool, though it covers only the volume between the clicks.
- No automatic rule got all of them, so the panel has hand edits: Show Click Hull,
  Select Inside, Add Selection, Remove Selection. Hand edits survive Re-apply Cleanup.
  The operators were tested on a temporary object; the hull drawing in the viewport was
  not checked by eye.

A convex hull of the whole segment was measured as an alternative and rejected: 212k leftover splats lie inside
the excavator's convex hull, 19k of them clearly seen and judged as not excavator (ground
and air under the boom).

## Bike lying in leaves (2026-12-05)

Scene: an outdoor forest capture, 5.35M splats, with a mountain bike lying on fallen
leaves. Leaves show through the spokes in every view and touch the tires.
Setup: Blender 5.3, ComfyUI 0.37.0 native `SAM3_Detect`, `sam3.1_multiplex_fp16`,
17 views (8 azimuths at 10 and 40 degrees elevation, plus top), 1024 px.

### What gave a good bike

Everything here is per view: each rendered view goes to `SAM3_Detect` on its own and the
splats are voted across views. No video tracking is involved.

1. **Bike by clicks in the full scene.** A Points segment with about 30 clicks on the
   bike, run with the forest around it. This caught the black handlebar. Text "bike" on
   the full scene was poor, and on a chopped-down scene both text and clicks kept missing
   the handlebar.
2. **Extract** the bike segment into its own object (330k splats, bike plus leaves).
3. **Leaves by text on the extracted object.** A Text segment "leaves" at confidence 0.2,
   then Extract. This removes the leaves but also takes the brake discs and spokes.
4. **Not field.** "leaves" with "bicycle" in the segment's Not field: the leaves segment
   gets 138k splats and about 35k splats that step 3 took (mostly discs and spokes) stay
   on the bike. 142 s.

Limits of step 4: it was run outside Blender on the dumped splat arrays, without the
cleanup step, and has not yet been confirmed in the panel. A thin haze of leaf splats
stays on the bike side and a few gray bits remain in the leaves.

### Findings on prompts

- **Confidence matters per prompt.** "bicycle" at 0.2 on the extracted object took 318k of
  the 330k splats, leaves included. In a single top view at 0.5 it masked the bike
  cleanly, handlebar included.
- **Small parts.** In one top view, text "brake disc" and a single click on a disc each
  masked the disc cleanly. Four clicks spread over both discs selected the whole bike.
  This is why each negative helper click on a text segment is sent to SAM on its own.
- **Text and clicks are separate paths in `SAM3_Detect`.** Given both, the node unions the
  two masks; negative points do not affect the text mask. The addon therefore combines
  them itself (positives add, negatives and Not prompts subtract).

### Zoom box bug (fixed in 346f93d)

In the full-scene click run the zoom box grew to 5.3 x 4.6 x 4.4 m, the whole scene, so
the bike was 1 to 2% of each image and SAM masked the wheels as solid discs. Leaves at the
box edge counted as "the object touches the box" and made it grow again each round. The
box now grows only for splats most views agree on and never beyond the first box plus its
own size per side. The fix is not yet re-tested on this scene. Before the fix, setting
Re-runs to 0 avoided it.

### SAM3.1 video tracker experiment (not in the addon)

Question: does tracking one prompt through an orbit beat prompting each view?

Method: a 48-frame orbit at 25 degrees elevation with fixed framing, 1024 px, of the
extracted bike with its leaves. All frames to `SAM3_VideoTrack` with text "bicycle",
detection threshold 0.5, max 1 object, then `SAM3_TrackToMask`. Compared with
`SAM3_Detect` on the same 48 frames one by one, same prompt and threshold. Splats voted
across the 48 frames in both cases.

| | Video tracker | Per frame |
|---|---|---|
| SAM time for 48 frames | 15 s | 37 s |
| Splats with a split vote (20-80% of views) | 1.6% | 31% |
| Splats labeled bicycle (of 330k) | 325k | 320k |

- The tracker is faster and far more consistent between views.
- It is consistently wrong on this scene: it tracks bike and leaves as one object, because
  the first detection includes the leaves.
- Seeding the tracker with a first-frame mask ("bicycle" minus "leaves") returned empty
  masks in every frame. Cause not found.
- Caution: a first run of this test looked excellent (155k splats, no leaves) only because
  it used the bike object after it had been moved away from the leaves in the scene. The
  numbers above are from the rerun with the leaves in place.

Status: experiment only. The scripts are in `extras/experiments` (see its README); the splat data is not in the repository.
