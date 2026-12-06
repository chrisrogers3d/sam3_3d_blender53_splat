# Test results

Notes from testing the addon on real splats. Each entry says what was run, what came out,
and what is still unverified.

## Bike lying in leaves (2026-12-05)

Scene: an outdoor forest capture, 5.35M splats, with a mountain bike lying on fallen
leaves. Leaves show through the spokes in every view and touch the tyres.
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
stays on the bike side and a few grey bits remain in the leaves.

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
| Splats labelled bicycle (of 330k) | 325k | 320k |

- The tracker is faster and far more consistent between views.
- It is consistently wrong on this scene: it tracks bike and leaves as one object, because
  the first detection includes the leaves.
- Seeding the tracker with a first-frame mask ("bicycle" minus "leaves") returned empty
  masks in every frame. Cause not found.
- Caution: a first run of this test looked excellent (155k splats, no leaves) only because
  it used the bike object after it had been moved away from the leaves in the scene. The
  numbers above are from the rerun with the leaves in place.

Status: experiment only. The scripts are in `extras/experiments` (see its README); the splat data is not in the repository.
