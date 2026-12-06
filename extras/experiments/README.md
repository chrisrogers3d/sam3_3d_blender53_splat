# Experiments

Scratch tests kept for reference. Experimental: not part of the addon, not maintained,
no error handling. Results are written up in `TEST_RESULTS.md` at the repo root.

All of them run outside Blender with any Python that has numpy, against a running ComfyUI
(127.0.0.1:8188) with the native SAM3 nodes and `sam3.1_multiplex_fp16.safetensors`.
They load `core.py`, `comfy.py` and `pngio.py` straight from the repo.

Data: an `.npz` with `pos`, `col`, `alpha`, `scale`, `src` next to the scripts, made with
`dump_splats.py` inside Blender. Data and outputs are git-ignored. Pick the file with the
`NPZ` environment variable (default `bike_leaves.npz`).

| Script | What it does |
|---|---|
| `dump_splats.py` | In Blender: dump splat arrays of chosen objects to `.npz` |
| `excl_test.py B` | Full pipeline with a text segment and a Not prompt ("leaves", not "bicycle"); `C` runs "bicycle" alone |
| `combo2d.py <run_dir> <view> "<[[x,y],...]>" <out.png>` | One saved view: text masks and click masks side by side |
| `video_test.py <frames> <prompt> <threshold> <max_objects>` | Orbit rendered as video frames, `SAM3_VideoTrack` vs per-frame `SAM3_Detect`, voted on the splats. Writes frames to `video/`, sheet name from `SHEET` |
| `video_init.py <start_frame>` | Tracker seeded with a first-frame mask ("bicycle" minus "leaves"); reuses the frames `video_test.py` uploaded. Returned empty masks when tried |

Example: `NPZ=bike_leaves_joined.npz python video_test.py 48 bicycle 0.5 1`
