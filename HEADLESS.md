# Headless command line

`cli.py` runs the addon's pipeline with no Blender: Gaussian splat PLY files in, PLY files out.
It suits a render farm or batch job. It uses the same code as the addon (`core`, `cleanup`,
`groundfill`, `locators`) with the addon's default settings, and `plyio.py` for the files.

## What it needs

- Python 3.10+ with numpy (the `fill` command needs nothing else).
- `segment` also needs a running ComfyUI with the native SAM3 nodes and
  `sam3.1_multiplex_fp16.safetensors` in `models/checkpoints`, as for the addon (see INSTALL.md).
  The GPU work happens in ComfyUI; the command itself is CPU and numpy.
- Input: standard 3D Gaussian Splatting PLY, binary little endian, SH bands 0 to 3. Compressed
  (SuperSplat `.compressed.ply`), SOG, SPZ and ASCII files are not read: convert them first.
- `--sog` (writing SOG files) also needs Node.js 22 or later; see [SOG export](#sog-export).

Run it as a module from the folder above the addon, or as a file:

```
python -m splat_sam3_seg.cli --help
python path/to/splat_sam3_seg/cli.py --help
```

## segment

```
python -m splat_sam3_seg.cli segment excavator_site.ply --text excavator --fill --out-dir out
```

Renders 17 views, asks SAM3 for "excavator" in each, votes a label per splat, runs the spatial
cleanup, and writes into `out/`:

| File | Content |
|---|---|
| `excavator_site_excavator.ply` | the segment (with `--per-instance`: `_excavator_01.ply`, `_02`, ..., small leftovers in `_excavator_rest.ply`) |
| `excavator_site_rest.ply` | the scene without the segment |
| `excavator_site_filled.ply` | with `--fill`: the rest with the ground repaired under each object |
| `excavator_site_<object>_under.ply` | with `--leftovers`: splats the fill removed from above the ground |
| `excavator_site_excavator.sog`, `_rest.sog`, `_filled.sog` | with `--sog`: a SOG file next to each PLY above, except the `_under` ones; listed in `result.json` under each object as `sog` |
| `result.json` | counts, settings, wall time per stage, and per object its center, box center, half extents, yaw and box axes |
| `excavator_site_sam3/<run>/` | the rendered views and SAM3 masks, for checking a result |

Useful options: `--negative` (things that must not be in the segment), `--confidence`,
`--min-opacity`, `--azimuths`, `--resolution`, `--comfy URL`, `--sog`, `--convert-command`, and
the fill options below.
Everything else takes the addon's defaults.

## fill

```
python -m splat_sam3_seg.cli fill excavator_site_rest.ply excavator_site_excavator.ply --out filled.ply
```

Ground repair only, the addon's Fill Ground: removes what is left above and under each object's
footprint and covers it with ground patches copied from nearby. Options: `--margin`,
`--no-shadow`, `--shadow-level`, `--recolor`, `--seed`, `--leftovers`, `--json FILE`, `--sog`,
`--convert-command`. All files must share one frame, as the outputs of `segment` do.

## SOG export

```
python -m splat_sam3_seg.cli fill excavator_site_rest.ply excavator_site_excavator.ply --out filled.ply --sog
```

`--sog` (on `segment` and `fill`) also writes a `.sog` with the same name next to each output
PLY (`filled.sog` here), the small web format of PlayCanvas and SuperSplat. It is optional and
the tool needs nothing extra without it. The conversion is done by an outside program, by
default `npx --yes @playcanvas/splat-transform@latest -w {input} {output}`, which needs
Node.js 22 or later; the first run downloads splat-transform. Use `--convert-command` to run
another command: `{input}` is replaced by the PLY and `{output}` by the `.sog` file, and the
program picks the format from the extension. SOG is lossy. If the program is missing or fails,
the command prints why and exits with 1, and the PLY files already written stay.

## Frames

The pipeline works Z up. `--up` names the up axis of the files (`+z -z +y -y +x -x`); the
positions are rotated on the way in, and output files are written in the input's frame. The
default, `-y`, is the Y-down frame of 3DGS training output: the same rotation the SuperSplat
Blender importer puts on the object, so results match the addon's. `result.json` gives centers
and box axes in the file frame, and the yaw about the up axis.

## Behavior

- Progress lines on stderr. Exit code 0 = done, 1 = failed (one-line reason on stderr; add
  `--debug` for a traceback), 2 = bad arguments.
- Files are written as `<name>.part` and renamed when complete. Existing outputs are overwritten.
- Same input, same `--seed`: same output. Every property of the input is kept, including ones the
  tool does not read; copied ground splats get new positions and a brightness gain on their color.

## Limits

- One text segment per run; no clicked points, Keep Result, Include Strays or hand edits.
- The views orbit the whole crop (360 degrees, starting at azimuth 0), not the viewport direction.
- The whole file is held in memory, plus copies for the outputs.
- With `--per-instance --fill`, each piece is filled in turn, as in the addon; a small piece can
  take back part of the previous fill.
- Time on a 2.5M splat scene: about 70 s for `segment --fill` (most of it rendering the views),
  10 s for `fill`.
