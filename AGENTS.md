# Notes for coding agents

Read this before changing the repository. The README is written for users of the add-on;
this file is for whoever works on the code.

## What this is

A Blender 5.3 add-on that segments Gaussian splat point clouds with SAM3. It renders views
of the splat, sends them to SAM3 through a running ComfyUI server, and votes the masks
back onto the splats. The same code also runs from the command line without Blender.

The repository root is the add-on package itself: Blender loads it as `splat_sam3_seg`.

## Layout

| Path | What it holds |
|---|---|
| `__init__.py` | `bl_info` (the version lives here) and registration |
| `ops.py`, `props.py`, `ui.py` | Operators, properties and panels |
| `draw.py`, `keymap.py`, `about.py` | Viewport overlay, hotkey and preferences, About popup |
| `splatio.py` | Point cloud attributes to and from numpy (needs `bpy`) |
| `core.py` | The multi-view segmentation, pure numpy |
| `cleanup.py`, `groundfill.py`, `locators.py` | Label cleanup, ground repair, box fitting; numpy, no `bpy` in the math |
| `comfy.py` | ComfyUI HTTP client |
| `plyio.py`, `pngio.py` | PLY and PNG read/write, numpy only |
| `export.py` | Export PLY and USD: moving splats into another frame (with SH rotation) and writing the files; numpy, `pxr` only for USD. `convert()` runs the outside SOG converter |
| `cli.py` | Command line without Blender; see `HEADLESS.md` |
| `scripts/build_release.py` | Builds the release ZIP |
| `docs/` | Working notes, listed below |
| `extras/` | One-off experiments and the splat-to-mesh scripts; not part of the add-on |

Keep new math in modules that do not import `bpy`, so the command line can use it.

## Notes in `docs/`

- `TEST_RESULTS.md`: what was run on real splats, what came out, what is still unverified.
- `FEATURE_NOTES.md`: features that were thought through and not built.
- `LIGHTING_NOTES.md`: what Scene Lights does, the normals test, material and de-lighting
  research, splats in USD.
- `PACKAGING_NOTES.md`: ideas for reusing the technique outside Blender, and how the
  release ZIP is built.

Write findings there, with the date, what was run and what was not checked. Mark anything
taken from a search and not verified as such.

## Checking a change

There is no automated test suite. Check a change by running it.

- Compile: `python -m py_compile <file>.py`.
- In Blender, use a clean session so no other add-on interferes:
  `blender -b --factory-startup --python your_check.py`. Add the folder that contains this
  repository to `sys.path` and call `addon_utils.enable("splat_sam3_seg")`, or install a
  ZIP built with `python scripts/build_release.py --worktree`.
- Without Blender: `python -m splat_sam3_seg.cli --help`. `segment` needs ComfyUI with
  SAM3 running; `fill` does not.
- Rendering a splat needs Blender 5.3. Older versions draw splats as plain points.

Report what was run and what was not. Do not describe something as working if it was only
compiled.

## Releases

1. Set the version in `bl_info` and in the example file name in `INSTALL.md`.
2. Commit, tag `vX.Y.Z`, then run `python scripts/build_release.py`.
3. Attach `dist/splat_sam3_seg-X.Y.Z.zip` to the GitHub release.

The ZIP holds the top-level `.py` files plus `LICENSE`, `README.md`, `INSTALL.md` and
`HEADLESS.md`. `docs/`, `extras/`, `scripts/` and this file stay out.

## Rules

- One branch and one pull request per feature. Small documentation fixes may go straight
  to `main`.
- US English spelling in code, UI text, documentation and commit messages. Two data keys
  are British on purpose and must stay: `unlabelled` in `result.json`, and `centre` /
  `box_centre` from `fit_box`.
- No images or video in the repository. The README links to media hosted elsewhere.
- Point attributes the add-on writes start with `sam3_`. Anything a feature adds must be
  removed again when the feature is switched off or the result is cleared.
- Label a feature "(experimental)" in the UI and README until it has been tested on more
  than one scene, and describe it by what it does, not by what it resembles.
- The README is edited by hand by the owner. Make small, targeted edits to it.
- Optional outside tools are run as a command set in the preferences, never imported or
  bundled, so the add-on keeps no required dependencies beyond Blender and numpy.
