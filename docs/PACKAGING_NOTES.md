# Packaging notes: reusing the technique outside Blender

Written 2026-12-03. Status: idea only, nothing built. Blender UX work comes first.

Goal: share the splat segmentation technique widely. Targets, in order of interest: web
(SuperSplat editor, Hugging Face Space), then Omniverse Kit / Isaac, then Unreal 5.9.

## Plan

Split into a host-free core plus a small server; every app is a thin client.

| Piece | What it is | Why |
|---|---|---|
| Core library | `core.py`, `cleanup.py`, the box fit from `locators.py`, `pngio.py` as a pip package | Already numpy-only, no bpy |
| SAM backends | Pluggable: ComfyUI (today), SAM3 through Python Transformers (`Sam3Model`), remote server | Dropping the ComfyUI requirement is the biggest barrier to sharing |
| Server / HF Space | Upload splat + prompts, get labels, boxes, split files | Users need no GPU or checkpoint; other apps can call it |
| SuperSplat | Script against the `window.editor` API (added in editor 3.7): send clicks, apply result as a selection | No fork to maintain; editor is MIT if a fork is needed |
| Omniverse Kit / Isaac | Python extension importing the core directly | Kit runs Python |
| Unreal 5.9 | Call the server, import split PLYs as separate splat components | Fits the per-component GaussianSplat plugin |

Suggested first step: core package + direct SAM3 backend, so the Blender addon no longer needs ComfyUI.

## SAM3 in the browser (WebGPU)

Not tested; from a web search on 2026-12-03.

- Splat size does not affect SAM: it only sees rendered views at a fixed resolution. Splat size
  affects view rendering and the vote arrays. In a browser the viewer and SAM share one GPU.
- Point prompts: transformers.js has `Sam3TrackerModel` (e.g. `onnx-community/sam3-tracker-ONNX`).
- Text prompts: no official transformers.js class. Community ONNX exports run on onnxruntime-web
  with WebGPU (`danilobukvic/sam3-text-onnx`: vision encoder, text encoder, decoder).
- Model is about 0.9B parameters; one export lists the vision encoder alone at about 1.7 GB.
- A run encodes 10 to 30+ views. No timing or VRAM numbers yet, for WebGPU or ComfyUI.
- Judgment: fine as an optional "run locally" mode on desktop GPUs, not as the default.

## To check before building

- Does `window.editor` in SuperSplat expose picked positions and selection by splat index?
- SAM3 checkpoint is gated on Hugging Face under Meta's SAM License, and access requests are
  reported as often rejected. Don't bundle weights; a Space avoids the problem for users.
- The portable renderer is the CPU one (about 4 s per 1k view per million splats). Fine for a
  first server; a GPU render per host is the later speed-up.
- PlayCanvas splat-transform (voxel octree, `.collision.glb`) is useful after extraction for
  colliders, and its `--filter-cluster` for floater removal. It does not help the masks.

## Links

- https://huggingface.co/danilobukvic/sam3-text-onnx
- https://huggingface.co/docs/transformers/main/model_doc/sam3
- https://huggingface.co/facebook/sam3/blob/main/LICENSE
- https://radiancefields.com/supersplat-editor-3-7-lets-ai-agents-edit-splats
- https://github.com/playcanvas/supersplat
- https://developer.playcanvas.com/user-manual/splat-transform/collision/

## Building the release ZIP

```
python scripts/build_release.py            # from the last commit
python scripts/build_release.py v0.5.0     # from a tag
python scripts/build_release.py --worktree # from the files on disk, for testing
```

It writes `dist/splat_sam3_seg-<version>.zip`, with the version taken from `bl_info`. The
ZIP holds the top-level `.py` files plus `LICENSE`, `README.md`, `INSTALL.md` and
`HEADLESS.md`, inside one `splat_sam3_seg` folder. `docs/`, `extras/` and `scripts/` are
left out. Building twice from the same commit gives the same bytes.

Checked on 2026-12-09: a build from the `v0.5.0` tag matches the published 0.5.0 ZIP file
for file, except that the published one also contains `LIGHTING_NOTES.md`; a build from
the working files installs and enables in a clean Blender 5.3.

`.gitattributes` marks `docs/` as `export-ignore`, so GitHub's automatic "Source code"
archives leave the notes out too.
