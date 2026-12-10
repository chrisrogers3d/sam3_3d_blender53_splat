# Install guide for AI coding agents

This file is written for an AI agent (Claude Code or similar) asked to set up this addon
on someone's machine. People can follow it too; the shorter version is in
[README.md](README.md#quick-start).

Work through the steps in order. Each has a check; do not go on until it passes.

## Rules

- Ask the user before downloading the SAM3 checkpoint (1.75 GB) and before installing or
  updating ComfyUI. Do not install ComfyUI custom nodes: none are needed.
- Do not start, stop or restart the user's Blender or ComfyUI without asking.
- Do not change Blender preferences other than enabling this addon.
- The addon needs no Python packages. Do not `pip install` anything into Blender.

## What has to be true at the end

1. Blender 5.3 has the folder `splat_sam3_seg` in its user addons directory and the addon
   **SAM3 Splat Segmentation** is enabled.
2. ComfyUI is running, has the node `SAM3_Detect`, and lists the checkpoint
   `sam3.1_multiplex_fp16.safetensors`.
3. Blender can reach ComfyUI at the address under Settings > ComfyUI in the panel
   (default `http://127.0.0.1:8188`).

## 1. Put the addon in Blender's addons folder

| System | Addons folder |
|---|---|
| Windows | `%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons` |
| macOS | `~/Library/Application Support/Blender/5.3/scripts/addons` |
| Linux | `~/.config/blender/5.3/scripts/addons` |

Create the folder if it does not exist. Then use one of these.

**Release ZIP.** `splat_sam3_seg-<version>.zip` (for example `splat_sam3_seg-0.6.0.zip`)
is attached to the latest release at
https://github.com/chrisrogers3d/sam3_3d_blender53_splat/releases/latest

An agent can fetch it with:

```
gh release download --repo chrisrogers3d/sam3_3d_blender53_splat --pattern "splat_sam3_seg-*.zip"
```

The ZIP already contains a top-level `splat_sam3_seg` folder, so unpack it straight into
the addons folder. Or, in Blender, use Edit > Preferences > Add-ons > Install from Disk and
pick the ZIP; that also enables the addon, so step 2 can be skipped.

**Clone.**

```
git clone https://github.com/chrisrogers3d/sam3_3d_blender53_splat.git splat_sam3_seg
```

The folder must be named exactly `splat_sam3_seg`; a name with a dash (such as the `-main`
GitHub adds to its automatic "Source code" ZIP) cannot be imported. That ZIP needs its
folder renamed after unpacking. The release ZIP above does not.

**Check:** `splat_sam3_seg/__init__.py` exists inside the addons folder (or, after Install
from Disk, the addon is listed in Preferences > Add-ons).

## 2. Enable the addon

With Blender closed, from a shell (use the full path to the Blender 5.3 executable):

```
blender -b --python-expr "import bpy; bpy.ops.preferences.addon_enable(module='splat_sam3_seg'); bpy.ops.wm.save_userpref()"
```

If Blender is open, ask the user to enable it under Edit > Preferences > Add-ons, or run
the same two calls in Blender's Python console.

**Check:**

```
blender -b --python-expr "import bpy; print('ENABLED', 'splat_sam3_seg' in bpy.context.preferences.addons)"
```

prints `ENABLED True`.

## 3. Check ComfyUI

Ask the user for the ComfyUI address if it is not `http://127.0.0.1:8188`.

| Request | Expect |
|---|---|
| `GET /system_stats` | JSON. If it fails, ComfyUI is not running: ask the user to start it |
| `GET /object_info/SAM3_Detect` | JSON with a `SAM3_Detect` key. If empty, ComfyUI is too old: 0.37 or newer has the node |
| `GET /object_info/CheckpointLoaderSimple` | The `ckpt_name` list includes `sam3.1_multiplex_fp16.safetensors` |

## 4. Get the checkpoint (only if step 3 did not list it)

After the user agrees, download `sam3.1_multiplex_fp16.safetensors` from
[Comfy-Org/sam3.1](https://huggingface.co/Comfy-Org/sam3.1) into
`ComfyUI/models/checkpoints`. Find the file's exact path in the repository's file list
first, since it may sit in a subfolder. ComfyUI lists new checkpoints after a restart or a
refresh of its page.

**Check:** repeat the third request of step 3.

## 5. Check from inside Blender

In the 3D viewport sidebar (N), tab **SAM3 Splat**, open **Settings**. In the ComfyUI box,
press the button next to the server address. The Stats line reads `ComfyUI ready`, or names
what is missing.

From Python inside Blender, with the addon enabled:

```python
from splat_sam3_seg import comfy
c = comfy.Client("http://127.0.0.1:8188")
print(c.check())          # [] when the nodes are present
print("sam3.1_multiplex_fp16.safetensors" in c.checkpoints())
```

## 6. First run

The addon works on a Gaussian splat that is a point cloud object with `radiance:base` and
`scale` attributes. Select it, add a segment under **Segments**, choose **Text**, type a
prompt and press **Segment Splat**. A colored overlay on the splat means everything works.
The views and masks of the run are in the work folder (**Open Work Folder** under Stats).

## Export SOG (optional)

Only the **Export SOG** button needs this; everything else works without it. It runs
PlayCanvas's splat-transform through `npx`, so Node.js 22 or later has to be installed. Ask
the user before installing it. Check:

```
npx --version
```

It prints a version number. The first export downloads splat-transform. If the check
fails, the button reports it and the rest of the addon is not affected.

## If a step fails

| Symptom | Cause |
|---|---|
| Addon missing from the Add-ons list | Folder is in the wrong place or has the wrong name |
| `Missing: SAM3_Detect` | ComfyUI older than 0.37 |
| `Missing: checkpoint ...` | The file is not in `ComfyUI/models/checkpoints`, or ComfyUI has not been refreshed |
| Connection refused | ComfyUI not running, another port, or a firewall between the machines |
| Panel says "Select a splat (point cloud) object" | The active object is not a point cloud |

## Updating

`git pull` in the addon folder, then in Blender press the **i** in the panel's title bar
and **Reload Local Addon**, or restart Blender.
