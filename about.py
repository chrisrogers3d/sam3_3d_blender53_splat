"""About popup: name, version, author, repo and when the code last changed (gathered at load)."""
import glob
import importlib
import os
import subprocess
import time

import bpy

AUTHOR = "Chris Rogers"
REPO = "https://github.com/chrisrogers3d/sam3_3d_blender53_splat"
INFO = {}


def _git(root, *args):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    r = subprocess.run(("git", "-C", root) + args, capture_output=True, text=True, timeout=5, creationflags=flags)
    return r.stdout.strip() if r.returncode == 0 else None


def gather():
    root = os.path.dirname(os.path.realpath(__file__))
    info = {"name": "SAM3 Splat Segmentation", "version": "", "commit": "", "dirty": False, "files": ""}
    try:
        bl = importlib.import_module(__package__).bl_info
        info["name"] = bl.get("name", info["name"])
        info["version"] = ".".join(str(v) for v in bl.get("version", ()))
    except (ImportError, AttributeError):
        pass
    mt = [os.path.getmtime(f) for f in glob.glob(os.path.join(root, "*.py"))]
    if mt:
        info["files"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(max(mt)))
    if os.path.exists(os.path.join(root, ".git")):          # a ZIP download has no git history
        try:
            log = _git(root, "log", "-1", "--format=%h|%ci")
            if log:
                h, d = log.split("|", 1)
                info["commit"] = f"{h} ({d[:16]})"
                info["dirty"] = bool(_git(root, "status", "--porcelain"))
        except (OSError, subprocess.SubprocessError):
            pass
    INFO.clear()
    INFO.update(info)


class SPLATSAM_OT_about(bpy.types.Operator):
    bl_idname = "splat_sam3.about"
    bl_label = "About SAM3 Splat"
    bl_description = "Version, author, source repository and when the code last changed"

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=300)

    def execute(self, context):
        return {"FINISHED"}

    def draw(self, context):
        lay = self.layout
        i = INFO
        lay.label(text=f"{i['name']}  v{i['version']}")
        lay.label(text=f"by {AUTHOR}")
        col = lay.column(align=True)
        if i["commit"]:
            col.label(text=f"Commit: {i['commit']}" + ("  + local edits" if i["dirty"] else ""))
        col.label(text=f"Files changed: {i['files']}")
        lay.operator("wm.url_open", text="GitHub", icon="URL").url = REPO


classes = (SPLATSAM_OT_about,)


def register():
    gather()
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
