"""About popup: name, version, author, repo and when the code last changed (gathered at load)."""
import glob
import importlib
import os
import subprocess
import time

import bpy

AUTHOR = "Chris Rogers and Claude"
REPO = "https://github.com/chrisrogers3d/sam3_3d_blender53_splat"
WEBSITE = "https://chrisrogers3d.graphics"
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


def short(url):
    """Display form of a URL: no scheme, no trailing slash."""
    for p in ("https://", "http://"):
        if url.startswith(p):
            url = url[len(p):]
    return url.rstrip("/")


def _reload():
    """Deferred (timer) so the addon is not unregistered from inside one of its own operators."""
    import sys
    import traceback
    pkg = __package__
    mod = sys.modules[pkg]
    ops = sys.modules[pkg + ".ops"]
    if ops.STATUS.get("running") or ops.STATUS.get("picking"):
        return None
    keep = {k: ops.STATUS.get(k) for k in ("last", "workdir")}
    try:
        mod.unregister()
        for nm in sorted(k for k in sys.modules if k.startswith(pkg + ".")):
            importlib.reload(sys.modules[nm])
        importlib.reload(mod)
        mod.register()
    except Exception:
        traceback.print_exc()
        try:
            sys.modules[pkg].register()
        except Exception:
            traceback.print_exc()
        return None
    ops = sys.modules[pkg + ".ops"]
    ops.STATUS.update(keep)
    if keep["last"]:
        ops.set_last(bpy.context, keep["last"])
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            a.tag_redraw()
    return None


class SPLATSAM_OT_reload(bpy.types.Operator):
    bl_idname = "splat_sam3.reload"
    bl_label = "Reload Local Addon"
    bl_description = ("Reload the addon's Python files from disk, to see local code changes without "
                      "restarting Blender. Not available while a run or point picking is active")

    @classmethod
    def poll(cls, context):
        from . import ops
        return not ops.STATUS.get("running") and not ops.STATUS.get("picking")

    def execute(self, context):
        bpy.app.timers.register(_reload, first_interval=0.1)
        self.report({"INFO"}, "Reloading SAM3 Splat from disk")
        return {"FINISHED"}


class SPLATSAM_OT_about(bpy.types.Operator):
    bl_idname = "splat_sam3.about"
    bl_label = "About SAM3 Splat"
    bl_description = "Version, author, source repository and when the code last changed"

    def invoke(self, context, event):
        return context.window_manager.invoke_popup(self, width=420)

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
        lay.operator("splat_sam3.reload", icon="FILE_REFRESH")
        lay.operator("wm.url_open", text="GitHub: " + short(REPO), icon="URL").url = REPO
        if WEBSITE:
            lay.operator("wm.url_open", text="Website: " + short(WEBSITE), icon="WORLD").url = WEBSITE


classes = (SPLATSAM_OT_reload, SPLATSAM_OT_about)


def register():
    gather()
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
