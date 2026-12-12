import json
import os
import threading
import time

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty
from mathutils import Vector

from bpy_extras.io_utils import ExportHelper

from . import cleanup, comfy, core, draw, export, groundfill, locators, splatio
from .props import PALETTE, LIGHTS_ATTR, LIGHTS_MAT, LIGHTS_NODE

STATUS = {"running": False, "picking": False, "focus": False, "msg": "", "frac": 0.0, "elapsed": 0.0, "last": ""}
FINISH_KEYS = "Right-click, Esc or Enter in the viewport"


def _wrap(text, n):
    out, cur = [], ""
    for w in text.split():
        if len(cur) + len(w) + 1 > n and cur:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


def stat_lines(text):
    """One entry per ';', each wrapped at 46 characters; continuation lines are indented by two spaces."""
    lines = []
    for entry in text.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        parts = _wrap(entry, 46) if len(entry) > 46 else [entry]
        lines.append(parts[0])
        lines.extend("  " + p for p in parts[1:])
    return lines


def set_last(context, text):
    """Set the stats text and refill the collection the stats panel lists (draw code cannot write it)."""
    STATUS["last"] = text
    coll = context.window_manager.splat_sam3_stats
    coll.clear()
    for line in stat_lines(text):
        coll.add().name = line


def fmt_elapsed(sec):
    m, s = divmod(int(sec), 60)
    return f"{m}:{s:02d}"


def _pc(context):
    o = context.active_object
    return o if o is not None and o.type == "POINTCLOUD" else None


def _redraw_all(context):
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type in ("VIEW_3D", "PROPERTIES"):
                a.tag_redraw()


class _PCOp:
    @classmethod
    def poll(cls, context):
        return _pc(context) is not None and not STATUS["running"]


class _NotPicking(_PCOp):
    """Grayed out while Click Points / Zoom to Click is active; the tooltip says how to finish."""
    @classmethod
    def poll(cls, context):
        if STATUS["picking"]:
            cls.poll_message_set(f"Finish clicking points first: press {FINISH_KEYS}")
            return False
        if STATUS["focus"]:
            cls.poll_message_set("Zoom to Click is waiting for a click: click a splat, or press Esc / Right-click")
            return False
        return super().poll(context)


def frame_distance(radius, lens, width, height, perspective):
    """view_distance that makes a sphere of the given world radius fill the smaller viewport side."""
    import math
    short = min(width, height) / max(width, height, 1)
    half = 18.0 / lens * short                    # tan(half fov) across the short side (36 mm sensor)
    return radius / math.sin(math.atan(half)) if perspective else 2.0 * radius / (36.0 / lens * short)


def camera_frame_target(mw, target, radius, frame, ortho=False, ortho_scale=1.0):
    """Where a camera must sit so that `target` is the center of its frame and a sphere of `radius` around
    it just fits. `mw` is the camera's world matrix, `frame` the four corners from Camera.view_frame(scene=...)
    (camera space; they carry the sensor fit, render aspect and lens shift). The rotation is kept.
    Returns (new world location, new ortho_scale or None). Perspective: the camera backs off along the ray
    through the frame center until the sphere touches the nearest frustum plane. Orthographic: the camera
    keeps its depth to the target and ortho_scale is set so the sphere fits the narrower side."""
    r = mw.to_3x3().normalized()                      # what the camera view uses: axes normalized, scale dropped
    if ortho:
        x0, x1 = min(c[0] for c in frame), max(c[0] for c in frame)
        y0, y1 = min(c[1] for c in frame), max(c[1] for c in frame)
        depth = -(r.inverted() @ (Vector(target) - mw.translation)).z
        k = radius / (min(x1 - x0, y1 - y0) * 0.5)
        return Vector(target) - r @ Vector(((x0 + x1) * 0.5 * k, (y0 + y1) * 0.5 * k, -depth)), ortho_scale * k
    x0, x1 = min(c[0] / -c[2] for c in frame), max(c[0] / -c[2] for c in frame)   # tangents at unit depth
    y0, y1 = min(c[1] / -c[2] for c in frame), max(c[1] / -c[2] for c in frame)
    u = Vector(((x0 + x1) * 0.5, (y0 + y1) * 0.5, -1.0))          # ray through the frame center
    near = min(n.dot(u) / n.length for n in (Vector((1, 0, x0)), Vector((-1, 0, -x1)),
                                             Vector((0, 1, y0)), Vector((0, -1, -y1))))
    return Vector(target) - r @ (u * (radius / near)), None


def pickable_points(obj, st):
    """Object-local positions of the splats worth clicking (opaque enough)."""
    pc = obj.data
    p = splatio.read_attr(pc, "position").astype(np.float32)
    base = splatio.read_attr(pc, "radiance:base")
    a = base[:, 3] if base is not None and base.ndim == 2 and base.shape[1] >= 4 else np.ones(len(p))
    return p[a > max(st.alpha_min, 0.1)]


def pick_screen_point(pos, mw, region, rv, mx, my):
    """Front-most splat (object-local position) under region pixel (mx, my), or None."""
    M = np.array(rv.perspective_matrix @ mw, np.float64)
    xyz = pos @ M[:3, :3].T + M[:3, 3]
    w = pos @ M[3, :3] + M[3, 3]
    ok = w > 1e-6
    nd = xyz / np.where(ok, w, 1)[:, None]
    sx = (nd[:, 0] + 1) * 0.5 * region.width
    sy = (nd[:, 1] + 1) * 0.5 * region.height
    d2 = (sx - mx) ** 2 + (sy - my) ** 2
    depth = w if rv.is_perspective else nd[:, 2]
    for rad in (4, 9, 18):
        c = np.nonzero(ok & (d2 < rad * rad) & (np.abs(nd[:, 2]) <= 1))[0]
        if len(c):
            front = c[depth[c] <= np.percentile(depth[c], 5)]
            return tuple(pos[front[np.argmin(d2[front])]])
    return None


# ------------------------------------------------------------------ segments

class SPLATSAM_OT_segment_add(_PCOp, bpy.types.Operator):
    bl_idname = "splat_sam3.segment_add"
    bl_label = "Add Segment"
    bl_description = "Add a segment prompt. Each prompt produces one segment: the splats it selects"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        d = _pc(context).splat_sam3
        s = d.segments.add()
        s.name = f"part{len(d.segments)}"
        s.color = PALETTE[(len(d.segments) - 1) % len(PALETTE)]
        d.index = len(d.segments) - 1
        draw.invalidate()
        return {"FINISHED"}


class SPLATSAM_OT_segment_remove(_PCOp, bpy.types.Operator):
    bl_idname = "splat_sam3.segment_remove"
    bl_label = "Remove Segment"
    bl_description = "Remove the active segment prompt and the segment it produces"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        d = _pc(context).splat_sam3
        if 0 <= d.index < len(d.segments):
            d.segments.remove(d.index)
            d.index = max(0, d.index - 1)
        draw.invalidate()
        return {"FINISHED"}


class SPLATSAM_OT_points_clear(_PCOp, bpy.types.Operator):
    bl_idname = "splat_sam3.points_clear"
    bl_label = "Clear Points"
    bl_description = "Remove all clicked points from the active segment prompt"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        d = _pc(context).splat_sam3
        if 0 <= d.index < len(d.segments):
            d.segments[d.index].points.clear()
        _redraw_all(context)
        return {"FINISHED"}


# ------------------------------------------------------------------ picking

class SPLATSAM_OT_pick(_NotPicking, bpy.types.Operator):
    """Click splat points for the active segment prompt. LMB positive, Ctrl+LMB negative,
    Backspace undo last, Right-click / Esc / Enter to finish. Navigation passes through"""
    bl_idname = "splat_sam3.pick"
    bl_label = "Click Points"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run from the 3D viewport")
            return {"CANCELLED"}
        obj = _pc(context)
        d = obj.splat_sam3
        if not len(d.segments):
            bpy.ops.splat_sam3.segment_add()
        st = context.scene.splat_sam3
        pc = obj.data
        self._pos = pickable_points(obj, st)
        self._obj = obj.name
        self._region = next(r for r in context.area.regions if r.type == "WINDOW")
        self._rv3d = context.space_data.region_3d
        context.window_manager.modal_handler_add(self)
        STATUS["picking"] = True
        self._header(context)
        _redraw_all(context)
        return {"RUNNING_MODAL"}

    def _header(self, context):
        s = self._seg(context)
        npos = sum(p.positive for p in s.points) if s else 0
        context.area.header_text_set(
            f"SAM3 '{s.name if s else ''}': +{npos} / -{len(s.points) - npos if s else 0}   "
            "LMB positive | Ctrl+LMB negative | Backspace undo | RMB/Esc/Enter done")

    def _seg(self, context):
        obj = bpy.data.objects.get(self._obj)
        if obj is None:
            return None
        d = obj.splat_sam3
        return d.segments[d.index] if 0 <= d.index < len(d.segments) else None

    def _finish(self, context):
        STATUS["picking"] = False
        context.area.header_text_set(None)
        _redraw_all(context)
        return {"FINISHED"}

    def modal(self, context, event):
        if event.type in {"RIGHTMOUSE", "ESC", "RET", "NUMPAD_ENTER"} and event.value == "PRESS":
            return self._finish(context)
        if event.type == "BACK_SPACE" and event.value == "PRESS":
            s = self._seg(context)
            if s and len(s.points):
                s.points.remove(len(s.points) - 1)
            self._header(context)
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and not event.alt:
            r = self._region
            mx, my = event.mouse_x - r.x, event.mouse_y - r.y
            if not (0 <= mx < r.width and 0 <= my < r.height):
                return {"PASS_THROUGH"}
            co = self._pick(mx, my)
            s = self._seg(context)
            if co is None:
                self.report({"INFO"}, "No splat point under the cursor")
            elif s is not None:
                pt = s.points.add()
                pt.co = co
                pt.positive = not event.ctrl
            self._header(context)
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}

    def _pick(self, mx, my):
        obj = bpy.data.objects.get(self._obj)
        return pick_screen_point(self._pos, obj.matrix_world, self._region, self._rv3d, mx, my)


class SPLATSAM_OT_focus_click(_NotPicking, bpy.types.Operator):
    """Zoom to Click: the next click on a splat frames the area around it (assign a hotkey in
    the add-on preferences). In camera view with Lock Camera to View on, the camera object moves.
    Esc / right-click cancels. Navigation passes through while waiting"""
    bl_idname = "splat_sam3.focus_click"
    bl_label = "Zoom to Click"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"WARNING"}, "Run from the 3D viewport")
            return {"CANCELLED"}
        rv = context.space_data.region_3d
        self._cam = None                                   # camera object name when moving the camera
        if rv.view_perspective == "CAMERA":
            sp = context.space_data
            cam = sp.camera or context.scene.camera
            if not sp.lock_camera:
                self.report({"WARNING"}, "In camera view, turn on View > Lock Camera to View (the camera will move), "
                                         "or leave camera view")
                return {"CANCELLED"}
            if cam is None or cam.type != "CAMERA":
                self.report({"WARNING"}, "No camera to move")
                return {"CANCELLED"}
            self._cam = cam.name
        obj = _pc(context)
        st = context.scene.splat_sam3
        self._pos = pickable_points(obj, st)
        if not len(self._pos):
            self.report({"WARNING"}, "No visible splats to click")
            return {"CANCELLED"}
        self._obj = obj.name
        self._region = next(r for r in context.area.regions if r.type == "WINDOW")
        self._rv3d = rv
        self._area = context.area
        self._anim = None
        # frame size: a fraction of the splat's extent, in world units
        sample = self._pos[:: max(1, len(self._pos) // 200_000)]
        ext = float((np.percentile(sample, 99, 0) - np.percentile(sample, 1, 0)).max())
        self._radius = max(ext * float(np.linalg.norm(np.array(obj.matrix_world)[:3, :3], axis=0).max())
                           * st.focus_size * 0.5, 1e-6)
        STATUS["focus"] = True
        self._notice(context, True)
        _redraw_all(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _notice(self, context, on):
        """Viewport notification: header text, status bar text and a crosshair cursor."""
        msg = "ZOOM TO CLICK: click a splat to frame it   |   Esc / Right-click to cancel"
        self._area.header_text_set(msg if on else None)
        if context.workspace:
            context.workspace.status_text_set(msg if on else None)
        if on:
            context.window.cursor_modal_set("CROSSHAIR")
        else:
            context.window.cursor_modal_restore()

    def _end(self, context, result):
        if self._anim is not None:
            context.window_manager.event_timer_remove(self._timer)
        STATUS["focus"] = False
        self._notice(context, False)
        _redraw_all(context)
        return result

    def modal(self, context, event):
        if self._anim is not None:                         # easing the view to its target
            if event.type != "TIMER":
                return {"RUNNING_MODAL"}
            t0, (loc0, d0), (loc1, d1) = self._anim
            t = min((time.time() - t0) / 0.25, 1.0)
            k = t * t * (3 - 2 * t)
            if self._cam is not None:                      # camera view: ease the camera object, d is ortho_scale
                cam = bpy.data.objects.get(self._cam)
                if cam is None:
                    return self._end(context, {"CANCELLED"})
                mw = cam.matrix_world.copy()
                mw.translation = loc0.lerp(loc1, k)
                cam.matrix_world = mw
                if d1 is not None:
                    cam.data.ortho_scale = d0 + (d1 - d0) * k
                self._area.tag_redraw()
                return self._end(context, {"FINISHED"}) if t >= 1.0 else {"RUNNING_MODAL"}
            self._rv3d.view_location = loc0.lerp(loc1, k)
            self._rv3d.view_distance = d0 + (d1 - d0) * k
            self._area.tag_redraw()
            return self._end(context, {"FINISHED"}) if t >= 1.0 else {"RUNNING_MODAL"}
        if event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            return self._end(context, {"CANCELLED"})
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and not event.alt:
            r = self._region
            mx, my = event.mouse_x - r.x, event.mouse_y - r.y
            if not (0 <= mx < r.width and 0 <= my < r.height):
                return {"PASS_THROUGH"}
            obj = bpy.data.objects.get(self._obj)
            co = None if obj is None else pick_screen_point(self._pos, obj.matrix_world, r, self._rv3d, mx, my)
            if obj is None:
                return self._end(context, {"CANCELLED"})
            if co is None:
                self.report({"INFO"}, "No splat point under the cursor")
                return {"RUNNING_MODAL"}
            rv = self._rv3d
            sp = context.space_data
            if self._cam is not None:
                cam = bpy.data.objects.get(self._cam)
                if cam is None:
                    return self._end(context, {"CANCELLED"})
                cd = cam.data
                loc1, scale1 = camera_frame_target(cam.matrix_world, obj.matrix_world @ Vector(co), self._radius,
                                                   cd.view_frame(scene=context.scene), cd.type == "ORTHO", cd.ortho_scale)
                self._anim = (time.time(), (cam.matrix_world.translation.copy(), cd.ortho_scale), (loc1, scale1))
                self._timer = context.window_manager.event_timer_add(0.01, window=context.window)
                self._area.header_text_set(None)
                return {"RUNNING_MODAL"}
            dist = frame_distance(self._radius, sp.lens, r.width, r.height, rv.is_perspective)
            self._anim = (time.time(), (rv.view_location.copy(), rv.view_distance),
                          (obj.matrix_world @ Vector(co), dist))
            self._timer = context.window_manager.event_timer_add(0.01, window=context.window)
            self._area.header_text_set(None)
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}


# ------------------------------------------------------------------ server

class SPLATSAM_OT_check_server(bpy.types.Operator):
    bl_idname = "splat_sam3.check_server"
    bl_label = "Check ComfyUI"
    bl_description = "Ping ComfyUI and check the SAM3 nodes are installed"

    def execute(self, context):
        st = context.scene.splat_sam3
        try:
            client = comfy.Client(st.server, backend=st.backend)
            missing = client.check()
            if not missing and st.backend == "NATIVE" and st.native_model not in client.checkpoints():
                missing = [f"checkpoint {st.native_model} (put it in ComfyUI/models/checkpoints)"]
        except comfy.ComfyError as e:
            set_last(context, str(e))
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        set_last(context, "ComfyUI ready" if not missing else "Missing: " + ", ".join(missing))
        self.report({"INFO"} if not missing else {"WARNING"}, STATUS["last"])
        return {"FINISHED"}


# ------------------------------------------------------------------ run

def _box_crop(box):
    inv = np.array(box.matrix_world.inverted())
    if box.type == "EMPTY":
        s = box.empty_display_size
        return inv, np.array([-s] * 3), np.array([s] * 3)
    bb = np.array([tuple(v) for v in box.bound_box])
    return inv, bb.min(0), bb.max(0)


def _view_azimuth(context):
    """World azimuth (deg) of the direction from the scene towards the viewport camera."""
    rv = getattr(context.space_data, "region_3d", None)
    if rv is None:
        return 0.0
    import math
    from mathutils import Vector
    to_cam = rv.view_rotation @ Vector((0.0, 0.0, 1.0))
    return math.degrees(math.atan2(to_cam.y, to_cam.x))


class SPLATSAM_OT_run(_NotPicking, bpy.types.Operator):
    """Render views of the splat, run SAM3 for every segment prompt and vote a label per point; each prompt gives one segment"""
    bl_idname = "splat_sam3.run"
    bl_label = "Segment Splat"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        obj = _pc(context)
        st = context.scene.splat_sam3
        segs = obj.splat_sam3.segments
        if not len(segs):
            self.report({"ERROR"}, "Add a segment first")
            return {"CANCELLED"}

        pos, col, alpha, scale = splatio.splat_arrays(obj)
        n = len(pos)
        box = keep = None
        if st.crop_mode == "BOX":
            if st.box_object is None:
                self.report({"ERROR"}, "Pick a box object for the crop")
                return {"CANCELLED"}
            box = _box_crop(st.box_object)
        elif st.crop_mode == "SELECTION":
            sel = splatio.read_attr(obj.data, ".selection")
            if sel is None or not sel.any():
                self.report({"ERROR"}, "No points selected")
                return {"CANCELLED"}
            keep = sel.astype(bool)
        m = core.crop_mask(pos, alpha, st.alpha_min, st.crop_percentile, box, keep)
        idx = np.nonzero(m)[0]
        if len(idx) < 100:
            self.report({"ERROR"}, f"Only {len(idx)} points inside the crop")
            return {"CANCELLED"}
        p, c, a = pos[idx], col[idx], alpha[idx]
        sc = scale[idx] if scale is not None else None
        size = float((p.max(0) - p.min(0)).max())

        mw = np.array(obj.matrix_world)
        segments, warn = [], []
        sync_lock(obj)
        self._slot = []                 # run label -> segment index (Keep Result segments are skipped)
        for si, s in enumerate(segs):
            if s.locked:
                continue
            d = {"name": s.name, "mode": s.mode, "pos_idx": [], "neg_idx": [],
                 "prompts": [t.strip() for t in s.text.split(",") if t.strip()],
                 "exclude": ([t.strip() for t in s.exclude.split(",") if t.strip()]
                             if s.mode == "TEXT" else [])}
            if True:
                for pt in s.points:
                    w = mw[:3, :3] @ np.array(pt.co) + mw[:3, 3]
                    dd = ((p - w) ** 2).sum(1)
                    k = int(np.argmin(dd))
                    if dd[k] > (0.03 * size) ** 2:
                        warn.append(s.name)
                        continue
                    (d["pos_idx"] if pt.positive else d["neg_idx"]).append(k)
                    if pt.positive:
                        d.setdefault("seed_co", []).append(list(pt.co))
                        d.setdefault("seed_w", []).append(w)
            if s.mode == "POINTS":
                if not d["pos_idx"]:
                    self.report({"ERROR"}, f"Segment '{s.name}' has no positive points inside the crop")
                    return {"CANCELLED"}
                if st.zoom:
                    d["zoom"] = core.click_box(d.pop("seed_w"), st.zoom_pad, 0.02 * size)
                d.pop("seed_w", None)
            else:
                d.pop("seed_w", None)
                d.pop("seed_co", None)
            if s.mode == "TEXT" and not d["prompts"]:
                self.report({"ERROR"}, f"Segment '{s.name}' has no text prompt")
                return {"CANCELLED"}
            segments.append(d)
            self._slot.append(si)
        if not segments:
            self.report({"ERROR"}, "Every segment is set to Keep Result: nothing to run")
            return {"CANCELLED"}
        if warn:
            self.report({"WARNING"}, f"Clicks outside the crop ignored in: {', '.join(sorted(set(warn)))}")

        run_id = time.strftime("%Y%m%d_%H%M%S")
        base = bpy.path.abspath(st.workdir) if st.workdir else os.path.join(bpy.app.tempdir, "splat_sam3")
        safe = "".join(ch if ch.isalnum() else "_" for ch in obj.name)
        cfg = {
            "views": core.make_views(st.n_azimuth, sorted({st.elev_low, st.elev_high}), st.top_view,
                                     st.arc, _view_azimuth(context)),
            "res": st.resolution, "depth_tol": st.depth_tol * size, "splat_px": st.splat_px,
            "render_alpha": st.render_alpha,
            "confidence": st.confidence, "min_frac": st.min_frac, "min_views": st.min_views,
            "propagate": st.propagate,
            "others_negative": st.others_negative, "model_path": st.native_model if st.backend == "NATIVE" else st.model_path, "run_id": run_id,
            "grow": st.grow_rounds, "grow_touch": st.grow_touch,
            "workdir": os.path.join(base, safe, run_id),
        }
        self._n, self._idx, self._obj = n, idx, obj.name
        self._names = [s.name for s in segs]
        seeds = [[] for _ in segs]
        for k, si in enumerate(self._slot):
            seeds[si] = segments[k].get("seed_co", [])
        self._run = {"names": self._names, "modes": [s.mode for s in segs], "seeds": seeds}
        self._cancel = False
        self._result = self._error = None
        self._t0 = time.time()
        client = comfy.Client(st.server, cancel=lambda: self._cancel, backend=st.backend,
                              refine=st.native_refine)

        def progress(msg, frac):
            STATUS["msg"] = msg
            if frac is not None:
                STATUS["frac"] = frac
                STATUS["elapsed"] = time.time() - self._t0

        def work():
            try:
                self._result = core.run_pipeline(p, c, segments, client, cfg, progress,
                                                 lambda: self._cancel, sc, a)
            except core.Cancelled:
                self._error = "cancelled"
            except Exception as e:  # noqa: BLE001 - surfaced to the user
                self._error = f"{type(e).__name__}: {e}"

        STATUS.update(running=True, msg=f"Starting ({len(idx):,} points, {len(cfg['views'])} views)",
                      frac=0.0, elapsed=0.0, workdir=cfg["workdir"])
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.25, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC" and event.value == "PRESS":
            self._cancel = True
            STATUS["msg"] = "Cancelling..."
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if context.workspace:
            context.workspace.status_text_set(
                f"SAM3 splat: {STATUS['msg']}  ({STATUS['frac'] * 100:.0f}%, "
                f"{fmt_elapsed(STATUS['elapsed'])})  Esc to cancel")
        _redraw_all(context)
        if self._thread.is_alive():
            return {"PASS_THROUGH"}
        return self._done(context)

    def _done(self, context):
        context.window_manager.event_timer_remove(self._timer)
        if context.workspace:
            context.workspace.status_text_set(None)
        STATUS["running"] = False
        dt = time.time() - self._t0
        obj = bpy.data.objects.get(self._obj)
        if self._error or obj is None:
            set_last(context, f"Failed: {self._error or 'object gone'}")
            self.report({"ERROR"} if self._error != "cancelled" else {"WARNING"}, STATUS["last"])
            _redraw_all(context)
            return {"CANCELLED"}
        res = self._result
        lab, conf, seen, need = res["lab"], res["conf"], res["seen"], res["need"]
        slot = np.array(self._slot, np.int32)           # run labels -> segment indices
        lab = np.where(lab >= 0, slot[np.maximum(lab, 0)], lab)
        alt = np.where(res["alt"] >= 0, slot[np.maximum(res["alt"], 0)], res["alt"])
        regions = [None] * len(self._names)
        for k, r in enumerate(res.get("regions") or []):
            regions[int(slot[k])] = r
        al = np.full(self._n, -1, np.int32)
        al[self._idx] = alt
        splatio.write_attr(obj.data, ".sam3_alt", "INT", al)
        raw = np.full(self._n, -2, np.int32)          # -2 = outside the crop
        raw[self._idx] = lab
        sn = np.zeros(self._n, np.int32)
        sn[self._idx] = seen
        cf = np.zeros(self._n, np.float32)
        cf[self._idx] = conf
        splatio.write_attr(obj.data, ".sam3_raw", "INT", raw)
        splatio.write_attr(obj.data, ".sam3_seen", "INT", sn)
        splatio.write_attr(obj.data, "sam3_conf", "FLOAT", cf)
        obj["sam3_segments"] = json.dumps(self._names)
        obj["sam3_run"] = json.dumps(dict(self._run, need=int(need), regions=regions))
        msg = apply_result(obj, context.scene.splat_sam3)
        text = f"Done in {dt:.0f}s: {msg}"
        ign = res.get("not_ignored")
        if ign:
            text += "; Not ignored where it covers the whole segment: " + ", ".join(
                f"'{pr}' ({k} views)" for _, pr, k in ign)
        set_last(context, text)
        self.report({"INFO"}, STATUS["last"])
        draw.invalidate()
        _redraw_all(context)
        return {"FINISHED"}


# ------------------------------------------------------------------ results

def _fmt_len(v):
    """World length in a readable unit."""
    return f"{v:.2f} m" if v >= 1 else f"{v * 100:.1f} cm" if v >= 0.01 else f"{v * 1000:.1f} mm"


def sync_lock(obj):
    """.sam3_lock holds, per splat, the segment index it is frozen in by Keep Result (-1 = not
    frozen). A segment is snapshotted from the current sam3_label the first time it is seen
    locked, and dropped from the attribute when it is unlocked. Returns the array or None."""
    pc = obj.data
    locked = [i for i, s in enumerate(obj.splat_sam3.segments) if s.locked]
    lock = splatio.read_attr(pc, ".sam3_lock")
    if lock is None and not locked:
        return None
    changed = lock is None
    if lock is None:
        lock = np.full(len(pc.points), -1, np.int32)
    stale = (lock >= 0) & ~np.isin(lock, locked)
    if stale.any():
        raw = splatio.read_attr(pc, ".sam3_raw")
        if raw is not None:             # unlocked: the kept splats go back in as an ordinary result
            raw[stale] = lock[stale]
            splatio.write_attr(pc, ".sam3_raw", "INT", raw)
        lock[stale] = -1
        changed = True
    lab = _labels(obj)
    for li in locked:
        if lab is not None and not (lock == li).any() and (lab == li).any():
            lock[lab == li] = li
            changed = True
    if changed:
        splatio.write_attr(pc, ".sam3_lock", "INT", lock)
    return lock


def apply_result(obj, st):
    """Raw vote (.sam3_raw / .sam3_seen) -> sam3_label (with cleanup) and sam3_instance."""
    pc = obj.data
    raw = splatio.read_attr(pc, ".sam3_raw")
    seen = splatio.read_attr(pc, ".sam3_seen")
    run = json.loads(obj.get("sam3_run", "") or "{}")
    if raw is None or seen is None or not run:
        raise RuntimeError("No raw result on this object; run Segment Splat first")
    n_lab = len(run["names"])
    lock = sync_lock(obj)
    raw = splatio.read_attr(pc, ".sam3_raw")            # sync_lock may have put unlocked splats back
    kept = [i for i, s in enumerate(obj.splat_sam3.segments) if i < n_lab and s.locked]
    idx = np.nonzero(raw != -2)[0]
    apos, _, alpha, _ = splatio.splat_arrays(obj)
    pos = apos[idx]
    lab = raw[idx].astype(np.int16)
    size = float((np.percentile(pos, 99, 0) - np.percentile(pos, 1, 0)).max()) if len(idx) else 1.0
    msg = []
    if st.cleanup and len(idx):
        cf = splatio.read_attr(pc, "sam3_conf")
        cf = cf[idx] if cf is not None else np.ones(len(idx), np.float32)
        mw = np.array(obj.matrix_world)
        segs = []
        regions = run.get("regions") or [None] * n_lab
        for name, mode, seeds, reg in zip(run["names"], run["modes"], run["seeds"], regions):
            pidx = []
            for co in seeds:
                w = mw[:3, :3] @ np.array(co) + mw[:3, 3]
                pidx.append(int(np.argmin(((pos - w) ** 2).sum(1))))
            box = None
            if st.click_bound and mode == "POINTS":
                # the zoom box the run ended with (grown if it was too tight), else a box from the clicks
                box = ((np.array(reg[0]), np.array(reg[1])) if reg else
                       core.click_box(pos[pidx], st.bound_pad, 0.02 * size) if pidx else None)
            segs.append({"name": name, "mode": mode, "pos_idx": pidx, "box": box})
        alt = splatio.read_attr(pc, ".sam3_alt")
        lab, _, stats = cleanup.cleanup(pos, lab, cf, seen[idx], run.get("need", 3), segs,
                                        st.voxel_frac * size, st.fill_iters, 0.5, st.smooth, st.min_island,
                                        alt=None if alt is None else alt[idx],
                                        seg_frac=st.seg_voxel if st.voxel_ref == "SEGMENT" else None)
        msg.append(f"cleanup +{stats['filled']:,} filled, {stats['flipped']:,} flipped, "
                   f"{stats['dropped']:,} islands dropped, {stats['bounded']:,} outside click box, "
                   f"{stats['moved']:,} contested moved, voxel "
                   + "/".join(_fmt_len(v) for v in dict.fromkeys(stats["voxel"]) if v > 0))
    full = np.full(len(raw), -1, np.int32)
    full[idx] = lab
    # optional: segments with Include Strays take faint and enclosed splats (adds only)
    want = [i for i, s in enumerate(obj.splat_sam3.segments) if i < n_lab and s.strays and i not in kept]
    kind = None
    if want and len(idx):
        vox = {}
        for li in want:
            v = stats["voxel"][li] if st.cleanup else 0.0
            m = full == li
            vox[li] = v if v > 0 else (cleanup.segment_voxel(apos[m], st.seg_voxel) if m.any() else 1.0)
        full, kind, sst = cleanup.strays(apos, full, (raw == -2) & (alpha <= st.alpha_min), want, vox,
                                         judged=(raw == -1) & (seen >= run.get("need", 3)),
                                         enclose=st.stray_enclose)
        msg.append("strays " + ", ".join(f"{run['names'][li]} +{a:,} faint +{b:,} enclosed"
                                         for li, (a, b) in sst.items()))
    if lock is not None and kept:                           # Keep Result: frozen segments come back as they were
        full[np.isin(full, kept)] = -1
        fz = np.isin(lock, kept)
        full[fz] = lock[fz]
        msg.append("kept " + ", ".join(run["names"][li] for li in kept))
    man = splatio.read_attr(pc, ".sam3_manual")
    if man is not None:                                     # hand edits win over everything
        add = (man >= 0) & (man < n_lab)
        full[add] = man[add]
        out = (man <= -2) & (full == -man - 2)
        full[out] = -1
        if add.any() or out.any():
            msg.append(f"by hand +{int(add.sum()):,} -{int(out.sum()):,}")
    if kind is not None:
        splatio.write_attr(pc, ".sam3_stray", "INT", kind)
    elif pc.attributes.get(".sam3_stray") is not None:
        pc.attributes.remove(pc.attributes[".sam3_stray"])
    splatio.write_attr(pc, "sam3_label", "INT", full)
    if st.instances and len(idx):
        idx = np.nonzero((raw != -2) | (full >= 0))[0]      # strays get an instance too
        pos, lab = apos[idx], full[idx]
        inst, pieces = cleanup.split_instances(
            pos, lab, n_lab, st.instance_voxel * size,
            density=st.inst_density if st.voxel_ref == "SEGMENT" else None)
        fi = np.full(len(raw), -1, np.int32)
        fi[idx] = inst
        splatio.write_attr(pc, "sam3_instance", "INT", fi)
        obj["sam3_pieces"] = json.dumps([int(p) for p in pieces])
        msg.append("instances " + ", ".join(f"{nm} {k}" for nm, k in zip(run["names"], pieces)))
    else:
        if pc.attributes.get("sam3_instance") is not None:
            pc.attributes.remove(pc.attributes["sam3_instance"])
        if "sam3_pieces" in obj:
            del obj["sam3_pieces"]
    pc.update_tag()
    draw.invalidate()
    counts = ", ".join(f"{nm} {int((full == i).sum()):,}" for i, nm in enumerate(run["names"]))
    return "; ".join([counts + f", none {int(((full < 0) & (raw != -2)).sum()):,}"] + msg)


class SPLATSAM_OT_cleanup(_PCOp, bpy.types.Operator):
    """Re-apply the spatial cleanup and instance split to the last run with the current
    settings (no SAM re-run)"""
    bl_idname = "splat_sam3.cleanup"
    bl_label = "Re-apply Cleanup"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = _pc(context)
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        t = time.time()
        try:
            msg = apply_result(obj, context.scene.splat_sam3)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        set_last(context, f"Cleanup {time.time() - t:.1f}s: {msg}")
        self.report({"INFO"}, STATUS["last"])
        _redraw_all(context)
        return {"FINISHED"}


def _labels(obj):
    return splatio.read_attr(obj.data, "sam3_label") if obj.data.attributes.get("sam3_label") else None


class SPLATSAM_OT_select(_PCOp, bpy.types.Operator):
    """Set the point selection to the active segment's points (use in Edit Mode)"""
    bl_idname = "splat_sam3.select"
    bl_label = "Select Segment"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = _pc(context)
        lab = _labels(obj)
        if lab is None:
            self.report({"ERROR"}, "Run segmentation first")
            return {"CANCELLED"}
        mode = obj.mode
        if mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
        sel = lab == obj.splat_sam3.index
        splatio.write_attr(obj.data, ".selection", "BOOLEAN", sel)
        obj.data.update_tag()
        if mode == "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        self.report({"INFO"}, f"Selected {int(sel.sum()):,} points")
        return {"FINISHED"}


class SPLATSAM_OT_select_hull(_PCOp, bpy.types.Operator):
    """Select every splat inside the convex hull of the active segment's positive clicks
    (needs 4 or more clicks). Check the selection in Edit Mode, then use Add Selection"""
    bl_idname = "splat_sam3.select_hull"
    bl_label = "Select Inside"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = _pc(context)
        d = obj.splat_sam3
        if not 0 <= d.index < len(d.segments):
            self.report({"ERROR"}, "Pick a segment in the list first")
            return {"CANCELLED"}
        pts = [tuple(p.co) for p in d.segments[d.index].points if p.positive]
        hull = draw.click_hull(pts)
        if hull is None:
            self.report({"ERROR"}, "Needs 4 or more positive clicks that are not all in one plane")
            return {"CANCELLED"}
        mode = obj.mode
        if mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
        pos = splatio.read_attr(obj.data, "position").astype(np.float64)
        sel = np.ones(len(pos), bool)
        for a, b, c, e in hull[1]:
            sel &= pos[:, 0] * a + pos[:, 1] * b + pos[:, 2] * c + e <= 1e-6
        splatio.write_attr(obj.data, ".selection", "BOOLEAN", sel)
        obj.data.update_tag()
        if mode == "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        self.report({"INFO"}, f"Selected {int(sel.sum()):,} splats inside the click hull")
        return {"FINISHED"}


class SPLATSAM_OT_assign(_PCOp, bpy.types.Operator):
    """Hand edit: put the selected splats into the active segment, or take them out of it.
    Select splats in Edit Mode first. The edit is kept when the cleanup is re-applied"""
    bl_idname = "splat_sam3.assign"
    bl_label = "Add Selection"
    bl_options = {"REGISTER", "UNDO"}

    remove: BoolProperty(name="Remove", default=False, options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, props):
        if props.remove:
            return "Take the selected splats out of the active segment (select them in Edit Mode first)"
        return "Put the selected splats into the active segment (select them in Edit Mode first)"

    def execute(self, context):
        obj = _pc(context)
        d = obj.splat_sam3
        if not 0 <= d.index < len(d.segments):
            self.report({"ERROR"}, "Pick a segment in the list first")
            return {"CANCELLED"}
        mode = obj.mode
        if mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")          # flushes the edit-mode selection
        pc = obj.data
        sel = splatio.read_attr(pc, ".selection")
        if sel is None or not sel.any():
            if mode == "EDIT":
                bpy.ops.object.mode_set(mode="EDIT")
            self.report({"ERROR"}, "No splats selected: select some in Edit Mode first")
            return {"CANCELLED"}
        sel = sel.astype(bool)
        n, li = len(sel), d.index
        lab = _labels(obj)
        lab = np.full(n, -1, np.int32) if lab is None else lab
        man = splatio.read_attr(pc, ".sam3_manual")
        man = np.full(n, -1, np.int32) if man is None else man
        if self.remove:
            sel &= lab == li
            man[sel] = -li - 2
            lab[sel] = -1
        else:
            sel &= lab != li
            man[sel] = li
            lab[sel] = li
        splatio.write_attr(pc, ".sam3_manual", "INT", man)
        splatio.write_attr(pc, "sam3_label", "INT", lab)
        inst = splatio.read_attr(pc, "sam3_instance")
        if inst is not None:
            inst[sel] = -1 if self.remove else 0
            splatio.write_attr(pc, "sam3_instance", "INT", inst)
        pc.update_tag()
        draw.invalidate()
        if mode == "EDIT":
            bpy.ops.object.mode_set(mode="EDIT")
        _redraw_all(context)
        k = int(sel.sum())
        self.report({"INFO"}, f"{k:,} splats {'taken out of' if self.remove else 'added to'} "
                              f"'{d.segments[li].name}' ({int((lab == li).sum()):,} now)")
        return {"FINISHED"}


class SPLATSAM_OT_extract(_PCOp, bpy.types.Operator):
    """Move or copy segment points into new point cloud objects"""
    bl_idname = "splat_sam3.extract"
    bl_label = "Extract"
    bl_options = {"REGISTER", "UNDO"}

    which: EnumProperty(items=[("ACTIVE", "Active", ""), ("ALL", "All", "")], default="ACTIVE")
    remove: BoolProperty(name="Remove from Original", default=False, options={"SKIP_SAVE"},
                         description="Separate: take the points out of the original object")

    @classmethod
    def description(cls, context, props):
        what = "the active segment" if props.which == "ACTIVE" else "every segment"
        pieces = ", one object per instance" if props.per_instance else ""
        if props.remove:
            return f"Move the splats of {what} into new point cloud objects{pieces}, taking them out of the original"
        return f"Copy the splats of {what} into new point cloud objects{pieces}, leaving the original untouched"
    locator: BoolProperty(name="Locator + Box", default=True,
                          description="Parent each new object to an Empty at its opacity-weighted center, "
                                      "with a bounding box Empty")
    per_instance: BoolProperty(name="Per Instance", default=False, options={"SKIP_SAVE"},
                               description="One object per sam3_instance piece (small leftovers go to _rest)")

    def execute(self, context):
        obj = _pc(context)
        lab = _labels(obj)
        if lab is None:
            self.report({"ERROR"}, "Run segmentation first")
            return {"CANCELLED"}
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        segs = obj.splat_sam3.segments
        ids = [obj.splat_sam3.index] if self.which == "ACTIVE" else range(len(segs))
        inst = splatio.read_attr(obj.data, "sam3_instance") if self.per_instance else None
        made, taken = [], np.zeros(len(lab), bool)
        wpos = walpha = None
        if self.locator:
            wpos, _, walpha, _ = splatio.splat_arrays(obj)

        def take(mask, name):
            ob = splatio.extract(obj, mask, name, context)
            if self.remove:
                ob["sam3_removed_from"] = obj.name      # Fill Ground finds what was taken out by this
            if self.locator:
                fit = locators.fit_box(wpos[mask], walpha[mask])
                loc, _ = locators.make_locator(context, ob.name, fit)
                locators.parent_keep_world(ob, loc.matrix_world.copy(), loc)
            made.append(ob.name)

        for i in ids:
            m = lab == i
            if not m.any() or i >= len(segs):
                continue
            base = f"{obj.name}_{segs[i].name}"
            if inst is None:
                take(m, base)
            else:
                for k in np.unique(inst[m]):
                    take(m & (inst == k), f"{base}_rest" if k < 0 else f"{base}_{k + 1:02d}")
            taken |= m
        if self.remove and taken.any():
            splatio.remove_points(obj, taken, context)
            # the extracted segments are gone: don't let Re-apply Cleanup revive their leftovers
            raw = splatio.read_attr(obj.data, ".sam3_raw")
            if raw is not None:
                raw[np.isin(raw, list(ids))] = -1
                splatio.write_attr(obj.data, ".sam3_raw", "INT", raw)
                lab2 = splatio.read_attr(obj.data, "sam3_label")
                lab2[np.isin(lab2, list(ids))] = -1
                splatio.write_attr(obj.data, "sam3_label", "INT", lab2)
            draw.invalidate()
        self.report({"INFO"}, f"Created {', '.join(made) or 'nothing'}")
        return {"FINISHED"}


def removed_objects(context, obj):
    """Point cloud objects that were extracted out of obj and whose ground is not filled yet.
    Selected point clouds (other than obj) win, so the user can choose."""
    sel = [o for o in context.selected_objects if o.type == "POINTCLOUD" and o is not obj]
    if sel:
        return sel
    out = []
    for o in bpy.data.objects:
        if o.type != "POINTCLOUD" or o is obj or o.name.endswith("_under") or o.get("sam3_ground_filled"):
            continue
        if o.get("sam3_removed_from") == obj.name or \
                (o.get("sam3_removed_from") is None and o.name.startswith(obj.name + "_")):
            out.append(o)
    return out


class SPLATSAM_OT_fill_ground(_NotPicking, bpy.types.Operator):
    """Repair the ground where an extracted object stood: remove the leftover splats above and
under it and cover the spot with ground splats copied from nearby. Works on the objects extracted
from this splat, or on the selected ones"""
    bl_idname = "splat_sam3.fill_ground"
    bl_label = "Fill Ground"
    bl_options = {"REGISTER", "UNDO"}

    margin: FloatProperty(name="Margin", default=0.25, min=0.0, soft_max=1.0, unit="LENGTH",
                          description="How far the repair reaches past the object's outline seen from above")
    shadow: BoolProperty(name="Replace Shadow", default=True,
                         description="Grow the repair over dark ground next to the object (its baked shadow)")
    shadow_level: FloatProperty(name="Shadow Level", default=0.7, min=0.3, max=0.95,
                                description="Ground darker than this share of the surrounding brightness "
                                            "counts as shadow. Higher replaces more")
    recolor: FloatProperty(name="Match Brightness", default=0.85, min=0.0, max=1.0, subtype="FACTOR",
                           description="How strongly each copied patch is brightened or darkened to "
                                       "match the ground expected at its new place")
    flatten: FloatProperty(name="Flatten", default=0.5, min=0.0, max=1.0, subtype="FACTOR",
                           description="How flat the repaired ground is. 0 follows the heights of the "
                                       "ground around the spot, 1 lays it on a flat plane through them")
    keep_junk: BoolProperty(name="Keep Leftovers", default=True,
                            description="Put the splats removed from above the ground into a hidden "
                                        "object named after the extracted one, ending in _under")
    seed: IntProperty(name="Seed", default=0, min=0, description="Change for a different choice of patches")

    def execute(self, context):
        obj = _pc(context)
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        rems = removed_objects(context, obj)
        if not rems:
            self.report({"ERROR"}, "Nothing to fill under: extract an object first (Keep in Original off), "
                                   "or select the extracted object together with this splat")
            return {"CANCELLED"}
        context.window.cursor_set("WAIT")
        mw = np.array(obj.matrix_world, dtype=np.float64)
        inv = np.linalg.inv(mw[:3, :3])
        done, copied, junked, failed = [], 0, 0, []
        try:
            for rem in rems:
                pos, col, alpha, _ = splatio.splat_arrays(obj)
                # the raw positions put the extracted object back where it was captured, even if
                # it has been moved since
                rp = np.asarray(splatio.read_attr(rem.data, "position"), np.float64) @ mw[:3, :3].T + mw[:3, 3]
                ra = splatio.splat_arrays(rem)[2]
                try:
                    r = groundfill.plan(pos, col.astype(np.float32) / 255.0, alpha, rp, ra, margin=self.margin,
                                        shadow=self.shadow_level if self.shadow else 0.0, recolor=self.recolor,
                                        flatten=self.flatten, seed=self.seed, log=lambda s: None)
                except (RuntimeError, ValueError, IndexError) as e:
                    failed.append(f"{rem.name}: {e}")
                    continue
                if self.keep_junk and r["junk"].any():
                    jo = splatio.extract(obj, r["junk"], f"{rem.name}_under", context)
                    jo.hide_set(True)
                src, gain = r["src"], r["gain"]
                k = len(src)
                idx = np.r_[np.where(~r["drop"])[0], src]
                local = ((r["new_pos"] - mw[:3, 3]) @ inv.T).astype(np.float32)

                def edit(name, v, k=k, local=local, gain=gain):
                    if k == 0:
                        return v
                    t = slice(len(v) - k, None)
                    if name == "position":
                        v[t] = local
                    elif name == "radiance:base" and v.ndim == 2 and v.shape[1] >= 3:
                        v[t, :3] = ((0.5 + core.SH_C0 * v[t, :3]) * gain - 0.5) / core.SH_C0
                    elif name.startswith("radiance:sh_") and v.ndim == 2 and v.shape[1] == 3:
                        v[t] = v[t] * gain
                    elif name in ("sam3_label", "sam3_instance", ".sam3_raw", ".sam3_alt"):
                        v[t] = -1                       # copies belong to no segment
                    elif name in (".sam3_manual", ".selection", ".sam3_seen"):
                        v[t] = 0
                    return v

                splatio.rebuild(obj, idx, context, edit)
                rem["sam3_ground_filled"] = obj.name
                done.append(rem.name)
                copied += k
                junked += int(r["junk"].sum())
        finally:
            context.window.cursor_set("DEFAULT")
        draw.invalidate()
        if not done:
            self.report({"ERROR"}, "Could not fill: " + "; ".join(failed))
            return {"CANCELLED"}
        msg = f"Filled under {', '.join(done)}: {copied:,} ground splats copied, {junked:,} leftovers removed"
        self.report({"WARNING"} if failed else {"INFO"}, msg + ("; failed: " + "; ".join(failed) if failed else ""))
        return {"FINISHED"}


def lights_targets(context):
    """Selected splats, or every splat in the scene when none is selected."""
    def is_splat(o):
        return o.type == "POINTCLOUD" and "radiance:base" in o.data.attributes
    sel = [o for o in context.selected_objects if is_splat(o)]
    return sel or [o for o in context.scene.objects if is_splat(o)]


def lights_on(obj):
    mat = bpy.data.materials.get(LIGHTS_MAT)
    return mat is not None and any(m == mat for m in obj.data.materials)


def _lights_material(amount):
    """Captured color as emission, mixed with the same color lit by the scene's lights."""
    mat = bpy.data.materials.get(LIGHTS_MAT)
    if mat is not None and mat.node_tree and mat.node_tree.nodes.get(LIGHTS_NODE):
        return mat
    if mat is None:
        mat = bpy.data.materials.new(LIGHTS_MAT)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = LIGHTS_ATTR
    attr.location = (-500, 0)
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.location = (-200, 120)
    lit = nt.nodes.new("ShaderNodeBsdfDiffuse")
    lit.location = (-200, -40)
    val = nt.nodes.new("ShaderNodeValue")
    val.name = val.label = LIGHTS_NODE
    val.location = (-200, 260)
    val.outputs[0].default_value = amount
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.location = (60, 80)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (280, 80)
    nt.links.new(attr.outputs["Color"], emit.inputs["Color"])
    nt.links.new(attr.outputs["Color"], lit.inputs["Color"])
    nt.links.new(val.outputs[0], mix.inputs[0])
    nt.links.new(emit.outputs[0], mix.inputs[1])
    nt.links.new(lit.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


class SPLATSAM_OT_scene_lights(bpy.types.Operator):
    bl_idname = "splat_sam3.scene_lights"
    bl_label = "Scene Lights (experimental)"
    bl_description = ("Light the splats with the lights in the scene, so they also take shadows. Shows in "
                      "Rendered view (EEVEE or Cycles). Acts on the selected splats, or on all of them when "
                      "none is selected. The capture's own light stays baked into the colors. "
                      "Press again to switch it off")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(lights_targets(context)) and not STATUS["running"]

    def execute(self, context):
        targets = lights_targets(context)
        turn_on = not all(lights_on(o) for o in targets)
        if turn_on:
            mat = _lights_material(context.scene.splat_sam3.lights_amount)
            n = 0
            for o in targets:
                base = splatio.read_attr(o.data, "radiance:base")
                if base is None:
                    continue
                col = np.ones((len(base), 4), np.float32)          # scene-linear, from the sRGB display color
                col[:, :3] = np.clip(0.5 + core.SH_C0 * base[:, :3], 0, 1) ** 2.2
                splatio.write_attr(o.data, LIGHTS_ATTR, "FLOAT_COLOR", col)
                if not lights_on(o):
                    o.data.materials.append(mat)
                o.data.update_tag()
                n += 1
            if not n:
                self.report({"WARNING"}, "No splat with a radiance:base attribute to light")
                return {"CANCELLED"}
            lights = any(o.type == "LIGHT" for o in context.scene.objects)
            self.report({"INFO"} if lights else {"WARNING"},
                        "Scene Lights on for %d object(s)%s" % (n, "" if lights else ". The scene has no lights: "
                                                           "add one, or the splats render black"))
        else:
            mat = bpy.data.materials.get(LIGHTS_MAT)
            for o in targets:
                mats = o.data.materials
                for i in reversed(range(len(mats))):
                    if mats[i] == mat:
                        mats.pop(index=i)
                a = o.data.attributes.get(LIGHTS_ATTR)
                if a is not None:
                    o.data.attributes.remove(a)
                o.data.update_tag()
            if mat is not None and mat.users == 0:
                bpy.data.materials.remove(mat)
            self.report({"INFO"}, "Scene Lights off for %d object(s)" % len(targets))
        _redraw_all(context)
        return {"FINISHED"}


def export_targets(context):
    """Selected splats, or the active one when none is selected."""
    def is_splat(o):
        a = o.data.attributes if o is not None and o.type == "POINTCLOUD" else None
        return a is not None and all(n in a for n in ("radiance:base", "scale", "rotation"))
    sel = [o for o in context.selected_objects if is_splat(o)]
    return sel or ([context.active_object] if is_splat(context.active_object) else [])


class SPLATSAM_OT_export_ply(bpy.types.Operator, ExportHelper):
    bl_idname = "splat_sam3.export_ply"
    bl_label = "Export Splat PLY"
    bl_description = ("Write the selected splats to one standard Gaussian splat PLY file, which other "
                      "splat tools can open. Blender's own PLY export writes no splat data")
    bl_options = {"REGISTER"}

    filename_ext = ".ply"
    filter_glob: bpy.props.StringProperty(default="*.ply", options={"HIDDEN"})
    up: EnumProperty(name="Up Axis", default="-Y", items=[
        ("-Y", "-Y (standard)", "Y points down, as in files from splat training tools. Most splat viewers expect this"),
        ("Z", "Z", "Z up, as in Blender"),
        ("Y", "Y", "Y up"),
    ], description="Which way is up in the file")
    apply_transform: BoolProperty(name="Apply Object Transforms", default=True,
                                  description="Write the splats where the objects stand in the scene. Off: write "
                                              "each object's own data unchanged and ignore Up Axis")
    sh: BoolProperty(name="View-Dependent Color", default=True,
                     description="Include the higher SH bands. Off gives a smaller file with flat color")

    @classmethod
    def poll(cls, context):
        return bool(export_targets(context)) and not STATUS["running"]

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = bpy.path.clean_name(export_targets(context)[0].name) + ".ply"
        return super().invoke(context, event)

    def execute(self, context):
        t0 = time.time()
        sets = []
        for o in export_targets(context):
            a = splatio.export_arrays(o)
            if self.apply_transform:
                T = np.eye(4)
                T[:3, :3] = export.UP[self.up]
                try:
                    a = export.transform(a, T @ np.array(o.matrix_world, np.float64))
                except ValueError as e:
                    self.report({"ERROR"}, "%s: %s. Apply or reset its scale, or switch off Apply Object "
                                           "Transforms" % (o.name, e))
                    return {"CANCELLED"}
            sets.append(a)
        try:
            n = export.write_ply(self.filepath, export.merge(sets), sh=self.sh)
        except OSError as e:
            self.report({"ERROR"}, "Could not write %s: %s" % (self.filepath, e))
            return {"CANCELLED"}
        self.report({"INFO"}, "Wrote %s splats from %d object(s) to %s (%.0f MB, %s)"
                    % (format(n, ","), len(sets), self.filepath, os.path.getsize(self.filepath) / 1e6,
                       fmt_elapsed(time.time() - t0)))
        return {"FINISHED"}


class SPLATSAM_OT_export_usd(bpy.types.Operator, ExportHelper):
    bl_idname = "splat_sam3.export_usd"
    bl_label = "Export Splat USD"
    bl_description = ("Write the selected splats to a USD file as Gaussian splat prims (OpenUSD "
                      "ParticleField3DGaussianSplat), one prim per object. Blender's own USD export "
                      "writes them as plain points")
    bl_options = {"REGISTER"}

    filename_ext = ".usdc"
    check_extension = None                      # .usd, .usdc and .usda are all fine
    filter_glob: bpy.props.StringProperty(default="*.usd;*.usdc;*.usda", options={"HIDDEN"})
    apply_transform: BoolProperty(name="Apply Object Transforms", default=True,
                                  description="Move the splat data to where the objects stand in the scene, "
                                              "so the prims need no transform. Off: write each object's own "
                                              "data and put its transform on the prim; the reading program "
                                              "then has to turn the view-dependent color with the object")
    sh: BoolProperty(name="View-Dependent Color", default=True,
                     description="Include the higher SH bands. Off gives a smaller file with flat color")

    @classmethod
    def poll(cls, context):
        return bool(export_targets(context)) and not STATUS["running"]

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = bpy.path.clean_name(export_targets(context)[0].name) + ".usdc"
        return super().invoke(context, event)

    def execute(self, context):
        t0 = time.time()
        path = self.filepath
        if os.path.splitext(path)[1].lower() not in (".usd", ".usdc", ".usda"):
            path += ".usdc"
        items = []
        for o in export_targets(context):
            a = splatio.export_arrays(o)
            M = np.array(o.matrix_world, np.float64)
            if self.apply_transform:
                try:
                    a = export.transform(a, M)
                except ValueError as e:
                    self.report({"ERROR"}, "%s: %s. Apply or reset its scale, or switch off Apply Object "
                                           "Transforms" % (o.name, e))
                    return {"CANCELLED"}
            items.append((o.name, a, None if self.apply_transform else M))
        try:
            if os.path.exists(path):
                os.remove(path)
            n = export.write_usd(path, items, sh=self.sh)
        except (OSError, RuntimeError, ImportError) as e:
            self.report({"ERROR"}, "Could not write %s: %s" % (path, e))
            return {"CANCELLED"}
        self.report({"INFO"}, "Wrote %s splats in %d prim(s) to %s (%.0f MB, %s)"
                    % (format(n, ","), len(items), path, os.path.getsize(path) / 1e6, fmt_elapsed(time.time() - t0)))
        return {"FINISHED"}


class SPLATSAM_OT_clear_result(_PCOp, bpy.types.Operator):
    bl_idname = "splat_sam3.clear_result"
    bl_label = "Clear Result"
    bl_description = "Remove the sam3_* result attributes"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = _pc(context)
        pc = obj.data
        if "sam3_pieces" in obj:
            del obj["sam3_pieces"]
        for n in ("sam3_label", "sam3_conf", "sam3_instance", ".sam3_raw", ".sam3_seen", ".sam3_alt",
                  ".sam3_stray", ".sam3_manual", ".sam3_lock"):
            a = pc.attributes.get(n)
            if a is not None:
                pc.attributes.remove(a)
        draw.invalidate()
        _redraw_all(context)
        return {"FINISHED"}


class SPLATSAM_OT_open_workdir(bpy.types.Operator):
    bl_idname = "splat_sam3.open_workdir"
    bl_label = "Open Work Folder"
    bl_description = "Open the last run's renders and masks"

    @classmethod
    def poll(cls, context):
        return bool(STATUS.get("workdir")) and os.path.isdir(STATUS["workdir"])

    def execute(self, context):
        bpy.ops.wm.path_open(filepath=STATUS["workdir"])
        return {"FINISHED"}


classes = (SPLATSAM_OT_segment_add, SPLATSAM_OT_segment_remove, SPLATSAM_OT_points_clear,
           SPLATSAM_OT_pick, SPLATSAM_OT_focus_click, SPLATSAM_OT_check_server, SPLATSAM_OT_run, SPLATSAM_OT_select,
           SPLATSAM_OT_select_hull, SPLATSAM_OT_assign, SPLATSAM_OT_extract, SPLATSAM_OT_fill_ground, SPLATSAM_OT_scene_lights, SPLATSAM_OT_export_ply, SPLATSAM_OT_export_usd,
           SPLATSAM_OT_clear_result, SPLATSAM_OT_open_workdir, SPLATSAM_OT_cleanup)


@bpy.app.handlers.persistent
def _reset_picking(*_):
    # loading a file drops modal handlers without calling _finish
    STATUS["picking"] = STATUS["focus"] = False


def _export_menu(self, context):
    self.layout.operator(SPLATSAM_OT_export_ply.bl_idname, text="Gaussian Splat (.ply)")
    self.layout.operator(SPLATSAM_OT_export_usd.bl_idname, text="Gaussian Splat (.usd)")


def register():
    STATUS["picking"] = STATUS["focus"] = False
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_export.append(_export_menu)
    bpy.app.handlers.load_pre.append(_reset_picking)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(_export_menu)
    if _reset_picking in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_reset_picking)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
