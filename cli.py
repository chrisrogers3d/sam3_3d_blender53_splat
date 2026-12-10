"""Headless command line: Gaussian splat PLY in, PLY files out, no Blender.

    python -m splat_sam3_seg.cli segment scene.ply --text excavator --fill
    python path/to/cli.py fill scene_rest.ply scene_excavator.ply --out scene_filled.ply
    python -m splat_sam3_seg.cli segment scene.ply --text excavator --sog

`segment` renders views, asks SAM3 through ComfyUI, votes and cleans up like the addon's
Segment Splat, then writes the segment (or one file per instance), the rest of the scene and,
with --fill, the rest with the ground repaired. `fill` is the ground repair alone (numpy only).
With --sog every PLY also gets a .sog next to it, made by an outside converter (Node.js, see
--convert-command). Settings that are not exposed take the addon's defaults (props.py). See HEADLESS.md.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

if __package__:
    from . import cleanup, comfy, core, export, groundfill, locators, plyio
else:       # run as a file: register this folder as a package, whatever the folder is called
    import importlib
    import types
    _pkg = types.ModuleType("splat_sam3_headless")
    _pkg.__path__ = [os.path.dirname(os.path.abspath(__file__))]
    sys.modules[_pkg.__name__] = _pkg
    cleanup, comfy, core, export, groundfill, locators, plyio = (
        importlib.import_module(f"{_pkg.__name__}.{m}")
        for m in ("cleanup", "comfy", "core", "export", "groundfill", "locators", "plyio"))

# file frame -> working frame (Z up), rows: working = R @ file. -y is the frame the SuperSplat
# Blender importer gives a 3DGS file (its matrix_world), so results match the addon's.
UP = {
    "+z": np.eye(3),
    "-z": np.diag([1.0, -1.0, -1.0]),
    "-y": np.array([[-1.0, 0, 0], [0, 0, -1], [0, -1, 0]]),
    "+y": np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]),
    "+x": np.array([[0, 1.0, 0], [0, 0, 1], [1, 0, 0]]),
    "-x": np.array([[0, -1.0, 0], [0, 0, 1], [-1, 0, 0]]),
}

# addon defaults (props.py) for the settings the command line does not expose
CROP_PERCENTILE = 1.0
ELEVATIONS = (10.0, 40.0)
DEFAULTS = {"splat_px": 1, "render_alpha": 0.02, "depth_tol": 0.01, "min_frac": 0.2, "min_views": 3,
            "propagate": True, "others_negative": True, "grow": 3, "grow_touch": 0.02,
            "voxel_frac": 0.01, "fill_iters": 2, "smooth": 0.7, "min_island": 0.05, "seg_voxel": 0.025,
            "instance_voxel": 0.005, "inst_density": 4.0, "refine": 2}


class Failed(Exception):
    pass


class Log:
    """Progress lines on stderr and wall time per stage."""

    def __init__(self):
        self.t0 = time.time()
        self.times = {}
        self._stage, self._ts = None, None

    def __call__(self, msg):
        print(f"[{time.time() - self.t0:7.1f}s] {msg}", file=sys.stderr, flush=True)

    def stage(self, name):
        now = time.time()
        if self._stage is not None:
            self.times[self._stage] = round(self.times.get(self._stage, 0.0) + now - self._ts, 2)
        self._stage, self._ts = name, now

    def done(self):
        self.stage(None)
        self.times["total"] = round(time.time() - self.t0, 2)
        return self.times


def _safe(name):
    return "".join(c if c.isalnum() else "_" for c in name)


def _r(v):
    return [round(float(x), 5) for x in v]


def _words(text):
    return [t.strip() for t in (text or "").split(",") if t.strip()]


def _read(path, log):
    if not os.path.isfile(path):
        raise Failed(f"no such file: {path}")
    try:
        s = plyio.read(path)
    except ValueError as e:
        raise Failed(str(e)) from e
    log(f"read {path}: {len(s):,} splats, SH band {s.sh_bands()}")
    return s


def _write(path, s, log):
    tmp = path + ".part"            # a crashed job never leaves a file that looks complete
    plyio.write(tmp, s)
    os.replace(tmp, path)
    log(f"wrote {path}: {len(s):,} splats")


def _convert(paths, args, log):
    """Write a .sog next to each PLY with the outside converter (export.convert). Returns
    ({ply: sog}, None), or what was converted so far and the reason it stopped. The PLYs stay."""
    done = {}
    for path in paths:
        dst = os.path.splitext(path)[0] + ".sog"
        log(f"converting {path} to SOG")
        try:
            export.convert(args.convert_command, path, dst)
        except (FileNotFoundError, RuntimeError) as e:
            return done, f"SOG export failed for {path}: {e} (the PLY files were written)"
        done[path] = dst
        log(f"wrote {dst}: {os.path.getsize(dst) / 1e6:.1f} MB")
    return done, None


def _fill_one(scene, obj, R, args, log):
    """groundfill.plan() on one removed object, applied like the addon's Fill Ground:
    dropped rows go, copied rows are appended with new positions and a brightness gain.
    Returns (filled Splats, leftover Splats, stats)."""
    pos = scene.positions() @ R.T
    try:
        r = groundfill.plan(pos, scene.colors().astype(np.float32) / 255.0, scene.alpha(),
                            obj.positions() @ R.T, obj.alpha(), margin=args.margin,
                            shadow=0.0 if args.no_shadow else args.shadow_level, recolor=args.recolor,
                            seed=args.seed, log=log)
    except (RuntimeError, ValueError, IndexError) as e:
        raise Failed(f"ground fill failed: {e}") from e
    k = len(r["src"])
    out = scene.take(np.r_[np.where(~r["drop"])[0], r["src"]])
    if k:
        rows = np.arange(len(out) - k, len(out))
        out.set_positions(rows, r["new_pos"] @ R)          # back to the file frame
        out.scale_color(rows, r["gain"])
    stats = {"dropped": int(r["drop"].sum()), "leftovers": int(r["junk"].sum()), "copied": k}
    return out, scene.take(r["junk"]), stats


def _fill_all(scene, objs, R, args, log, base_out):
    stats = []
    for name, obj in objs:
        log(f"ground fill under {name} ({len(obj):,} splats)")
        scene, junk, st = _fill_one(scene, obj, R, args, log)
        st["object"] = name
        if args.leftovers and len(junk):
            _write(f"{base_out}_{_safe(name)}_under.ply", junk, log)
        stats.append(st)
    return scene, stats


def cmd_segment(args, log):
    R = UP[args.up]
    stem = os.path.splitext(os.path.basename(args.scene))[0]
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.scene))
    os.makedirs(out_dir, exist_ok=True)
    prompts = _words(args.text)
    if not prompts:
        raise Failed("--text is empty")
    name = _safe(args.name or prompts[0])

    log.stage("read")
    s = _read(args.scene, log)
    pos = s.positions() @ R.T
    col, alpha, sig = s.colors(), s.alpha(), s.footprint()
    idx = np.nonzero(core.crop_mask(pos, alpha, args.min_opacity, CROP_PERCENTILE))[0]
    if len(idx) < 100:
        raise Failed(f"only {len(idx)} splats above --min-opacity inside the crop")
    p = pos[idx]
    size = float((p.max(0) - p.min(0)).max())
    log(f"up axis {args.up}; {len(idx):,} splats inside the crop, size {size:.2f}")

    log.stage("connect")
    client = comfy.Client(args.comfy, timeout=args.timeout, backend="NATIVE", refine=DEFAULTS["refine"])
    try:
        missing = client.check()
        ckpts = client.checkpoints()
    except comfy.ComfyError as e:
        raise Failed(str(e)) from e
    if missing:
        raise Failed(f"ComfyUI at {args.comfy} lacks nodes: {', '.join(missing)} (update ComfyUI)")
    if ckpts and args.model not in ckpts:
        raise Failed(f"checkpoint {args.model} not found in ComfyUI/models/checkpoints")

    run_id = time.strftime("%Y%m%d_%H%M%S")
    seg = {"name": name, "mode": "TEXT", "prompts": prompts, "pos_idx": [], "neg_idx": [],
           "exclude": _words(args.negative)}
    cfg = {"views": core.make_views(args.azimuths, ELEVATIONS, True, 360.0, 0.0),
           "res": args.resolution, "depth_tol": DEFAULTS["depth_tol"] * size,
           "confidence": args.confidence, "model_path": args.model, "run_id": run_id,
           "workdir": args.workdir or os.path.join(out_dir, f"{stem}_sam3", run_id)}
    cfg.update({k: DEFAULTS[k] for k in ("splat_px", "render_alpha", "min_frac", "min_views", "propagate",
                                         "others_negative", "grow", "grow_touch")})

    def progress(msg, frac):
        if msg.startswith("SAM3"):
            log.stage("sam3")
        log(msg)

    log.stage("render_views")
    try:
        res = core.run_pipeline(p, col[idx], [seg], client, cfg, progress, None,
                                None if sig is None else sig[idx], alpha[idx])
    except comfy.ComfyError as e:
        raise Failed(f"SAM3 failed: {e}") from e
    voted = int((res["lab"] == 0).sum())
    log(f"vote: {voted:,} splats")

    # cleanup as apply_result() does with the default settings (one text segment)
    log.stage("cleanup")
    size2 = float((np.percentile(p, 99, 0) - np.percentile(p, 1, 0)).max())
    lab, _, cst = cleanup.cleanup(p, res["lab"].astype(np.int16), res["conf"], res["seen"], res["need"],
                                  [{"name": name, "mode": "TEXT", "pos_idx": [], "box": None}],
                                  DEFAULTS["voxel_frac"] * size2, DEFAULTS["fill_iters"], 0.5,
                                  DEFAULTS["smooth"], DEFAULTS["min_island"], alt=res["alt"],
                                  seg_frac=DEFAULTS["seg_voxel"])
    full = np.full(len(s), -1, np.int32)
    full[idx] = lab
    mine = full == 0
    log(f"cleanup: {int(mine.sum()):,} splats (+{cst['filled']:,} filled, {cst['flipped']:,} flipped, "
        f"{cst['dropped']:,} islands dropped)")
    if not mine.any():
        raise Failed(f"SAM3 found no '{args.text}' in the scene (try a lower --confidence)")

    objs = [(f"{name}", mine)]
    if args.per_instance:
        log.stage("instances")
        inst, pieces = cleanup.split_instances(p, lab, 1, DEFAULTS["instance_voxel"] * size2,
                                               density=DEFAULTS["inst_density"])
        fi = np.full(len(s), -1, np.int32)
        fi[idx] = inst
        objs = [(f"{name}_rest" if k < 0 else f"{name}_{k + 1:02d}", mine & (fi == k))
                for k in np.unique(fi[mine])]
        log(f"instances: {pieces[0]}")

    log.stage("write")
    base_out = os.path.join(out_dir, stem)
    report = []
    pieces = []
    plys = []
    for oname, m in objs:
        path = f"{base_out}_{oname}.ply"
        piece = s.take(m)
        _write(path, piece, log)
        plys.append(path)
        pieces.append((oname, piece))
        fit = locators.fit_box(pos[m], alpha[m])
        yaw = fit["yaw"]
        axes = np.array([[np.cos(yaw), np.sin(yaw), 0.0], [-np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        report.append({"name": oname, "file": os.path.basename(path), "splats": int(m.sum()),
                       "center": _r(R.T @ fit["centre"]), "box_center": _r(R.T @ fit["box_centre"]),
                       "half_extents": _r(fit["half"]), "yaw_deg": round(float(np.degrees(yaw)), 3),
                       "box_axes": [_r(a) for a in axes @ R]})
    rest = s.take(~mine)
    _write(f"{base_out}_rest.ply", rest, log)
    plys.append(f"{base_out}_rest.ply")

    fill_stats = None
    if args.fill:
        log.stage("fill")
        filled, fill_stats = _fill_all(rest, pieces, R, args, log, base_out)
        log.stage("write")
        _write(f"{base_out}_filled.ply", filled, log)
        plys.append(f"{base_out}_filled.ply")

    sogs, sog_error = {}, None
    if args.sog:
        log.stage("sog")
        sogs, sog_error = _convert(plys, args, log)
        for entry in report:
            sog = sogs.get(os.path.join(out_dir, entry["file"]))
            if sog:
                entry["sog"] = os.path.basename(sog)

    times = log.done()
    result = {
        "scene": os.path.abspath(args.scene), "up": args.up, "file_to_working": [_r(row) for row in R],
        "prompt": {"text": prompts, "negative": seg["exclude"], "confidence": args.confidence},
        "counts": {"input": len(s), "cropped": int(len(idx)), "voted": voted, "after_cleanup": int(mine.sum()),
                   "rest": len(rest), "cleanup": {k: cst[k] for k in ("filled", "flipped", "dropped")}},
        "objects": report, "fill": fill_stats,
        "settings": {"views": len(cfg["views"]), "resolution": args.resolution, "min_opacity": args.min_opacity,
                     "model": args.model, "seed": args.seed, "margin": args.margin,
                     "shadow": 0.0 if args.no_shadow else args.shadow_level, "recolor": args.recolor},
        "workdir": os.path.abspath(cfg["workdir"]), "timings_s": times,
    }
    with open(os.path.join(out_dir, "result.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    if sog_error:
        raise Failed(sog_error)
    log(f"done in {times['total']:.1f}s; result.json in {out_dir}")


def cmd_fill(args, log):
    R = UP[args.up]
    log.stage("read")
    scene = _read(args.scene, log)
    objs = [(os.path.splitext(os.path.basename(p))[0], _read(p, log)) for p in args.objects]
    log.stage("fill")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    base = os.path.splitext(args.out)[0]
    filled, stats = _fill_all(scene, objs, R, args, log, base)
    log.stage("write")
    _write(args.out, filled, log)
    sog_error = None
    if args.sog:
        log.stage("sog")
        _, sog_error = _convert([args.out], args, log)
    times = log.done()
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"scene": os.path.abspath(args.scene), "up": args.up, "input": len(scene),
                       "output": len(filled), "fill": stats, "seed": args.seed, "timings_s": times}, fh, indent=1)
    if sog_error:
        raise Failed(sog_error)
    log(f"done in {times['total']:.1f}s")


def _fill_options(p):
    g = p.add_argument_group("ground fill (addon defaults)")
    g.add_argument("--margin", type=float, default=0.25, metavar="M",
                   help="how far the repair reaches past the object's outline seen from above, in scene "
                        "units (default %(default)s)")
    g.add_argument("--no-shadow", action="store_true", help="do not grow the repair over the baked shadow")
    g.add_argument("--shadow-level", type=float, default=0.7, metavar="F",
                   help="ground darker than this share of the surroundings counts as shadow (default %(default)s)")
    g.add_argument("--recolor", type=float, default=0.85, metavar="F",
                   help="0..1, how strongly copied patches are brightened to match (default %(default)s)")
    g.add_argument("--seed", type=int, default=0, help="choice of patches; same seed, same output (default 0)")
    g.add_argument("--leftovers", action="store_true",
                   help="also write the splats removed from above the ground, as <name>_under.ply")


def _sog_options(p):
    g = p.add_argument_group("SOG export (optional, needs Node.js 22 or later)")
    g.add_argument("--sog", action="store_true",
                   help="also write a .sog with the same name next to each output PLY, with an outside "
                        "converter (the first run downloads it); the PLYs are kept if that fails")
    g.add_argument("--convert-command", default=export.CONVERT_COMMAND, metavar="CMD",
                   help="the converter: {input} is replaced by the PLY and {output} by the .sog "
                        "(default: %(default)s)")


def build_parser():
    up = ("up axis of the files: one of " + ", ".join(UP) + " (default -y: the Y-down frame of 3DGS "
          "training output, as the SuperSplat Blender importer reads it)")
    ap = argparse.ArgumentParser(
        prog="splat_sam3_seg.cli",
        description="Segment Gaussian splat PLY files with SAM3 (through ComfyUI) and repair the ground "
                    "under extracted objects, without Blender. Progress goes to stderr; exit code 0 = done, "
                    "1 = failed (one-line reason on stderr), 2 = bad arguments.")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--debug", action="store_true", help="print a traceback on failure")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    s = sub.add_parser("segment", parents=[common], help="text prompt -> object PLY(s), rest PLY, optional ground fill",
                       description="Writes <scene>_<name>.ply (or one per instance), <scene>_rest.ply, "
                                   "with --fill <scene>_filled.ply, and result.json, into --out-dir. "
                                   "--sog adds a .sog next to each PLY.")
    s.add_argument("scene", help="3DGS PLY (binary little endian)")
    s.add_argument("--text", required=True, help="what to segment; comma-separate synonyms")
    s.add_argument("--negative", default="", help="things that must not be in the segment, comma separated")
    s.add_argument("--name", help="segment name used in the file names (default: the first --text word)")
    s.add_argument("--per-instance", action="store_true", help="one PLY per separate piece of the segment")
    s.add_argument("--fill", action="store_true", help="also write the rest with the ground repaired")
    s.add_argument("--out-dir", help="output folder (default: next to the scene)")
    s.add_argument("--workdir", help="views and masks for inspection (default: <out-dir>/<scene>_sam3/<run>)")
    s.add_argument("--up", choices=list(UP), default="-y", help=up)
    g = s.add_argument_group("SAM3 (addon defaults)")
    g.add_argument("--comfy", default="http://127.0.0.1:8188", metavar="URL", help="ComfyUI server (default %(default)s)")
    g.add_argument("--model", default="sam3.1_multiplex_fp16.safetensors", help="SAM3 checkpoint (default %(default)s)")
    g.add_argument("--confidence", type=float, default=0.2, help="text detection threshold (default %(default)s)")
    g.add_argument("--min-opacity", type=float, default=0.02, help="fainter splats are not judged (default %(default)s)")
    g.add_argument("--azimuths", type=int, default=8, help="views per ring; 2 rings + top (default %(default)s)")
    g.add_argument("--resolution", type=int, default=1024, help="view size in pixels (default %(default)s)")
    g.add_argument("--timeout", type=float, default=600.0, help="seconds per ComfyUI job (default %(default)s)")
    _fill_options(s)
    _sog_options(s)
    s.set_defaults(func=cmd_segment)

    f = sub.add_parser("fill", parents=[common], help="ground repair only (numpy, no ComfyUI or GPU)",
                       description="Repair the ground of SCENE where OBJECT(s) stood. All files must share "
                                   "one frame, e.g. the outputs of 'segment'.")
    f.add_argument("scene", help="scene PLY with the objects already removed")
    f.add_argument("objects", nargs="+", metavar="OBJECT", help="PLY of each removed object")
    f.add_argument("--out", required=True, help="filled scene PLY")
    f.add_argument("--json", help="also write a summary (counts, timings) to this file")
    f.add_argument("--up", choices=list(UP), default="-y", help=up)
    _fill_options(f)
    _sog_options(f)
    f.set_defaults(func=cmd_fill)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    log = Log()
    try:
        args.func(args, log)
    except (Failed, OSError, MemoryError) as e:
        if args.debug:
            raise
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - a farm job wants one line and an exit code
        if args.debug:
            raise
        print(f"error: {type(e).__name__}: {e} (run with --debug for a traceback)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
