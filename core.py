"""Multi-view SAM3 segmentation of Gaussian splats, pure numpy (no bpy).

Pipeline: crop the splat -> orbit of orthographic point renders with a per-point pixel map
-> SAM3 masks per view (text prompts, or clicked 3D points projected into every view where
they are visible) -> per-point vote across views -> one label per splat point.
"""
import json
import os

import numpy as np

from . import pngio

SH_C0 = 0.28209479177387814
BG = 200


# ---------------------------------------------------------------- data prep

def colors_from_dc(dc):
    """SH degree-0 coefficients -> uint8 rgb."""
    return (np.clip(0.5 + SH_C0 * dc[:, :3], 0.0, 1.0) * 255).astype(np.uint8)


def crop_mask(pos, alpha, alpha_min=0.02, percentile=1.0, box=None, keep=None):
    """Boolean mask of points used for segmentation.

    box: (inv_matrix 4x4, lo xyz, hi xyz) - points tested in the box object's local space.
    keep: optional precomputed boolean mask (e.g. edit-mode selection).
    Without box/keep, a percentile bound (+5% pad) drops far floaters.
    """
    m = alpha > alpha_min
    if keep is not None:
        m &= keep
    if box is not None:
        inv, lo, hi = box
        q = pos @ inv[:3, :3].T + inv[:3, 3]
        m &= np.all((q >= lo) & (q <= hi), axis=1)
    elif keep is None and percentile > 0 and m.sum() > 100:
        lo = np.percentile(pos[m], percentile, axis=0)
        hi = np.percentile(pos[m], 100 - percentile, axis=0)
        pad = (hi - lo) * 0.05
        m &= np.all((pos >= lo - pad) & (pos <= hi + pad), axis=1)
    return m


# ---------------------------------------------------------------- views

def make_views(n_az=8, elevations=(10.0, 40.0), top=True, arc=360.0, az0=0.0):
    """(azimuth, elevation) list. arc < 360 spreads the azimuths over +-arc/2 around az0
    (for captures shot from one side)."""
    if arc >= 359.9:
        azs = [az0 + 360.0 * k / n_az for k in range(n_az)]
    else:
        azs = [az0 - arc / 2 + arc * k / max(n_az - 1, 1) for k in range(n_az)]
    views = [(az % 360.0, float(el)) for el in elevations for az in azs]
    if top:
        views.append((0.0, 90.0))
    return views


def basis(az, el):
    a, e = np.radians(az), np.radians(el)
    to_cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    f = -to_cam
    up = np.array([0.0, 0.0, 1.0]) if el < 85 else np.array([-np.cos(a), -np.sin(a), 0.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return r, u, f


def render_view(p, col, centre, az, el, res=1024, depth_tol=0.05, splat_px=1,
                 scale=None, alpha=None, render_alpha=0.02, max_radius=4, surface=0.5, slices=32):
    """Orthographic Gaussian splat render with front-to-back alpha compositing.

    Each splat is an isotropic Gaussian (sigma from its largest scale axis, at least
    splat_px/2 px, footprint round(1.5 sigma) capped at max_radius px). Splats are binned into depth
    slices of equal count, composited slice by slice (front first) with bincount; inside a
    slice the overlap is order-free (exact transmittance, opacity-weighted colour). A pixel's
    surface depth is the opacity-weighted depth of the slice where accumulated opacity
    crosses `surface`; a splat is visible if its centre is no deeper than that + depth_tol.
    Returns dict(img, pix, vis, w, h, az, el)."""
    r, u, f = basis(az, el)
    q = p - centre
    x, y, z = q @ r, q @ u, (q @ f).astype(np.float32)
    hw = max(float(np.abs(x).max()), 1e-3) * 1.03
    hh = max(float(np.abs(y).max()), 1e-3) * 1.03
    ppm = res / (2.0 * max(hw, hh))
    W, H = max(16, int(np.ceil(2 * hw * ppm))), max(16, int(np.ceil(2 * hh * ppm)))
    fx, fy = ((x + hw) * ppm).astype(np.float32), ((hh - y) * ppm).astype(np.float32)
    ix = fx.astype(np.int32).clip(0, W - 1)
    iy = fy.astype(np.int32).clip(0, H - 1)
    pix = iy * W + ix
    m = W * H

    n = len(p)
    op = np.ones(n, np.float32) if alpha is None else np.clip(alpha, 0, 0.995).astype(np.float32)
    sig = np.full(n, max(splat_px / 2.0, 0.5), np.float32)
    if scale is not None:
        sig = np.maximum(sig, (scale * ppm).astype(np.float32))
    rad = np.clip(np.rint(1.5 * sig), 1, max_radius).astype(np.int32)

    sid = np.nonzero(op >= render_alpha)[0]
    # depth slice per splat (equal counts, front = 0)
    zo = sid[np.argsort(z[sid], kind="stable")]
    nsl = max(1, min(slices, len(zo) // 2000 or 1))
    slice_of = np.empty(n, np.int16)
    slice_of[zo] = (np.arange(len(zo)) * nsl // max(len(zo), 1)).astype(np.int16)
    # order by radius so each offset takes a suffix
    sid = sid[np.argsort(rad[sid], kind="stable")]
    rs = rad[sid]
    rmax = int(rs[-1]) if len(sid) else 0

    K, P, A = [], [], []
    for dy in range(-rmax, rmax + 1):
        for dx in range(-rmax, rmax + 1):
            d2 = dx * dx + dy * dy
            need = int(np.ceil(np.sqrt(d2))) if d2 else 0
            k = sid[np.searchsorted(rs, max(need, 1)):] if d2 else sid
            xx, yy = ix[k] + dx, iy[k] + dy
            ex, ey = xx + 0.5 - fx[k], yy + 0.5 - fy[k]
            s = sig[k]
            a = op[k] * np.exp(-0.5 * (ex * ex + ey * ey) / (s * s))
            ok = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H) & (a > 1.0 / 255)
            K.append(k[ok]); P.append(yy[ok] * W + xx[ok]); A.append(a[ok])
    K, P, A = np.concatenate(K), np.concatenate(P), np.concatenate(A)
    o = np.argsort(slice_of[K], kind="stable")            # int16 key -> radix sort
    K, P, A = K[o], P[o], A[o]
    bounds = np.searchsorted(slice_of[K], np.arange(nsl + 1))

    T = np.ones(m, np.float32)
    acc = np.zeros((m, 3), np.float32)
    surf = np.full(m, np.inf, np.float32)
    la_all = np.log1p(-np.minimum(A, 0.995)).astype(np.float32)
    for si in range(nsl):
        b0, b1 = bounds[si], bounds[si + 1]
        if b0 == b1:
            continue
        k, pp, a, la = K[b0:b1], P[b0:b1], A[b0:b1], la_all[b0:b1]
        S = np.bincount(pp, a, m)
        hit = S > 0
        L = np.bincount(pp, la, m)
        eL = np.exp(L).astype(np.float32)
        w = np.where(hit, T * (1 - eL) / np.where(hit, S, 1), 0).astype(np.float32)   # T * slice opacity / sum a
        for ch in range(3):
            acc[:, ch] += w * np.bincount(pp, a * col[k, ch], m)
        Tn = T * eL
        cross = hit & (T > 1 - surface) & (Tn <= 1 - surface)
        if cross.any():
            zw = np.bincount(pp, a * z[k], m)
            surf[cross] = (zw[cross] / S[cross]).astype(np.float32)
        T = Tn
    img = np.clip(acc + T[:, None] * BG, 0, 255).astype(np.uint8).reshape(H, W, 3)
    img = pngio.median3(img)

    sp = np.pad(surf.reshape(H, W), 1, constant_values=np.inf)
    smin = surf.reshape(H, W).copy()
    for dy in range(3):
        for dx in range(3):
            np.minimum(smin, sp[dy:dy + H, dx:dx + W], out=smin)
    zf = smin.reshape(-1)[pix]
    vis = (z <= zf + depth_tol) | ~np.isfinite(zf)
    return {"img": img, "pix": pix.astype(np.int32), "vis": vis, "w": W, "h": H, "az": az, "el": el}


def png_bytes(img):
    return pngio.encode(img)


def pixel_of(view, idx):
    """(x, y) pixel centres of point indices in a view."""
    p = view["pix"][idx]
    return np.stack([p % view["w"] + 0.5, p // view["w"] + 0.5], axis=1)


# ---------------------------------------------------------------- vote

def vote(n, views, masks, n_labels, min_frac=0.2, min_views=3, prio=None, alt_margin=0.3):
    """masks: {(view_i, label_i): bool (h, w)}. Each label is judged only over views it was
    prompted in, and a point needs to be seen in >= min_views of them (fewer views for labels
    with fewer prompted views). prio (L,): among labels that pass, higher priority wins
    (clicked segments over text segments), then the higher vote.
    Returns dict: lab (int16, -1 = none), conf (best vote fraction), frac (L, n),
    seen (n,) most prompted views of any label the point was visible in, need (int),
    alt (int16) runner-up label of the same priority within alt_margin of the winner, else -1."""
    score = np.zeros((n_labels, n), np.float32)
    seen = np.zeros((n_labels, n), np.float32)
    for (vi, li), m in masks.items():
        v = views[vi]
        vis = v["vis"]
        seen[li] += vis
        score[li] += m.reshape(-1)[v["pix"]] * vis
    frac = score / np.maximum(seen, 1)
    none = np.full(n, -1, np.int16)
    if n_labels == 0:
        return {"lab": none, "conf": np.zeros(n, np.float32), "frac": frac,
                "seen": np.zeros(n, np.int16), "need": 1, "alt": none}
    nviews = np.zeros(n_labels)
    for (_, li) in masks:
        nviews[li] += 1
    need = np.minimum(min_views, np.maximum(nviews, 1))
    prio = np.zeros(n_labels) if prio is None else np.asarray(prio, float)
    ok = (frac >= min_frac) & (seen >= need[:, None])
    rank = np.where(ok, frac + 2.0 * prio[:, None], -1.0).astype(np.float32)
    best = rank.argmax(0)
    ar = np.arange(n)
    has = rank[best, ar] >= 0
    lab = np.where(has, best, -1).astype(np.int16)
    alt = none.copy()
    if n_labels > 1:
        r2 = rank.copy()
        r2[best, ar] = -1
        second = r2.argmax(0)
        close = (has & (r2[second, ar] >= 0) & (prio[second] == prio[best])
                 & (frac[best, ar] - frac[second, ar] < alt_margin))
        alt = np.where(close, second, -1).astype(np.int16)
    return {"lab": lab, "conf": frac.max(0), "frac": frac, "seen": seen.max(0).astype(np.int16),
            "need": int(min(min_views, max(nviews.max(), 1))), "alt": alt}


def click_box(pts, pad=0.35, min_pad=0.0, min_clicks=3):
    """Padded world AABB (lo, hi) around clicked points, or None with fewer than min_clicks.
    Each axis is padded by a fraction of its own extent, but never less than that fraction of
    40% of the largest extent: clicks lie on the side of the object that faces the camera, so
    their own depth extent undersells the object."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    if len(pts) < min_clicks:
        return None
    lo, hi = pts.min(0), pts.max(0)
    ext = hi - lo
    p = np.maximum(pad * np.maximum(ext, 0.4 * float(ext.max())), min_pad)
    return lo - p, hi + p


def in_box(pos, box):
    return np.all((pos >= box[0]) & (pos <= box[1]), axis=1)


def propagation_prompts(view, lab, frac, li, n_pts=3, min_count=150):
    """Pick positive points for label li in a view where none of its clicks are visible,
    from points already voted into li. Interior first (closest to the pixel median), then
    farthest-point spread among the most confident."""
    cand = np.nonzero((lab == li) & view["vis"])[0]
    if len(cand) < min_count:
        return None
    cand = cand[np.argsort(-frac[li, cand])][: max(min_count, len(cand) // 2)]
    xy = pixel_of(view, cand)
    picks = [int(np.argmin(((xy - np.median(xy, 0)) ** 2).sum(1)))]
    d = ((xy - xy[picks[0]]) ** 2).sum(1)
    for _ in range(n_pts - 1):
        k = int(np.argmax(d))
        picks.append(k)
        d = np.minimum(d, ((xy - xy[k]) ** 2).sum(1))
    return cand[picks]


# ---------------------------------------------------------------- pipeline

class Cancelled(Exception):
    pass


def run_pipeline(pos, col, segments, client, cfg, progress=None, cancel=None, scale=None, alpha=None):
    """pos (n,3) world positions of cropped points, col (n,3) uint8, scale (n,) world-space
    Gaussian sigma (max axis), alpha (n,) opacity.

    segments: list of dict(name, mode 'TEXT'|'POINTS', prompts [str], pos_idx [int], neg_idx [int],
              exclude [str] text prompts whose masks are cut out of this segment's mask in every view,
              zoom (lo, hi) optional world box: a POINTS segment with a zoom box gets its own
              views that render only the splats inside it, so the object fills the frame)
    cfg: dict with views, res, depth_tol, splat_px, confidence, min_frac, propagate,
         others_negative, workdir, model_path, run_id
    Returns the vote() dict (lab, conf, seen, need, alt, frac) + regions: per segment the final
    zoom box (lo, hi) or None.
    """
    def tick(msg, frac=None):
        if cancel is not None and cancel():
            raise Cancelled()
        if progress is not None:
            progress(msg, frac)

    n = len(pos)
    centre = 0.5 * (pos.min(0) + pos.max(0))
    size = float((pos.max(0) - pos.min(0)).max())
    vdefs = cfg["views"]
    wd = cfg["workdir"]
    os.makedirs(os.path.join(wd, "masks"), exist_ok=True)

    # view specs: global views (text segments, point segments without a zoom box) + zoomed
    # views owned by one point segment
    specs = []
    if any(s["mode"] == "TEXT" or s.get("zoom") is None for s in segments):
        specs += [(az, el, None, None) for az, el in vdefs]
    for li, s in enumerate(segments):
        if s["mode"] == "POINTS" and s.get("zoom") is not None:
            sub = np.nonzero(in_box(pos, s["zoom"]))[0]
            if len(sub) >= 50:
                specs += [(az, el, li, sub) for az, el in vdefs]
            else:
                s["zoom"] = None
                if not any(sp[2] is None for sp in specs):
                    specs = [(az, el, None, None) for az, el in vdefs] + specs

    views, names = [None] * len(specs), [None] * len(specs)

    def render(i):
        az, el, only, sub = specs[i]
        if sub is None:
            v = render_view(pos, col, centre, az, el, cfg["res"], cfg["depth_tol"], cfg["splat_px"],
                            scale, alpha, cfg.get("render_alpha", 0.02))
        else:
            lo, hi = segments[only]["zoom"]
            zs = float((hi - lo).max())
            k = max(size, 1e-9) / max(zs, 1e-9)            # zoom factor: splats cover more pixels
            sv = render_view(pos[sub], col[sub], 0.5 * (lo + hi), az, el, cfg["res"],
                             cfg["depth_tol"] / k, cfg["splat_px"],
                             None if scale is None else scale[sub], None if alpha is None else alpha[sub],
                             cfg.get("render_alpha", 0.02), max_radius=int(np.clip(round(4 * k), 4, 14)))
            v = dict(sv, pix=np.zeros(n, np.int32), vis=np.zeros(n, bool))
            v["pix"][sub] = sv["pix"]
            v["vis"][sub] = sv["vis"]
        v["only"] = only
        data = png_bytes(v["img"])
        with open(os.path.join(wd, f"view_{i:02d}.png"), "wb") as fh:
            fh.write(data)
        up = client.upload_png(data, f"view_{i:02d}.png", f"splat_sam3/{cfg['run_id']}")
        names[i] = f'{up["subfolder"]}/{up["name"]}' if up.get("subfolder") else up["name"]
        del v["img"]
        views[i] = v

    for i in range(len(specs)):
        tick(f"Rendering view {i + 1}/{len(specs)}", 0.1 * i / len(specs))
        render(i)
    excl_clear = lambda i: [excl.pop(k) for k in [k for k in excl if k[0] == i]]

    def uses(li, v):
        s = segments[li]
        if s["mode"] == "POINTS" and s.get("zoom") is not None:
            return v["only"] == li
        return v["only"] is None

    masks, excl, swallowed = {}, {}, {}
    prog = {"k": 0, "total": 1}

    def run_job(vi, li, kind, payload, tag=""):
        v = views[vi]
        tick(f"SAM3 {tag}{segments[li]['name']} - view {vi + 1}/{len(views)} "
             f"({prog['k'] + 1}/{prog['total']})", 0.1 + 0.85 * min(1.0, prog["k"] / prog["total"]))
        prog["k"] += 1
        if kind == "TEXT":
            m = np.zeros((v["h"], v["w"]), bool)
            for pr in payload:
                m |= client.text_mask(names[vi], pr, cfg["confidence"], cfg["model_path"], (v["w"], v["h"]))
        else:
            pp, nn = payload
            m = client.point_mask(names[vi], pp.tolist(), nn.tolist(), cfg["model_path"], (v["w"], v["h"]))
        s = segments[li]
        if kind == "TEXT" and s["mode"] == "TEXT":
            # helper clicks on a text segment: positives add what they hit, every negative
            # takes away the thing under it (one click each, so SAM picks the small part)
            vis = v["vis"]
            pp = [i for i in s["pos_idx"] if vis[i]]
            if pp:
                m |= client.point_mask(names[vi], pixel_of(v, np.array(pp, int)).tolist(), [],
                                       cfg["model_path"], (v["w"], v["h"]))
            for i in s["neg_idx"]:
                if vis[i]:
                    m &= ~client.point_mask(names[vi], pixel_of(v, np.array([i], int)).tolist(), [],
                                            cfg["model_path"], (v["w"], v["h"]))
        whole = m.copy()
        for pr in s.get("exclude", ()):
            if not m.any():
                break
            key = (vi, pr)
            if key not in excl:
                excl[key] = client.text_mask(names[vi], pr, cfg["confidence"], cfg["model_path"], (v["w"], v["h"]))
                _save_mask(wd, vi, "not_" + pr, excl[key])
            # a Not prompt that covers nearly all of the segment in this view is its container
            # ("head" for a crown), not something beside it: cutting it would delete the segment
            if (whole & excl[key]).sum() > 0.8 * whole.sum():
                swallowed[(li, pr)] = swallowed.get((li, pr), 0) + 1
                continue
            m &= ~excl[key]
        masks[(vi, li)] = m
        _save_mask(wd, vi, segments[li]["name"], m)

    def seg_jobs(li):
        """(view, label, kind, payload) for one segment's first pass"""
        s, out = segments[li], []
        for vi, v in enumerate(views):
            if not uses(li, v):
                continue
            if s["mode"] == "TEXT":
                if s["prompts"]:
                    out.append((vi, li, "TEXT", s["prompts"]))
            else:
                pts = _point_prompt(v, segments, li, cfg["others_negative"])
                if pts is not None:
                    out.append((vi, li, "POINTS", pts))
        return out

    jobs = [j for li in range(len(segments)) for j in seg_jobs(li)]
    prog["total"] = max(1, len(jobs))
    for j in jobs:
        run_job(*j)

    prio = [1.0 if s["mode"] == "POINTS" else 0.0 for s in segments]

    def do_vote():
        return vote(n, views, masks, len(segments), cfg["min_frac"], cfg.get("min_views", 3), prio)

    res = do_vote()

    # a zoom box that the result presses against was too tight (clicks close together):
    # grow it, re-render that segment's views and prompt again
    for _ in range(int(cfg.get("grow", 3))):
        grown = []
        for li, sg in enumerate(segments):
            if sg["mode"] != "POINTS" or sg.get("zoom") is None:
                continue
            lo, hi = sg["zoom"]
            lo0, hi0 = sg.setdefault("zoom0", (lo, hi))
            # only splats the views agree on count as "the object": loose background that a
            # few masks caught at the box edge must not push the box out
            pts = pos[(res["lab"] == li) & (res["frac"][li] >= 0.6)]
            if len(pts) < 50:
                continue
            ext = hi - lo
            edge = 0.04 * ext
            thr = cfg.get("grow_touch", 0.02)
            at_lo = (pts < lo + edge).mean(0) > thr          # per axis: result presses on that face
            at_hi = (pts > hi - edge).mean(0) > thr
            if not (at_lo.any() or at_hi.any()):
                continue
            # never beyond the first box plus its own size on each side
            new = (np.maximum(lo - 0.75 * ext * at_lo, lo0 - (hi0 - lo0)),
                   np.minimum(hi + 0.75 * ext * at_hi, hi0 + (hi0 - lo0)))
            if np.allclose(new[0], lo) and np.allclose(new[1], hi):
                continue
            sg["zoom"] = new
            sub = np.nonzero(in_box(pos, sg["zoom"]))[0]
            mine = [i for i, sp in enumerate(specs) if sp[2] == li]
            for i in mine:
                specs[i] = specs[i][:3] + (sub,)
                masks.pop((i, li), None)
                excl_clear(i)
                tick(f"Zoom box of {sg['name']} was too tight: re-rendering", None)
                render(i)
            grown.append(li)
        if not grown:
            break
        jobs = [j for li in grown for j in seg_jobs(li)]
        prog.update(k=0, total=max(1, len(jobs)))
        for j in jobs:
            run_job(*j, tag="regrow ")
        res = do_vote()

    if cfg.get("propagate"):
        extra = []
        for li, s in enumerate(segments):
            if s["mode"] != "POINTS":
                continue
            for vi, v in enumerate(views):
                if (vi, li) in masks or not uses(li, v):
                    continue
                pp = propagation_prompts(v, res["lab"], res["frac"], li)
                if pp is None:
                    continue
                neg = []
                if cfg["others_negative"]:
                    for lj, o in enumerate(segments):
                        if lj != li and o["mode"] == "POINTS":
                            neg += [i for i in o["pos_idx"] if v["vis"][i]]
                extra.append((vi, li, "POINTS",
                              (pixel_of(v, pp), pixel_of(v, np.array(neg, int)) if neg else np.zeros((0, 2)))))
        prog.update(k=0, total=max(1, len(extra)))
        for j in extra:
            run_job(*j, tag="propagate ")
        if extra:
            res = do_vote()

    tick("Voting done", 1.0)
    lab = res["lab"]
    counts = {s["name"]: int((lab == i).sum()) for i, s in enumerate(segments)}
    counts["unlabelled"] = int((lab < 0).sum())
    with open(os.path.join(wd, "result.json"), "w") as fh:
        json.dump({"views": [[v["az"], v["el"], v["w"], v["h"], v["only"]] for v in views],
                   "segments": [s["name"] for s in segments], "counts": counts,
                   "masks": len(masks)}, fh, indent=1)
    res["not_ignored"] = [(segments[li]["name"], pr, k) for (li, pr), k in sorted(swallowed.items())]
    res["regions"] = [None if sg.get("zoom") is None else (sg["zoom"][0].tolist(), sg["zoom"][1].tolist())
                      for sg in segments]
    return res


def _point_prompt(view, segments, li, others_negative):
    vis = view["vis"]
    s = segments[li]
    pos = [i for i in s["pos_idx"] if vis[i]]
    if not pos:
        return None
    neg = [i for i in s["neg_idx"] if vis[i]]
    if others_negative:
        for lj, o in enumerate(segments):
            if lj != li and o["mode"] == "POINTS":
                neg += [i for i in o["pos_idx"] if vis[i]]
    neg_xy = pixel_of(view, np.array(neg, int)) if neg else np.zeros((0, 2))
    return pixel_of(view, np.array(pos, int)), neg_xy


def _save_mask(wd, vi, name, m):
    safe = "".join(c if c.isalnum() else "_" for c in name)
    with open(os.path.join(wd, "masks", f"view_{vi:02d}__{safe}.png"), "wb") as fh:
        fh.write(pngio.encode((m * 255).astype(np.uint8)))
