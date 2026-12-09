"""Ground fill: repair the ground where an extracted object stood.

Pure numpy, no Blender. `plan()` takes the scene splats (object already removed) and the
removed object's splats, all in world space with Z up, and returns which scene splats to
drop and which ground splats to copy where.

Steps: footprint of the removed object on a top-down grid -> height field of the ground
around it, filled smoothly across the footprint -> optional growth of the repair area over
dark (shadowed) ground -> everything of the scene inside the footprint that is not ground
above the ground is junk -> the repair area is covered with patches of real ground splats (surface and the layer under it) copied
from nearby, chosen to match the colour expected there, cross-faded into the rim.
"""
import numpy as np


def _dilate(m, r):
    o = m.copy()
    for _ in range(int(r)):
        p = np.pad(o, 1)
        o = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return o


def _erode(m, r):
    return ~_dilate(~m, r)


def _fill_holes(m):
    out = np.zeros_like(m)
    out[0, :] = out[-1, :] = out[:, 0] = out[:, -1] = True
    out &= ~m
    while True:
        new = _dilate(out, 1) & ~m
        if (new == out).all():
            return ~out
        out = new


def _depth_inside(m, cap):
    """Chamfer distance (cells) from the outside of mask m, capped."""
    d = np.zeros(m.shape, np.float32)
    cur = m.copy()
    for _ in range(int(cap)):
        d += cur
        cur = _erode(cur, 1)
        if not cur.any():
            break
    return d


def _box(a, r=1):
    """NaN-free box blur of a 2D or 3-channel grid."""
    k = 2 * r + 1
    p = np.pad(a, [(r, r), (r, r)] + [(0, 0)] * (a.ndim - 2), mode="edge")
    out = np.zeros_like(a, dtype=np.float64)
    for i in range(k):
        for j in range(k):
            out += p[i:i + a.shape[0], j:j + a.shape[1]]
    return out / (k * k)


def _harmonic(val, known, iters=4000):
    """Fill the unknown cells of val (H,W) or (H,W,C) smoothly from the known ones."""
    v = np.array(val, np.float64)
    known = known.copy()
    filled = known.copy()                                   # nearest-known start, by growing
    while not filled.all():
        p = np.pad(filled, 1)
        pv = np.pad(v * (filled[..., None] if v.ndim == 3 else filled), [(1, 1), (1, 1)] + [(0, 0)] * (v.ndim - 2))
        cnt = (p[:-2, 1:-1].astype(int) + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        s = pv[:-2, 1:-1] + pv[2:, 1:-1] + pv[1:-1, :-2] + pv[1:-1, 2:]
        new = ~filled & (cnt > 0)
        if not new.any():
            break
        c = cnt[new]
        v[new] = s[new] / (c[:, None] if v.ndim == 3 else c)
        filled |= new
    u = ~known
    for _ in range(iters):
        p = np.pad(v, [(1, 1), (1, 1)] + [(0, 0)] * (v.ndim - 2), mode="edge")
        avg = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.25
        v[u] = avg[u]
    return v


def _bilinear(field, x, y):
    """Sample field (H,W) at continuous cell coordinates (x along W, y along H)."""
    H, W = field.shape
    x = np.clip(x - 0.5, 0, W - 1.001)
    y = np.clip(y - 0.5, 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return (field[y0, x0] * (1 - fx) * (1 - fy) + field[y0, x0 + 1] * fx * (1 - fy)
            + field[y0 + 1, x0] * (1 - fx) * fy + field[y0 + 1, x0 + 1] * fx * fy)


def plan(pos, col, alpha, rem_pos, rem_alpha, cell=0.05, pad=4.0, margin=0.25, ground_tol=0.12,
         patch=0.6, band=0.25, shadow=0.7, shadow_reach=1.5, alpha_min=0.002, candidates=800,
         recolor=0.85, seed=0, log=print):
    """pos (n,3) world, col (n,3) 0..1, alpha (n,) of the scene; rem_* of the removed object.
    Returns a dict: drop (n,) bool, junk (n,) bool (subset of drop: not ground), src (k,) indices
    of the ground splats to copy, new_pos (k,3) their world positions, gain (k,3) the colour
    multiplier for each copy (apply to the displayed colour, 0.5 + 0.282 * DC, and to the higher
    SH bands), and debug grids."""
    rng = np.random.default_rng(seed)
    lo = np.percentile(rem_pos[:, :2], 0.5, 0) - pad
    hi = np.percentile(rem_pos[:, :2], 99.5, 0) + pad
    W, H = np.ceil((hi - lo) / cell).astype(int)

    def cells(p):
        g = (p[:, :2] - lo) / cell
        ij = np.floor(g).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < W) & (ij[:, 1] >= 0) & (ij[:, 1] < H)
        return g, ij, ok

    def acc(ij, w):
        a = np.zeros((H, W))
        np.add.at(a, (ij[:, 1], ij[:, 0]), w)
        return a

    # ---- footprint of the removed object
    _, eij, eok = cells(rem_pos)
    foot = acc(eij[eok], rem_alpha[eok]) > 0.3
    foot = _fill_holes(_erode(_dilate(foot, 3), 3))
    R0 = _dilate(foot, round(margin / cell))

    # ---- scene splats in the window
    g, ij, ok = cells(pos)
    win = np.where(ok & (alpha > alpha_min))[0]
    wi, wj = ij[win, 1], ij[win, 0]
    cid = wi * W + wj
    wa, wz = alpha[win].astype(np.float64), pos[win, 2].astype(np.float64)

    # ---- ground height per cell: the 30% point of the opacity along the column
    order = np.lexsort((wz, cid))
    c_s, a_s, z_s = cid[order], wa[order], wz[order]
    cs = np.cumsum(a_s)
    first = np.r_[0, np.where(np.diff(c_s) != 0)[0] + 1]
    start = np.repeat(np.r_[0, cs[first[1:] - 1]], np.diff(np.r_[first, len(c_s)]))
    tot = np.zeros(H * W)
    np.add.at(tot, cid, wa)
    hit = (cs - start) >= 0.3 * tot[c_s]
    cu, fi = np.unique(c_s[hit], return_index=True)
    zcell = np.full(H * W, np.nan)
    zcell[cu] = z_s[hit][fi]
    zcell = zcell.reshape(H, W)
    tot = tot.reshape(H, W)
    known = (tot > 0.15) & ~R0 & np.isfinite(zcell)
    field = _box(_harmonic(np.where(known, zcell, 0.0), known), 1)

    def height(idx):                                         # above the field, per splat
        return pos[idx, 2] - _bilinear(field, g[idx, 0], g[idx, 1])

    h = height(win)
    grd = np.abs(h) < ground_tol
    low = h < ground_tol            # ground layer plus what lies under it: scans often carry most
    #                                 of the ground's opacity in large splats below the surface
    ga = acc(ij[win[grd]], wa[grd])                           # ground-layer opacity per cell
    has = ga > 0.1
    # colour seen from above: surface and under-layer, weighted by opacity, spread over ~15 cm.
    # (Weighting by splat area as well was tried and gave blotchier fills.)
    cw = wa
    den = _box(acc(ij[win[low]], cw[low]), 3)
    gcol = np.zeros((H, W, 3))
    for k in range(3):
        gcol[:, :, k] = _box(acc(ij[win[low]], cw[low] * col[win[low], k]), 3) / np.maximum(den, 1e-12)
    clean = has & (ga > 0.6 * tot)                           # nothing much standing on it

    # ---- grow the repair area over dark ground next to the footprint (cast shadow)
    R = R0.copy()
    if shadow:
        lum = gcol.mean(2)
        near = _dilate(R0, round(pad * 0.75 / cell)) & ~_dilate(R0, round(shadow_reach / cell)) & clean
        ref = np.median(lum[near]) if near.any() else np.median(lum[clean])
        dark = (lum < shadow * ref) & _dilate(R0, round(shadow_reach / cell))
        S = R0.copy()
        while True:
            new = S | (_dilate(S, 1) & dark)
            if (new == S).all():
                break
            S = new
        R = _fill_holes(_erode(_dilate(S, 2), 2)) | R0
        log(f"shadow: reference luminance {ref:.3f}, repair area {R0.sum() * cell * cell:.1f} -> {R.sum() * cell * cell:.1f} m2")

    donor = clean & ~_dilate(R, 2)
    if shadow:
        donor &= lum > shadow * ref
    exp = _harmonic(np.where(donor[..., None], gcol, 0.0), donor, iters=1500)   # colour expected in R

    # ---- what goes: in R0 everything; in the shadow part only the ground layer
    inR = R[wi, wj]
    inR0 = R0[wi, wj]
    depth = _depth_inside(R, round(band / cell) + 1)[wi, wj] / max(1.0, band / cell)
    fade = np.clip(depth, 0, 1)                               # 0 at the rim, 1 inside
    keep_orig = low & inR & (rng.random(len(win)) > fade)     # cross-fade: originals thin out inward
    drop_w = (inR0 | (inR & low)) & ~keep_orig
    junk_w = inR0 & ~low
    drop = np.zeros(len(pos), bool)
    junk = np.zeros(len(pos), bool)
    drop[win[drop_w]] = True
    junk[win[junk_w]] = True

    # ---- donors: ground-layer splats and the under-layer on donor cells, indexed by cell
    dsel = low & donor[wi, wj]
    didx = win[dsel]
    dcid = cid[dsel]
    o2 = np.argsort(dcid, kind="stable")
    didx, dcid = didx[o2], dcid[o2]
    dstart = np.searchsorted(dcid, np.arange(H * W))
    dend = np.searchsorted(dcid, np.arange(H * W), side="right")

    # ---- patches over R: jittered centres, each R cell goes to its nearest centre
    ri, rj = np.where(R)
    step = max(2, round(patch / cell))
    ci, cj = np.meshgrid(np.arange(ri.min(), ri.max() + step, step), np.arange(rj.min(), rj.max() + step, step), indexing="ij")
    cen = np.c_[ci.ravel(), cj.ravel()] + rng.uniform(-0.3, 0.3, (ci.size, 2)) * step
    d2 = ((ri[:, None] - cen[None, :, 0]) ** 2 + (rj[:, None] - cen[None, :, 1]) ** 2)
    d2 = d2 + rng.uniform(0, (0.35 * step) ** 2, d2.shape)
    owner = d2.argmin(1)

    rad = rng.uniform(0.5, 1.0, candidates) ** 0.5 * (pad * 1.6 / cell)
    ang = rng.uniform(0, 2 * np.pi, candidates)
    cand = np.unique(np.c_[np.round(rad * np.sin(ang)), np.round(rad * np.cos(ang))].astype(int), axis=0)
    cand = np.r_[cand, -cand]

    src, dx, dy, dst_cell, src_cell = [], [], [], [], []
    unfilled = 0
    used = np.zeros((H, W), np.int32)
    for k in np.unique(owner):
        m = owner == k
        pi, pj = ri[m], rj[m]
        si, sj = pi[None, :] + cand[:, 0:1], pj[None, :] + cand[:, 1:2]
        inside = (si >= 0) & (si < H) & (sj >= 0) & (sj < W)
        sic, sjc = np.clip(si, 0, H - 1), np.clip(sj, 0, W - 1)
        frac = (donor[sic, sjc] & inside).mean(1)
        want = exp[pi, pj].mean(0)
        got = (gcol[sic, sjc] * (donor[sic, sjc] & inside)[..., None]).sum(1) / np.maximum(1, (donor[sic, sjc] & inside).sum(1))[:, None]
        cost = np.abs(got - want).sum(1) + 0.004 * np.hypot(cand[:, 0], cand[:, 1]) * cell \
            + 0.05 * used[sic, sjc].mean(1) + rng.uniform(0, 0.01, len(cand))
        for need in (0.97, 0.85, 0.6):
            okc = frac >= need
            if okc.any():
                break
        else:
            unfilled += 1
            continue
        b = np.where(okc)[0][cost[okc].argmin()]
        ti, tj = cand[b]
        used[np.clip(pi + ti, 0, H - 1), np.clip(pj + tj, 0, W - 1)] += 1
        sc = (pi + ti) * W + (pj + tj)
        v = inside[b]
        for c, tc in zip(sc[v], (pi * W + pj)[v]):
            a, e = dstart[c], dend[c]
            if e > a:
                src.append(didx[a:e])
                dst_cell.append(np.full(e - a, tc))
                src_cell.append(np.full(e - a, c))
                dx.append(np.full(e - a, -tj * cell))
                dy.append(np.full(e - a, -ti * cell))
    if not src:
        raise RuntimeError("no ground found to copy from")
    src = np.concatenate(src)
    dst_cell = np.concatenate(dst_cell)
    new = pos[src].astype(np.float64).copy()
    zrel = height(src)
    new[:, 0] += np.concatenate(dx)
    new[:, 1] += np.concatenate(dy)
    gn = (new[:, :2] - lo) / cell
    new[:, 2] = _bilinear(field, gn[:, 0], gn[:, 1]) + zrel
    fd = _depth_inside(R, round(band / cell) + 1).ravel()[dst_cell] / max(1.0, band / cell)
    keepc = rng.random(len(src)) < np.clip(fd, 0, 1)          # clones thin out toward the rim
    # colour correction: scale each copy so the colour of its source spot (seen over ~15 cm)
    # becomes the colour expected at its new spot; finer texture is left alone
    src_cell = np.concatenate(src_cell)
    # brightness only: a per-channel gain tints dark splats pink or green
    gain = exp.mean(2).ravel()[dst_cell] / np.maximum(gcol.mean(2).ravel()[src_cell], 0.02)
    gain = np.repeat((1.0 + recolor * (np.clip(gain, 0.5, 2.0) - 1.0))[:, None], 3, 1)
    src, new, gain = src[keepc], new[keepc], gain[keepc].astype(np.float32)
    log(f"repair area {R.sum() * cell * cell:.1f} m2, {len(np.unique(owner))} patches ({unfilled} unfilled), "
        f"dropped {int(drop.sum()):,} (junk {int(junk.sum()):,}), copied {len(src):,}")
    return dict(drop=drop, junk=junk, src=src, new_pos=new, gain=gain, lo=lo, cell=cell, shape=(H, W),
                foot=foot, R0=R0, R=R, field=field, donor=donor, exp=exp, gcol=gcol)
