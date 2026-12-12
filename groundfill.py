"""Ground fill: repair the ground where an extracted object stood.

Pure numpy, no Blender. `plan()` takes the scene splats (object already removed) and the
removed object's splats, all in world space with Z up, and returns which scene splats to
drop and which ground splats to copy where.

Steps: footprint of the removed object on a top-down grid -> height field of the ground
around it (cells that stick out of it, such as tree trunks and leftovers of the object, are
ignored), filled smoothly across the footprint and pulled toward a flat plane -> optional growth of the repair area over
dark (shadowed) ground -> everything of the scene inside the footprint that is not ground
above the ground is junk -> the repair area is covered with patches of real ground splats (surface and the layer under it) copied
from nearby, chosen to match the color expected there, cross-faded into the rim.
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


def _plane(z, m, iters=6):
    """Plane through z on the cells of mask m, fitted so that outliers barely count. Returns it
    as a grid."""
    yy, xx = np.nonzero(m)
    zz = z[m]
    A = np.c_[xx, yy, np.ones(len(xx))].astype(np.float64)
    w = np.ones(len(zz))
    c = np.array([0.0, 0.0, np.median(zz) if len(zz) else 0.0])
    if len(zz) >= 3:
        for _ in range(iters):
            sw = np.sqrt(w)
            c = np.linalg.lstsq(A * sw[:, None], zz * sw, rcond=None)[0]
            r = zz - A @ c
            sc = max(1.4826 * np.median(np.abs(r - np.median(r))), 0.02)
            w = 1.0 / (1.0 + (r / (2.0 * sc)) ** 2)
    gy, gx = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    return c[0] * gx + c[1] * gy + c[2]


def _ground_level(res, known, block, up=0.4, down=0.6):
    """Local ground level of res (height over a plane) on the known cells: the lower quartile
    in blocks of `block` cells, blocks that stick out from their neighbors thrown away, the
    gaps filled smoothly. Ground is the lowest surface, so tree trunks and floating leftovers
    do not pull this up."""
    H, W = res.shape
    Hc, Wc = -(-H // block), -(-W // block)
    yy, xx = np.nonzero(known)
    bid = (yy // block) * Wc + xx // block
    o = np.lexsort((res[yy, xx], bid))
    b_s, r_s = bid[o], res[yy, xx][o]
    lvl = np.full(Hc * Wc, np.nan)
    if len(b_s):
        first = np.r_[0, np.where(np.diff(b_s) != 0)[0] + 1]
        cnt = np.diff(np.r_[first, len(b_s)])
        okb = cnt >= max(8, 0.05 * block * block)
        lvl[b_s[first][okb]] = r_s[(first + (0.25 * (cnt - 1)).astype(int))[okb]]
    lvl = lvl.reshape(Hc, Wc)
    for _ in range(3):                                       # blocks that stick out from the rest
        bad = np.zeros_like(lvl, bool)
        for i, j in zip(*np.nonzero(np.isfinite(lvl))):
            nb = lvl[max(0, i - 2):i + 3, max(0, j - 2):j + 3]
            nb = nb[np.isfinite(nb)]
            if len(nb) >= 4:
                d = lvl[i, j] - np.median(nb)
                bad[i, j] = d > up or d < -down
        if not bad.any():
            break
        lvl[bad] = np.nan
    ok = np.isfinite(lvl)
    if not ok.any():
        return np.zeros((H, W))
    lvl = _harmonic(np.where(ok, lvl, 0.0), ok, iters=500)
    gy, gx = np.mgrid[0:H, 0:W]
    return _bilinear(np.pad(lvl, 1, mode="edge"), (gx + 0.5) / block + 1.0, (gy + 0.5) / block + 1.0)


def plan(pos, col, alpha, rem_pos, rem_alpha, cell=0.05, pad=4.0, margin=0.25, ground_tol=0.12,
         patch=0.6, band=0.25, shadow=0.7, shadow_reach=1.5, alpha_min=0.002, candidates=800,
         recolor=0.85, flatten=0.5, bump_tol=0.3, seed=0, log=print):
    """pos (n,3) world, col (n,3) 0..1, alpha (n,) of the scene; rem_* of the removed object.
    Returns a dict: drop (n,) bool, junk (n,) bool (subset of drop: not ground), src (k,) indices
    of the ground splats to copy, new_pos (k,3) their world positions, gain (k,3) the color
    multiplier for each copy (apply to the displayed color, 0.5 + 0.282 * DC, and to the higher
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
    # a cell whose height sticks out of the ground around it is a tree trunk or a leftover of
    # the object, not ground: left in, the smooth fill rises to it and the copies pile up
    # into a cone. Such cells are filled in like the footprint.
    if not known.any():
        raise RuntimeError("no ground found around the object")
    plane = _plane(zcell, known)
    off = np.where(known, zcell - plane, 0.0) - _ground_level(np.where(known, zcell - plane, 0.0), known, max(4, round(1.0 / cell)))
    odd = known & ((off > bump_tol) | (off < -2.0 * bump_tol))
    known &= ~odd
    if not known.any():
        raise RuntimeError("no ground found around the object")
    log(f"ground height: {int(odd.sum()):,} cells ({odd.sum() * cell * cell:.1f} m2) stick out and are ignored")
    field = _box(_harmonic(np.where(known, zcell, 0.0), known), 1)

    def height(idx):                                         # above the field, per splat
        return pos[idx, 2] - _bilinear(field, g[idx, 0], g[idx, 1])

    h = height(win)
    grd = np.abs(h) < ground_tol
    low = h < ground_tol            # ground layer plus what lies under it: scans often carry most
    #                                 of the ground's opacity in large splats below the surface
    ga = acc(ij[win[grd]], wa[grd])                           # ground-layer opacity per cell
    has = ga > 0.1
    # color seen from above: surface and under-layer, weighted by opacity, spread over ~15 cm.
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

    # ---- flatten: pull the height of the repair toward the plane of the ground around it,
    # fully inside, not at all at the rim, so the fill meets the surroundings without a step
    place = field
    if flatten > 0:
        ring = known & _dilate(R, round(1.5 / cell)) & ~R
        flat = _plane(field, ring if ring.sum() >= 50 else known)
        ramp = np.clip(_depth_inside(R, round(0.5 / cell) + 1) / max(1.0, 0.5 / cell), 0, 1)
        place = field + flatten * ramp * (flat - field)
        log(f"flatten {flatten:.2f}: the repair moves by up to {np.abs(place - field)[R].max():.2f} m")

    donor = clean & ~_dilate(R, 2)
    if shadow:
        donor &= lum > shadow * ref
    exp = _harmonic(np.where(donor[..., None], gcol, 0.0), donor, iters=1500)   # color expected in R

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

    # ---- patches over R: jittered centers, each R cell goes to its nearest center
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
    new[:, 2] = _bilinear(place, gn[:, 0], gn[:, 1]) + zrel
    fd = _depth_inside(R, round(band / cell) + 1).ravel()[dst_cell] / max(1.0, band / cell)
    keepc = rng.random(len(src)) < np.clip(fd, 0, 1)          # clones thin out toward the rim
    # color correction: scale each copy so the color of its source spot (seen over ~15 cm)
    # becomes the color expected at its new spot; finer texture is left alone
    src_cell = np.concatenate(src_cell)
    # brightness only: a per-channel gain tints dark splats pink or green
    gain = exp.mean(2).ravel()[dst_cell] / np.maximum(gcol.mean(2).ravel()[src_cell], 0.02)
    gain = np.repeat((1.0 + recolor * (np.clip(gain, 0.5, 2.0) - 1.0))[:, None], 3, 1)
    src, new, gain = src[keepc], new[keepc], gain[keepc].astype(np.float32)
    log(f"repair area {R.sum() * cell * cell:.1f} m2, {len(np.unique(owner))} patches ({unfilled} unfilled), "
        f"dropped {int(drop.sum()):,} (junk {int(junk.sum()):,}), copied {len(src):,}")
    return dict(drop=drop, junk=junk, src=src, new_pos=new, gain=gain, lo=lo, cell=cell, shape=(H, W),
                foot=foot, R0=R0, R=R, field=field, place=place, odd=odd, donor=donor, exp=exp, gcol=gcol)
