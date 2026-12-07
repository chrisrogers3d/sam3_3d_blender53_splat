"""Spatial cleanup of per-splat labels on a sparse voxel grid (numpy only, no bpy).

After the multi-view vote every splat is one of:
  labelled   - voted into a segment
  background - seen in enough prompted views and rejected by all of them (lab -1)
  unknown    - seen in too few views to judge (interior, occluded, back side)

Cleanup steps:
  1. fill:    unknown splats take the majority label of their voxel neighbourhood
              (grows labels into hidden interiors, one voxel per iteration)
  2. smooth:  a splat whose neighbourhood is strongly another class flips to it
              (removes speckle on the wall, fills mask misses on the figure)
  3. islands: per segment, connected pieces of voxels. Point segments keep the pieces
              holding their clicks; text segments drop pieces much smaller than the largest
  4. instances: each kept piece gets an instance id (per segment, largest first)
"""
import numpy as np

_OFFS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                  if (i, j, k) != (0, 0, 0)], np.int64)


class Grid:
    """Sparse voxel grid. inv: point -> voxel, nb: (V, 26) neighbour voxel or -1."""

    def __init__(self, pos, voxel):
        q = np.floor((pos - pos.min(0)) / voxel).astype(np.int64) + 1
        d = q.max(0) + 2
        self._d = d
        key = (q[:, 0] * d[1] + q[:, 1]) * d[2] + q[:, 2]
        self.keys, self.inv = np.unique(key, return_inverse=True)
        self.inv = self.inv.astype(np.int64).reshape(-1)
        V = len(self.keys)
        self.n_vox = V
        nb = np.full((V, len(_OFFS)), -1, np.int64)
        for o, (a, b, c) in enumerate(_OFFS):
            nk = self.keys + (a * d[1] + b) * d[2] + c
            idx = np.searchsorted(self.keys, nk)
            idx_c = np.minimum(idx, V - 1)
            hit = self.keys[idx_c] == nk
            nb[hit, o] = idx_c[hit]
        self.nb = nb

    def box_sum(self, x):
        """x (..., V) -> sum over each voxel and its 26 neighbours."""
        out = x.copy()
        xp = np.concatenate([x, np.zeros(x.shape[:-1] + (1,), x.dtype)], -1)   # index -1 -> 0
        for o in range(self.nb.shape[1]):
            out += xp[..., self.nb[:, o]]
        return out

    def geodesic(self, occ, seeds, max_iter=2000):
        """Voxel steps from the seed voxels to every occupied voxel through occupied ones
        (26-neighbour). inf where unreachable."""
        V = self.n_vox
        d = np.full(V + 1, np.inf, np.float32)          # slot V = missing neighbour
        seeds = np.asarray(seeds, np.int64)
        occ = occ.copy()
        occ[seeds] = True
        d[seeds] = 0
        nb = np.where(self.nb >= 0, self.nb, V)
        for _ in range(max_iter):
            nd = np.minimum(d[:V], d[nb].min(1) + 1)
            nd[~occ] = np.inf
            if np.array_equal(nd, d[:V]):
                break
            d[:V] = nd
        return d[:V]

    def components(self, occ):
        """Connected components (26-neighbour) of occupied voxels. Returns comp id per voxel
        (-1 where not occupied), ids are compact 0..k-1."""
        V = self.n_vox
        big = np.int64(V)
        comp = np.where(occ, np.arange(V), big)
        nb = self.nb
        nb_occ = (nb >= 0) & occ[np.maximum(nb, 0)] & occ[:, None]
        nbi = np.where(nb_occ, nb, np.arange(V)[:, None])
        while True:
            new = np.minimum(comp, comp[nbi].min(1))
            new = np.where(occ, new, big)
            # pointer jumping: follow labels to their roots
            for _ in range(4):
                nn = np.where(occ, new[np.minimum(new, V - 1)], big)
                nn = np.minimum(nn, new)
                if np.array_equal(nn, new):
                    break
                new = nn
            if np.array_equal(new, comp):
                break
            comp = new
        out = np.full(V, -1, np.int64)
        u, c = np.unique(comp[occ], return_inverse=True)
        out[occ] = c.reshape(-1)
        return out


def object_extent(pos, coarse=0.02, min_piece=0.1):
    """Typical size of one object of a segment: the largest dimension (1st..99th percentile) of
    its connected pieces, median weighted by splat count. One piece -> the segment's own size;
    a text segment holding many separate objects -> the size of a typical one."""
    if len(pos) < 50:
        return float(max((pos.max(0) - pos.min(0)).max(), 1e-6)) if len(pos) else 1e-6
    ext = float(max((np.percentile(pos, 99, 0) - np.percentile(pos, 1, 0)).max(), 1e-6))
    g = Grid(pos, max(ext * coarse, density_voxel(pos, 2.0)))
    comp = g.components(np.ones(g.n_vox, bool))[g.inv]
    size = np.bincount(comp)
    big = np.nonzero(size >= max(50, min_piece * size.max()))[0]
    if len(big) <= 1:
        return ext
    exts = []
    for c in big:
        q = pos[comp == c]
        exts.append(float((np.percentile(q, 99, 0) - np.percentile(q, 1, 0)).max()))
    exts, w = np.array(exts), size[big].astype(np.float64)
    o = np.argsort(exts)
    cw = np.cumsum(w[o])
    return float(max(exts[o][np.searchsorted(cw, 0.5 * cw[-1])], 1e-6))


def _per_voxel(pos, voxel):
    """Mean splats per occupied voxel."""
    q = np.floor((pos - pos.min(0)) / voxel).astype(np.int64)
    d = q.max(0) + 1
    return len(pos) / len(np.unique((q[:, 0] * d[1] + q[:, 1]) * d[2] + q[:, 2]))


def density_voxel(pos, target, iters=6):
    """Voxel size at which occupied voxels hold about `target` splats on average: a measure of
    the splat spacing that needs no reference to the scene or crop size."""
    if len(pos) < 4:
        return 1e-6
    v = float(max((np.percentile(pos, 99, 0) - np.percentile(pos, 1, 0)).max(), 1e-6)) * 0.01
    for _ in range(iters):
        k = _per_voxel(pos, v)
        if abs(k - target) < 0.1 * target:
            break
        v *= float(np.clip(np.sqrt(target / k), 0.4, 2.5))      # splats lie on surfaces: count ~ v^2
    return v


def segment_voxel(pos, frac, cap=60.0, floor=2.0):
    """Cleanup voxel of one segment: frac x the size of its typical object, but no coarser than
    the voxel holding `cap` splats (touching objects make the size estimate too big) and no
    finer than the voxel holding `floor` splats (sparse captures)."""
    return max(min(frac * object_extent(pos), density_voxel(pos, cap)), density_voxel(pos, floor))


def cleanup(pos, lab, conf, seen, need, segments, voxel, fill_iters=2, fill_share=0.5, smooth=0.7,
            min_island=0.05, progress=None, alt=None, seg_frac=None):
    """Spatial cleanup, see _cleanup. With seg_frac set, every segment is cleaned on its own grid
    whose voxel comes from that segment's own size and splat spacing (segment_voxel), so the
    result does not depend on how much of the scene the crop covers. `voxel` is then unused.
    stats["voxel"] lists the voxel size used per segment."""
    if seg_frac is None:
        out = _cleanup(pos, lab, conf, seen, need, segments, voxel, fill_iters, fill_share, smooth,
                       min_island, progress, alt)
        out[2]["voxel"] = [float(voxel)] * len(segments)
        return out
    n_lab = len(segments)
    lab = lab.astype(np.int16).copy()
    inst = np.full(len(lab), -1, np.int32)
    stats = {"before": _counts(lab, n_lab), "filled": 0, "flipped": 0, "bounded": 0, "moved": 0,
             "dropped": 0, "pieces": {}, "voxels": 0, "voxel": []}
    for li, sg in enumerate(segments):
        pts = np.nonzero(lab == li)[0]
        if sg.get("box") is not None and len(pts):
            pts = pts[np.all((pos[pts] >= sg["box"][0]) & (pos[pts] <= sg["box"][1]), axis=1)]
        if not len(pts):
            stats["pieces"][li] = 0
            stats["voxel"].append(0.0)
            continue
        vx = segment_voxel(pos[pts], seg_frac)
        stats["voxel"].append(float(vx))
        pad = (fill_iters + 2) * vx
        sel = np.nonzero(np.all((pos >= pos[pts].min(0) - pad) & (pos <= pos[pts].max(0) + pad), axis=1))[0]
        remap = np.full(len(lab), -1, np.int64)
        remap[sel] = np.arange(len(sel))
        sub = [dict(s, pos_idx=[int(remap[i]) for i in s.get("pos_idx", []) if 0 <= i < len(lab) and remap[i] >= 0])
               for s in segments]
        l2, i2, st = _cleanup(pos[sel], lab[sel], conf[sel], seen[sel], need, sub, vx, fill_iters,
                              fill_share, smooth, min_island, progress,
                              None if alt is None else alt[sel], focus=li)
        lab[sel] = l2
        inst[sel] = np.where(l2 == li, i2, inst[sel])
        for k in ("filled", "flipped", "bounded", "moved", "dropped", "voxels"):
            stats[k] += st[k]
        stats["pieces"][li] = st["pieces"].get(li, 0)
    inst[lab < 0] = -1
    stats["after"] = _counts(lab, n_lab)
    return lab, inst, stats


def _cleanup(pos, lab, conf, seen, need, segments, voxel, fill_iters=2, fill_share=0.5, smooth=0.7,
             min_island=0.05, progress=None, alt=None, focus=None):
    """pos (n,3), lab (n,) int (-1 none), conf (n,) best vote fraction, seen (n,) views each
    splat was visible in (max over labels), need: views needed to call a splat background.
    A splat that was seen but never masked also counts as background.
    fill_share: labelled share of the whole neighbourhood (unknown splats included) a splat
    needs before it is filled.
    segments: list of dict(mode 'TEXT'|'POINTS', pos_idx [point indices of positive clicks],
              box (lo, hi) optional world bound: the segment cannot hold splats outside it).
    alt (n,): runner-up label of contested splats (-1 = none). Contested splats between two
              clicked segments go to the one whose clicks are nearer through labelled voxels.
    smooth: neighbourhood share another class needs before a judged splat flips (0 = off).
    min_island: text segments drop pieces smaller than this fraction of their largest piece.
    focus: only make changes that involve this label (splats joining or leaving it); the other
           labels are context. Used when each segment is cleaned on its own grid.
    Returns (lab, inst, stats)."""
    def tick(msg):
        if progress:
            progress(msg)

    n_lab = len(segments)
    lab = lab.astype(np.int64).copy()
    stats = {"before": _counts(lab, n_lab)}
    tick("Cleanup: voxel grid")
    g = Grid(pos, voxel)
    inv = g.inv
    outside = {li: ~np.all((pos >= s["box"][0]) & (pos <= s["box"][1]), axis=1)
               for li, s in enumerate(segments) if s.get("box") is not None and focus in (None, li)}
    bounded = 0
    for li, out in outside.items():
        m = (lab == li) & out
        bounded += int(m.sum())
        lab[m] = -1
    unknown = (lab < 0) & (seen < need) & ((seen == 0) | (conf > 0))

    def enforce():
        """labels that crept outside their click box become background"""
        k = 0
        for li, out in outside.items():
            m = (lab == li) & out
            lab[m] = -1
            unknown[m] = False
            k += int(m.sum())
        return k
    # class rows: 0 = background, 1..L = labels
    R = n_lab + 1

    def tally():
        """(R + 1, V) neighbourhood counts; last row = unknown splats."""
        cls = np.where(lab >= 0, lab + 1, np.where(unknown, R, 0))
        C = np.zeros((R + 1, g.n_vox), np.float32)
        np.add.at(C, (cls, inv), 1.0)
        return g.box_sum(C)

    # 1. fill unknown splats from neighbours (repeat to reach deeper interior)
    filled = 0
    for it in range(fill_iters):
        tick(f"Cleanup: fill {it + 1}/{fill_iters}")
        N = tally()
        tot = N.sum(0)                       # all splats, unknown included
        best = N[:R].argmax(0)
        share = N[:R].max(0) / np.maximum(tot, 1)
        u = np.nonzero(unknown)[0]
        bv = best[inv[u]]
        ok = (tot[inv[u]] >= 3) & (share[inv[u]] >= fill_share) & (bv > 0)
        if focus is not None:
            ok &= bv == focus + 1
        if not ok.any():
            break
        lab[u[ok]] = bv[ok] - 1
        unknown[u[ok]] = False
        filled += int(ok.sum()) - enforce()
    stats["filled"] = filled

    # 2. majority smoothing of judged splats
    flipped = 0
    if smooth > 0:
        tick("Cleanup: smoothing")
        N = tally()[:R]                      # judged splats only
        tot = N.sum(0)
        best = N.argmax(0)
        share = N.max(0) / np.maximum(tot, 1)
        j = np.nonzero(~unknown)[0]
        cur = lab[j] + 1
        bv = best[inv[j]]
        ok = (bv != cur) & (share[inv[j]] >= smooth) & (tot[inv[j]] >= 8)
        if focus is not None:
            ok &= (bv == focus + 1) | (cur == focus + 1)
        lab[j[ok]] = bv[ok] - 1
        flipped = int(ok.sum())
        bounded += enforce()
    stats["flipped"] = flipped
    stats["bounded"] = bounded

    # contested splats between clicked segments: nearest clicks through labelled voxels win
    moved = 0
    if alt is not None and (alt >= 0).any():
        tick("Cleanup: contested splats")
        occ = np.zeros(g.n_vox, bool)
        occ[inv[lab >= 0]] = True
        dist = {}
        for li, sg in enumerate(segments):
            seeds = [i for i in sg.get("pos_idx", []) if 0 <= i < len(lab)]
            if sg.get("mode") == "POINTS" and seeds:
                dist[li] = g.geodesic(occ, inv[np.array(seeds)])
        con = np.nonzero((alt >= 0) & (lab >= 0) & (alt != lab))[0]
        for a in dist:
            for b in dist:
                if a == b or (focus is not None and focus not in (a, b)):
                    continue
                m = con[(lab[con] == a) & (alt[con] == b)]
                if b in outside:
                    m = m[~outside[b][m]]
                sw = m[dist[b][inv[m]] + 1 < dist[a][inv[m]]]
                lab[sw] = b
                moved += len(sw)
    stats["moved"] = moved

    # 3 + 4. islands and instances per segment
    inst = np.full(len(lab), -1, np.int64)
    dropped = 0
    pieces = {}
    for li, s in enumerate(segments):
        if focus is not None and li != focus:
            continue
        tick(f"Cleanup: islands {s.get('name', li)}")
        pts = np.nonzero(lab == li)[0]
        if not len(pts):
            pieces[li] = 0
            continue
        occ = np.zeros(g.n_vox, bool)
        occ[inv[pts]] = True
        comp = g.components(occ)
        pc = comp[inv[pts]]
        size = np.bincount(pc)
        order = np.argsort(-size)
        if s.get("mode") == "POINTS":
            seeds = [i for i in s.get("pos_idx", []) if 0 <= i < len(lab)]
            sc = {int(comp[inv[i]]) for i in seeds if comp[inv[i]] >= 0}
            keep = np.zeros(len(size), bool)
            if sc:
                keep[list(sc)] = True
            else:
                keep[order[0]] = True
        else:
            keep = size >= min_island * size.max()
        rank = np.full(len(size), -1, np.int64)
        kept = [c for c in order if keep[c]]
        rank[kept] = np.arange(len(kept))
        drop = ~keep[pc]
        lab[pts[drop]] = -1
        dropped += int(drop.sum())
        inst[pts[~drop]] = rank[pc[~drop]]
        pieces[li] = len(kept)
    stats["dropped"] = dropped
    stats["pieces"] = pieces
    stats["voxels"] = int(g.n_vox)
    stats["after"] = _counts(lab, n_lab)
    return lab.astype(np.int16), inst.astype(np.int32), stats


def split_instances(pos, lab, n_labels, voxel, min_piece=0.02, progress=None, density=None):
    """Instance id per splat: connected pieces of each label on a (finer) voxel grid, largest
    first. Pieces smaller than min_piece x the label's largest piece join the instance with
    the nearest centroid. With density set, each label's voxel is the size holding that many
    splats on average (density_voxel), i.e. a multiple of its own splat spacing, and `voxel` is
    unused. Returns (inst int32, pieces per label)."""
    inst = np.full(len(lab), -1, np.int32)
    pieces = []
    for li in range(n_labels):
        pts = np.nonzero(lab == li)[0]
        if not len(pts):
            pieces.append(0)
            continue
        if progress:
            progress(f"Instances: label {li}")
        vx = voxel if density is None else density_voxel(pos[pts], density)
        g = Grid(pos[pts], vx)
        comp = g.components(np.ones(g.n_vox, bool))[g.inv]
        size = np.bincount(comp)
        order = np.argsort(-size)
        rank = np.full(len(size), -1, np.int64)
        big = [c for c in order if size[c] >= min_piece * size.max()]
        rank[big] = np.arange(len(big))
        cen = np.zeros((len(size), 3))
        for ax in range(3):
            cen[:, ax] = np.bincount(comp, pos[pts, ax], len(size)) / np.maximum(size, 1)
        small = np.nonzero(rank < 0)[0]
        if len(small):
            d = ((cen[small, None, :] - cen[None, big, :]) ** 2).sum(-1)
            rank[small] = rank[np.array(big)[d.argmin(1)]]
        inst[pts] = rank[comp]
        pieces.append(len(big))
    return inst, pieces


def _box3(c):
    """Dense 3D array -> sum over each cell and its 26 neighbours."""
    d = c.shape
    p = np.pad(c, 1)
    out = np.zeros_like(c)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                out += p[i:i + d[0], j:j + d[1], k:k + d[2]]
    return out


def _ray_hits(occ):
    """Dense bool grid -> per cell, in how many of the 26 grid directions a ray from that cell
    meets an occupied cell (int8, 0..26). One sweep per direction."""
    hits = np.zeros(occ.shape, np.int8)
    for d in _OFFS:
        a = int(np.nonzero(d)[0][0])
        o = np.moveaxis(occ, a, 0)
        b, c = [int(d[i]) for i in range(3) if i != a]
        n, J, K = o.shape
        h = np.zeros_like(o)
        step = int(d[a])
        for i in (range(n - 2, -1, -1) if step > 0 else range(1, n)):
            p = np.pad(o[i + step] | h[i + step], 1)
            h[i] = p[1 + b:1 + b + J, 1 + c:1 + c + K]
        hits += np.moveaxis(h, 0, a)
    return hits


def strays(pos, lab, faint, want, voxels, judged=None, share=0.5, min_count=3, occ_share=0.25,
           enclose=0.8, max_cells=3e7, progress=None):
    """Optional last step: a segment picks up splats the vote and cleanup could not reach.
    It only adds splats to the wanted segments, it never removes any.

    pos (n,3) every splat of the object; lab (n,) label after cleanup (-1 none);
    faint (n,) bool: splats left out of segmentation for low opacity (never judged);
    want: label ids with the option on; voxels: {label: voxel size};
    judged (n,) bool: splats seen in enough views and rejected, never taken as enclosed.

    1. faint:    a faint splat joins the segment when the judged splats in its voxel
                 neighbourhood are mostly that segment (at least min_count, share of all judged).
    2. enclosed: an unlabelled splat joins when rays from it meet segment voxels in at least
                 `enclose` of the 26 grid directions, e.g. the inside of a cab that is open
                 underneath. A voxel counts as segment when it holds at least occ_share x the
                 median count of the segment's voxels, so a few mislabelled splats under the
                 ground do not close the volume from below. Run twice: splats taken in the
                 first round help enclose the next.
    Returns (lab int32, kind int8: 0 no, 1 faint, 2 enclosed, stats {label: (faint, enclosed)})."""
    lab = lab.astype(np.int32).copy()
    kind = np.zeros(len(lab), np.int8)
    stats = {}
    for li in want:
        seg = lab == li
        stats[li] = (0, 0)
        if seg.sum() < 50:
            continue
        if progress:
            progress(f"Strays: label {li}")
        vx = float(voxels[li])
        ext = pos[seg].max(0) - pos[seg].min(0)
        while np.prod(np.ceil(ext / vx) + 5) > max_cells:
            vx *= 1.26
        lo = pos[seg].min(0) - 2 * vx
        hi = pos[seg].max(0) + 2 * vx
        near = np.nonzero(np.all((pos >= lo) & (pos < hi), axis=1))[0]
        dims = np.ceil((hi - lo) / vx).astype(np.int64) + 1
        q = np.floor((pos[near] - lo) / vx).astype(np.int64)
        flat = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
        ln, fn = lab[near], faint[near]
        size = int(np.prod(dims))
        S = np.bincount(flat[ln == li], minlength=size).astype(np.float32).reshape(dims)
        O = np.bincount(flat[(ln != li) & ~fn], minlength=size).astype(np.float32).reshape(dims)
        Sb, Ob = _box3(S).ravel()[flat], _box3(O).ravel()[flat]
        take1 = fn & (ln < 0) & (Sb >= min_count) & (Sb >= share * (Sb + Ob))
        cand = (ln < 0) & ~take1
        if judged is not None:
            cand &= ~judged[near]
        need_hits = int(np.ceil(enclose * 26 - 1e-6))
        take2 = np.zeros(len(near), bool)
        for _ in range(2):
            S2 = S + np.bincount(flat[take1 | take2], minlength=size).reshape(dims)
            occ = S2 >= max(2.0, occ_share * float(np.median(S2[S2 > 0])))
            new = cand & ~take2 & (_ray_hits(occ).ravel()[flat] >= need_hits)
            if not new.any():
                break
            take2 |= new
        lab[near[take1 | take2]] = li
        kind[near[take1]] = 1
        kind[near[take2]] = 2
        stats[li] = (int(take1.sum()), int(take2.sum()))
    return lab, kind, stats


def _counts(lab, n):
    return [int((lab == i).sum()) for i in range(n)] + [int((lab < 0).sum())]


def auto_voxel(pos, frac=0.01):
    """Voxel size as a fraction of the robust crop size."""
    lo, hi = np.percentile(pos, 1, 0), np.percentile(pos, 99, 0)
    return float(max((hi - lo).max(), 1e-6) * frac)
