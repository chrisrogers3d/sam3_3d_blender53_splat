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


def cleanup(pos, lab, conf, seen, need, segments, voxel, fill_iters=2, fill_share=0.5, smooth=0.7,
            min_island=0.05, progress=None, alt=None):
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
               for li, s in enumerate(segments) if s.get("box") is not None}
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
                if a == b:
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


def split_instances(pos, lab, n_labels, voxel, min_piece=0.02, progress=None):
    """Instance id per splat: connected pieces of each label on a (finer) voxel grid, largest
    first. Pieces smaller than min_piece x the label's largest piece join the instance with
    the nearest centroid. Returns (inst int32, pieces per label)."""
    inst = np.full(len(lab), -1, np.int32)
    pieces = []
    for li in range(n_labels):
        pts = np.nonzero(lab == li)[0]
        if not len(pts):
            pieces.append(0)
            continue
        if progress:
            progress(f"Instances: label {li}")
        g = Grid(pos[pts], voxel)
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


def _counts(lab, n):
    return [int((lab == i).sum()) for i in range(n)] + [int((lab < 0).sum())]


def auto_voxel(pos, frac=0.01):
    """Voxel size as a fraction of the robust crop size."""
    lo, hi = np.percentile(pos, 1, 0), np.percentile(pos, 99, 0)
    return float(max((hi - lo).max(), 1e-6) * frac)
