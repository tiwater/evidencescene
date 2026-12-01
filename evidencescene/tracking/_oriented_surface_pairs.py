"""Propose rigid poses using measured point-pair distances, surface normals and appearance."""

from math import prod

import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from ._multiview_registration import first_surface_pixels, lift
from ._observed_surface_comparison import Surface, direction


class PairModel:
    def __init__(self, frame):
        self.ok = False
        self.search = None
        self.source_hash = frame.evidence_hash
        mask = np.uint8(frame.mask)
        depth = frame.depth_mm
        y, x = np.nonzero(
            (cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0) & (depth > 0)
        )
        if len(x) < 40:
            return
        lo, hi = np.percentile(depth[y, x], [25, 75])
        width = max(20, 2 * (hi - lo))
        good = (depth[y, x] > lo - width) & (depth[y, x] < hi + width)
        x, y = x[good], y[good]
        allp = lift(np.column_stack((x, y)), depth[y, x] * 0.001, frame.intrinsics)
        ids = first_surface_pixels(x, y, depth.shape[0])
        if len(ids) > 160:
            ids = ids[np.linspace(0, len(ids) - 1, 160, dtype=int)]
        if len(ids) < 16:
            return
        p = allp[ids]
        tree = cKDTree(allp)
        dist, nb = tree.query(p, k=min(21, len(allp)))
        part = allp[nb]
        xyz = part - part.mean(1)[:, None]
        vals, vec = np.linalg.eigh(xyz.transpose(0, 2, 1) @ xyz)
        n = vec[:, :, 0]
        n *= np.where((n * p).sum(1) < 0, 1.0, -1.0)[:, None]
        a, b = np.triu_indices(len(p), 1)
        a, b = np.r_[a, b], np.r_[b, a]
        dv = p[b] - p[a]
        l = np.linalg.norm(dv, axis=1)
        v = dv / np.maximum(l[:, None], 1e-9)
        t = n[a] - v * (n[a] * v).sum(1)[:, None]
        tn = np.linalg.norm(t, axis=1)
        valid = (l > 0.009) & (tn > 0.4)
        if valid.sum() < 20:
            return
        idx = np.flatnonzero(valid)
        idx = idx[:: max(1, len(idx) // 18000)]
        a, b, v, l, t, tn = (item[idx] for item in (a, b, v, l, t, tn))
        u = t / tn[:, None]
        self.frames = np.stack((v, u, np.cross(v, u)), axis=-1)
        self.origin = p[a]
        self.center = np.median(p, axis=0)
        gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)[y[ids], x[ids]].astype(
            float
        )

        def cos(x, y):
            return (x * y).sum(1)

        self.features = np.column_stack(
            (
                l / 0.004,
                cos(n[a], v) / 0.22,
                cos(n[b], v) / 0.22,
                cos(n[a], n[b]) / 0.22,
                (gray[a] - gray[b]) / 60,
            )
        )
        self.surface = Surface(frame)
        self.ok = self.surface.ready


def motion_vote_counts(cells):
    """Return first representatives and counts in lexicographic motion-cell order."""
    columns = np.ascontiguousarray(cells.T, dtype=np.int64)
    minima = columns.min(axis=1)
    widths = [
        int(high) - int(low) + 1 for high, low in zip(columns.max(axis=1), minima)
    ]
    # Mixed-radix integer order is exactly the tuple order. Large translation
    # ranges can exceed an integer, in which case retain the tuple comparison.
    if prod(widths) > np.iinfo(np.int64).max:
        _, first, counts = np.unique(cells, axis=0, return_index=True, return_counts=True)
        return first, counts
    code = columns[0] - minima[0]
    for axis, width in enumerate(widths[1:], 1):
        code *= width
        code += columns[axis] - minima[axis]
    _, first, counts = np.unique(code, return_index=True, return_counts=True)
    return first, counts


def propose(a, b):
    if not (a.ok and b.ok):
        return None
    if a.search is None:
        from ._pair_feature_search import PairFeatureSearch
        a.search = PairFeatureSearch(a.features)
    ids = np.arange(len(b.features))
    ids = ids[:: max(1, len(ids) // 3500)]
    ii = a.search.query(b.features[ids], 1.35)
    keep = ii >= 0
    bi = np.repeat(ids[:, None], 3, axis=1)[keep]
    ai = ii[keep]
    if len(ai) < 16:
        return None
    R = b.frames[bi] @ a.frames[ai].transpose(0, 2, 1)
    t = b.origin[bi] - (R @ a.origin[ai, :, None])[:, :, 0]
    q = Rotation.from_matrix(R).as_quat(canonical=True)
    pivot = R @ a.center + t
    # Merge repeated votes, choosing one representative of each motion cell.
    key = np.rint(np.column_stack((q / 0.085, (pivot - b.center) / 0.008))).astype(int)
    ix, cnt = motion_vote_counts(key)
    choose = np.argsort(-cnt, kind="stable")[:750]
    idx = ix[choose]
    P = np.broadcast_to(np.eye(4), (len(idx), 4, 4)).copy()
    P[:, :3, :3] = R[idx]
    P[:, :3, 3] = t[idx]

    def energy(Q, held):
        f, g = (
            direction(a.surface, b.surface, Q, held),
            direction(b.surface, a.surface, np.linalg.inv(Q), held),
        )
        seen, free, co, photo = np.moveaxis(np.stack((f, g), axis=1), -1, 0)
        return (free / np.maximum(seen, 0.1) - 0.65 * co - 1.2 * photo).sum(1)

    e = np.concatenate([energy(P[i : i + 128], False) for i in range(0, len(P), 128)])
    best = np.argsort(e)[:24]
    f = energy(P[best], True)
    order = np.argsort(e[best] + f)
    return P[best[order]]
