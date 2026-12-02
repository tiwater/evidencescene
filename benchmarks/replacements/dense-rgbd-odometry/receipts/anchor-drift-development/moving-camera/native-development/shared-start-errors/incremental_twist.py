"""Measure observable short-interval twist from RGB corners with range at both ends."""
import argparse
from collections import deque
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from cache_dex_s0 import digest
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs

LAGS = (1, 2, 4, 8)
AXES = HERE / "measured-first-axis"


def wrap(degrees):
    return (degrees + 180) % 360 - 180


@dataclass
class View:
    index: int
    gray: np.ndarray
    depth: np.ndarray
    mask: np.ndarray
    corners: np.ndarray
    pose: np.ndarray


def lift(pixels, depth, k_inv, pose):
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ k_inv.T
    camera = rays * (depth[:, None] * .001)
    return np.linalg.solve(pose[:3, :3], (camera - pose[:3, 3]).T).T


def estimate(source, target, k_inv, axis, center, radius):
    row = dict(source=source.index, target=target.index)
    if source.pose is None or target.pose is None or source.corners is None:
        return row
    start = source.corners
    end, seen, _ = cv2.calcOpticalFlowPyrLK(source.gray, target.gray, start, None)
    back, seen_back, _ = cv2.calcOpticalFlowPyrLK(target.gray, source.gray, end, None)
    p, q = start[:, 0], end[:, 0]
    good = seen[:, 0].astype(bool) & seen_back[:, 0].astype(bool)
    good &= np.linalg.norm(back[:, 0] - p, axis=1) <= 1.
    x, y = np.rint(q).astype(int).T
    h, w = target.gray.shape
    good &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w-1), y.clip(0, h-1)
    px, py = np.rint(p).astype(int).T
    good &= target.mask[y, x] & (target.depth[y, x] > 0) & (source.depth[py, px] > 0)
    row['range_matches'] = int(good.sum())
    if good.sum() < 8:
        return row
    a = lift(p[good], source.depth[py[good], px[good]], k_inv, source.pose) - center
    b = lift(q[good], target.depth[y[good], x[good]], k_inv, target.pose) - center
    ha, hb = a @ axis, b @ axis
    a -= np.outer(ha, axis)
    b -= np.outer(hb, axis)
    keep = (abs(ha-hb) <= .008) & (abs(np.linalg.norm(a, axis=1)-radius) <= .008)
    keep &= abs(np.linalg.norm(b, axis=1)-radius) <= .008
    angle = np.arctan2(np.cross(a, b) @ axis, np.einsum('ij,ij->i', a, b))
    fold = (px[good]//7 + 2*(py[good]//7)) % 4 < 2
    row['fold_counts'] = [int(np.count_nonzero(keep & part)) for part in (fold, ~fold)]
    if min(row['fold_counts']) < 4:
        return row
    means = [np.exp(1j * angle[keep & part]).mean() for part in (fold, ~fold)]
    degrees = np.angle(means, deg=True)
    row.update(concentrations=np.abs(means).tolist(), means_deg=degrees.tolist())
    if min(row['concentrations']) >= .9 and abs(wrap(degrees[0]-degrees[1])) <= 5:
        row['increment_deg'] = float(np.angle(sum(m/abs(m) for m in means), deg=True))
    return row


def observe(packet, raw, model):
    if digest(packet) != raw['archive_sha256']:
        raise ValueError('changed sensor packet')
    initial = np.asarray(raw['poses'][0])
    axis = np.linalg.solve(initial[:3, :3], model['axis'])
    axis /= np.linalg.norm(axis)
    center = np.linalg.solve(initial, np.r_[model['center'], 1.])[:3]
    edges = []
    history = deque(maxlen=max(LAGS))
    with ZipFile(packet) as z:
        k = np.asarray(json.loads(z.read('camera.json'))['intrinsics'], dtype=float)
        k_inv = np.linalg.inv(k)
        decoded = hashlib.sha256(k.tobytes())
        for idx, pose in enumerate(raw['poses']):
            stamp = f'{idx:06d}'
            rgb = cv2.cvtColor(decode(z, f'rgb/{stamp}.jpg', 1), cv2.COLOR_BGR2RGB)
            depth = decode(z, f'depth/{stamp}.png', -1)
            mask = decode(z, f'seg/{stamp}.png', -1) == raw['target']
            frame = hashlib.sha256(stamp.encode())
            for grid in (rgb, depth, mask):
                frame.update(grid)
            decoded.update(frame.digest())
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            inside = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            corners = cv2.goodFeaturesToTrack(gray, 256, .01, 3, mask=inside)
            current = View(idx, gray, depth, mask, corners, None if pose is None else np.asarray(pose))
            for lag in LAGS:
                if len(history) >= lag:
                    edges.append(estimate(history[-lag], current, k_inv, axis, center, model['radius']))
            history.append(current)
        if decoded.hexdigest() != raw['decoded_inputs_sha256']:
            raise ValueError('different decoded observations')
    return edges


def capture(cache):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    catalog = catalog_inputs()
    base = HERE.parents[2] / 'reciprocal-fresh/reachable-sdk'
    axes = json.loads((AXES / 'public.json').read_bytes())
    records = []
    with tarfile.open(base / 'trajectories.tar.gz') as archive:
        for spec in axes:
            name = spec['stream']
            blob = archive.extractfile('trial/opened/' + name).read()
            if hashlib.sha256(blob).hexdigest() != spec['trajectory_sha256']:
                raise ValueError('changed frozen trajectory')
            raw = json.loads(gzip.decompress(blob))
            edges = []
            if spec['sensor']['accepted']:
                subject, session, camera, filename = name.split('/')
                folder, _ = catalog[subject, session, camera, int(filename.split('.')[0])]
                packet = next((cache / folder / 'inputs').glob('*' + raw['archive_sha256'] + '.zip'))
                edges = observe(packet, raw, spec['sensor']['models'][0])
            records.append(dict(stream=name, trajectory_sha256=spec['trajectory_sha256'], edges=edges))
    if len({r['stream'] for r in records}) != 48:
        raise ValueError('incomplete panel')
    return records


def summarize(rows):
    result = dict(eligible=len(rows))
    votes = [(truth, measured) for truth, measured in rows if measured is not None]
    result['measured'] = len(votes)
    if votes:
        true, measured = np.array(votes).T
        err = np.abs(wrap(measured - true))
        result.update(mean_absolute_error_deg=float(err.mean()), zero_mean_absolute_error_deg=float(abs(true).mean()),
                      improved=int(np.sum(err < abs(true))), worsened=int(np.sum(err > abs(true))))
    return result


def score(records):
    references = json.loads((AXES / 'twist-scores.json').read_bytes())
    groups = {lag: [] for lag in LAGS}
    for rec, ref in zip(records, references, strict=True):
        if (rec['stream'], rec['trajectory_sha256']) != (ref['stream'], ref['trajectory_sha256']):
            raise ValueError('wrong angle reference')
        if 'angles' not in ref:
            if rec['edges']:
                raise ValueError('ineligible stream supplied edges')
            continue
        truth = {0: 0., **{i: a for i, a in ref['angles']}}
        for edge in rec['edges']:
            i, j = edge['source'], edge['target']
            if i in truth and j in truth:
                groups[j-i].append((wrap(truth[j]-truth[i]), edge.get('increment_deg')))
    return {lag: {cut: summarize([(t, m) for t, m in rows if abs(t) >= cut]) for cut in (0, 5, 15)}
            for lag, rows in groups.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['capture', 'score'])
    parser.add_argument('cache', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / 'edges.json.gz'
    if args.action == 'capture':
        raw_path.write_bytes(gzip.compress(json.dumps(capture(args.cache), allow_nan=False).encode(), mtime=0))
    else:
        results = score(json.loads(gzip.decompress(raw_path.read_bytes())))
        (args.output / 'scores.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
