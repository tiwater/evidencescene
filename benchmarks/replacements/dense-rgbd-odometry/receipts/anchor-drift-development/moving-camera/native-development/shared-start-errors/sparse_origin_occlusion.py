"""Check earlier range returns against the other annotated rigid objects on the same sensor rays."""
import argparse
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import numpy as np
import yaml

from changed_dex_errors import DEV
from cache_dex_s0 import digest
from prepare import render, triangles
from replay_dex_observations import decode
from score_dex_pair import MODELS
from score_metric_challenges import catalog_inputs


def run(cache, out):
    results = []
    catalog = catalog_inputs()
    for record in json.loads((out / 'reference-check.json').read_bytes()):
        subject, session, camera, file = record['stream'].split('/')
        target = int(file.split('.')[0])
        folder, meta = catalog[subject, session, camera, target]
        shard = cache / folder / 'data' / subject / (session + '.tar')
        packet = next((cache / folder / 'inputs').glob('*' + record['archive_sha256'] + '.zip'))
        if digest(shard) != meta['action_sha256'] or digest(packet) != record['archive_sha256']:
            raise ValueError('different reference or public packet')
        rows = []
        with ZipFile(packet) as z, tarfile.open(shard) as annotations:
            ids = yaml.safe_load(annotations.extractfile('meta.yml'))['ycb_ids']
            k = np.array(json.loads(z.read('camera.json'))['intrinsics'])
            meshes, hashes = {}, {}
            for obj in ids:
                path = cache / 'material-motion-audit/models' / MODELS[obj-1] / 'textured_simple.obj'
                meshes[obj] = triangles(path)
                hashes[obj] = digest(path)
            if hashes[target] != record['model_sha256']:
                raise ValueError('different target mesh')
            for check in record['frames']:
                i = check['frame']
                mask = decode(z, f'seg/{i:06d}.png', -1) == target
                sensor = decode(z, f'depth/{i:06d}.png', -1)
                y, x = np.nonzero(mask & (sensor > 0))
                with np.load(io.BytesIO(annotations.extractfile(f'{camera}/labels_{i:06d}.npz').read()), allow_pickle=False) as labels:
                    poses = labels['pose_y']
                if not len(x) or not np.any(poses[ids.index(target)]):
                    rows.append(dict(frame=i))
                    continue
                front = np.full(len(x), np.inf)
                winner = np.zeros(len(x), int)
                for obj, pose in zip(ids, poses, strict=True):
                    if not pose.any():
                        continue
                    vertices, faces = meshes[obj]
                    # Restrict rasterization to the same integer pixel centers in a small crop.
                    left, top = x.min(), y.min()
                    local_k = k.copy()
                    local_k[:2, 2] -= [left, top]
                    surface = render(vertices @ pose[:, :3].T + pose[:, 3], faces, local_k,
                                     int(y.max()-top+1), int(x.max()-left+1))[y-top, x-left]
                    if obj == target:
                        target_depth = surface.copy()
                    nearer = surface < front
                    front[nearer], winner[nearer] = surface[nearer], obj
                measured = sensor[y, x].astype(float)
                if np.sum(measured + 10 < target_depth*1000) != check['too_near']:
                    raise ValueError('target-only ray residuals changed')
                occludes = front + .010 < target_depth
                agrees = abs(front*1000 - measured) <= 10
                rows.append(dict(frame=i, measured=len(x), modeled_foreground=int(occludes.sum()),
                                 explained_by_nearer_object=int((agrees & occludes).sum()),
                                 nearest_agreeing_ids={str(obj): int(np.sum((winner == obj) & occludes & agrees))
                                                       for obj in ids if np.any((winner == obj) & occludes & agrees)}))
        results.append(dict(stream=record['stream'], model_sha256=hashes, frames=rows))
    (out / 'scene-ray-check.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    run(parser.parse_args().cache, DEV / 'reachable-development/sparse-origin')
