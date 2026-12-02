"""Measure how much error survives an ideal prior source pose in each fitted two-ended motion."""
from changed_dex_errors import scoring_data, polar_so3
from score_metric_challenges import HERE, catalog_inputs
from cache_dex_s0 import digest
import argparse
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np


def error(estimate, ideal, points):
    offsets = (estimate[:3,:3] - ideal[:3,:3]) @ points.T + (estimate[:3,3] - ideal[:3,3])[:,None]
    cosine = (np.trace(estimate[:3,:3].T @ ideal[:3,:3])-1)/2
    return dict(add_mm=float(1000*np.linalg.norm(offsets,axis=0).mean()),
                angle_deg=float(np.degrees(np.arccos(np.clip(cosine,-1,1)))))


def run(cache):
    out = HERE/'two-ended-range-grasped'
    catalog = catalog_inputs()
    archived = out/'trajectories.tar.gz'
    scores = json.loads((out/'scores.json').read_bytes())
    rows, meshes = [], {}
    with tarfile.open(archived) as packets:
        for spec in scores['rows']:
            name = spec['stream']
            blob = packets.extractfile(name).read()
            import hashlib
            if hashlib.sha256(blob).hexdigest() != spec['sha256']:
                raise ValueError('changed fitted source')
            public = json.loads(gzip.decompress(blob))
            fit_frames = [f for f in public['checks'] if f['fitted_sources']]
            if not fit_frames:
                continue
            subject, session, camera, file = name.split('/')
            key = subject, session, camera, int(file.split('.')[0])
            folder, meta = catalog[key]
            truth, mesh = scoring_data(cache, folder, *key, len(public['poses']), meta, meshes)
            first = polar_so3(public['poses'][0])
            # Convert the reference mesh points to SDK gauge once.
            gauge = np.linalg.solve(first, truth[0])
            points = mesh @ gauge[:3,:3].T + gauge[:3,3]
            checks = {c['frame']:c for c in spec['changed']}
            for f in fit_frames:
                i = f['frame']
                for e in f['edges']:
                    if 'relative' not in e:
                        continue
                    j = e['source']
                    if truth[j] is None or truth[i] is None:
                        continue
                    ideal = truth[i] @ np.linalg.inv(gauge)
                    correct_source = truth[j] @ np.linalg.inv(gauge)
                    motion = np.array(e['relative'])
                    ordinary = polar_so3(motion @ e['source_pose'])
                    corrected = polar_so3(motion @ correct_source)
                    issued = f.get('witnesses', [])[:1] == [j]
                    actual = error(ordinary, ideal, points)
                    if issued and abs(actual['add_mm'] - checks[i]['sdk']['add_mm']) > .001:
                        raise ValueError('wrong frame-zero gauge')
                    rows.append(dict(stream=name, frame=i, source=j, selected=issued, actual=actual,
                                     true_source=error(corrected, ideal, points)))
    (out/'source-error.json').write_text(json.dumps(dict(trajectory_sha256=digest(archived), edges=rows),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    run(p.parse_args().cache)
