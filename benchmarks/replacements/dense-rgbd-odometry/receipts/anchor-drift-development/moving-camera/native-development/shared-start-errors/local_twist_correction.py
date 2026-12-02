"""Validate a causal four-frame twist with shorter and longer motion witnesses."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.spatial.transform import Rotation

from changed_dex_errors import dex_frames, polar_so3, scoring_data
from incremental_twist import AXES, wrap
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score, publication_comparison

OBSERVATIONS = HERE / 'incremental-twist/edges.json.gz'
BASE = HERE.parents[2] / 'reciprocal-fresh/reachable-sdk'


def decisions():
    rows = json.loads(gzip.decompress(OBSERVATIONS.read_bytes()))
    for row in rows:
        votes = {(e['source'], e['target']): e['increment_deg'] for e in row.pop('edges') if 'increment_deg' in e}
        accepted = []
        for (start, end), direct in votes.items():
            if end - start != 4 or abs(direct) < 5:
                continue
            first = votes.get((start, end-2))
            second = votes.get((end-2, end))
            longer = votes.get((end-8, end))
            if None in (first, second, longer):
                continue
            if abs(wrap(first + second - direct)) <= 3 and longer * direct > 0 and abs(longer) >= abs(direct)-3:
                accepted.append(dict(frame=end, correction_deg=direct, first_deg=first, second_deg=second, long_deg=longer))
        row['decisions'] = accepted
    return rows


def score(cache, public):
    rows = json.loads(public.read_bytes())
    if rows != decisions():
        raise ValueError('decisions differ from public replay')
    axes = {r['stream']: r for r in json.loads((AXES / 'public.json').read_bytes())}
    frozen = {r['stream']: r for r in json.loads((BASE / 'verified.json').read_bytes())['rows'] if r['group'] == 'opened'}
    if len(rows) != 48 or {r['stream'] for r in rows} != frozen.keys():
        raise ValueError('incomplete panel')
    catalog = catalog_inputs()
    output, meshes = [], {}
    with tarfile.open(BASE / 'trajectories.tar.gz') as archive:
        for r in rows:
            name = r['stream']
            subject, session, camera, file = name.split('/')
            blob = archive.extractfile('trial/opened/' + name).read()
            digest = hashlib.sha256(blob).hexdigest()
            if digest != frozen[name]['sha256'] or digest != r['trajectory_sha256'] or digest != axes[name]['trajectory_sha256']:
                raise ValueError('different input pose')
            raw = json.loads(gzip.decompress(blob))
            key = subject, session, camera, int(file.split('.')[0])
            folder, spec = catalog[key]
            truth, mesh = scoring_data(cache, folder, *key, raw['frames'], spec, meshes)
            poses = list(raw['poses'])
            prior = full_score(poses, truth, mesh)
            if prior != frozen[name]['trial']:
                raise ValueError('different baseline score')
            if r['decisions']:
                model = axes[name]['sensor']['models'][0]
                initial = np.asarray(poses[0])
                axis = np.linalg.solve(initial[:3, :3], model['axis'])
                axis /= np.linalg.norm(axis)
                center = np.linalg.solve(initial, np.r_[model['center'], 1.])[:3]
                for choice in r['decisions']:
                    rotation = Rotation.from_rotvec(np.deg2rad(choice['correction_deg']) * axis).as_matrix()
                    correction = np.eye(4)
                    correction[:3, :3], correction[:3, 3] = rotation, center - rotation @ center
                    i = choice['frame']
                    poses[i] = (np.asarray(poses[i]) @ correction).tolist()
            trial = full_score(poses, truth, mesh)
            changed = []
            if r['decisions']:
                errors = [dex_frames([polar_so3(p) for p in seq], truth, mesh, metric)
                          for seq, metric in ((raw['poses'], prior), (poses, trial))]
                for choice in r['decisions']:
                    idx = choice['frame']
                    changed.append(dict(**choice, before=errors[0].get(idx), after=errors[1].get(idx)))
            output.append(dict(stream=name, subject=subject, session=session, prior=prior, trial=trial, changed=changed))
    summary = publication_comparison(((r['subject'], r['session'], r['prior'], r['trial']) for r in output),
                                     {(r['subject'], r['session']) for r in output})
    return dict(tracks=output, summary=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['observe', 'score'])
    parser.add_argument('cache', type=Path)
    args = parser.parse_args()
    out = HERE / 'local-twist-correction'
    out.mkdir(exist_ok=True)
    public = out / 'decisions.json'
    if args.action == 'observe':
        public.write_text(json.dumps(decisions(), indent=2, allow_nan=False) + '\n')
    else:
        (out / 'scores.json').write_text(json.dumps(score(args.cache, public), indent=2, allow_nan=False) + '\n')
