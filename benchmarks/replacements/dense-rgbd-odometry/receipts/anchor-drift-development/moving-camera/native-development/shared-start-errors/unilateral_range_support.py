"""Attribute both sides of the complete development coverage difference to observed target range."""
import argparse
from collections import defaultdict
import gzip
import json
import tarfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from sparse_origin_material import diagnostic, sensor
from cache_dex_s0 import digest
from changed_dex_errors import DEV, scoring_data
from evidencescene.tracking._multiview_registration import LandmarkViews
from prepare import triangles
from replay_dex_observations import decode
from score_dex_pair import MODELS
from score_metric_challenges import catalog_inputs
from types import SimpleNamespace


def run(cache, mode, out):
    cv2.setNumThreads(1)
    development = DEV / 'reachable-development'
    catalog = catalog_inputs()
    panel = json.loads(gzip.decompress((development / 'frame-errors.json.gz').read_bytes()))
    frozen = json.loads((development/'dex.json').read_bytes())
    expected = {"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r): r for r in frozen['rows']}
    streams = {}
    with tarfile.open(development/'dex-trajectories.tar.gz') as archive:
        for track in panel['tracks']:
            if not any(f['status'] in ('native_only', 'sdk_only') for f in track['frames']):
                continue
            name = track['stream']
            blob = archive.extractfile(name).read()
            if sha256(blob).hexdigest() != expected[name]['sha256']:
                raise ValueError('wrong evaluated trajectory')
            raw = json.loads(gzip.decompress(blob))
            streams[name] = raw['archive_sha256'], raw['decoded_inputs_sha256']
    origin = LandmarkViews()
    reference_meshes, geometry, rows = {}, {}, []
    if mode == 'score':
        observed = {r['stream']: r for r in json.loads((out/'observed.json').read_bytes())}
    for t in panel['tracks']:
        discordant = [f for f in t['frames'] if f['status'] in ('native_only','sdk_only')]
        if not discordant:
            continue
        name = t['stream']
        subject, session, camera, filename = name.split('/')
        obj = int(filename.split('.')[0])
        folder, meta = catalog[subject, session, camera, obj]
        # Observation archives have the public input hash embedded in their filenames.
        plan = json.loads((cache/folder/'plan.json').read_bytes())
        clip = next(c for c in plan if (c['session'], c['camera']) == (session, camera))
        packet = cache/folder/'inputs'/clip['filename']
        fingerprint = digest(packet)
        if (fingerprint, meta['observation_sha256']) != streams[name] or not packet.stem.endswith(fingerprint):
            raise ValueError('changed observation packet')
        frames = []
        record = dict(stream=name, archive_sha256=fingerprint, grasped=t['grasped'],
                      weight_per_frame=t['weight_per_frame'], frames=frames)
        with ZipFile(packet) as z:
            info = json.loads(z.read('camera.json'))
            k = np.asarray(info['intrinsics'])
            if mode == 'score':
                truth, _ = scoring_data(cache, folder, subject, session, camera, obj, info['frames'], meta, reference_meshes)
                if obj not in geometry:
                    path = cache/'material-motion-audit/models'/MODELS[obj-1]/'textured_simple.obj'
                    geometry[obj] = triangles(path), digest(path)
                (vertices, faces), record['mesh_sha256'] = geometry[obj]
                prior = observed[name]
                if prior['archive_sha256'] != fingerprint:
                    raise ValueError('different observation source')
                prior_frames = {f['frame']: f for f in prior['frames']}
            for f in discordant:
                i = f['frame']
                mask = decode(z, f'seg/{i:06d}.png', -1) == obj
                depth = decode(z, f'depth/{i:06d}.png', -1)
                rgb = cv2.cvtColor(decode(z, f'rgb/{i:06d}.jpg', 1), cv2.COLOR_BGR2RGB)
                frame = SimpleNamespace(mask=mask, depth_mm=depth, intrinsics=k, color_rgb=rgb)
                row = dict(frame=i, status=f['status'], credit=abs(f['delta']), **sensor(frame, origin))
                if mode == 'score':
                    if json.loads(json.dumps(row)) != prior_frames[i]:
                        raise ValueError('different public observation')
                    row.update(reference=diagnostic(frame, truth[i], vertices, faces))
                frames.append(row)
        rows.append(record)
    counts = {tag: sum(f['status']==tag for r in rows for f in r['frames']) for tag in ('sdk_only','native_only')}
    if any(counts[tag] != panel['summary'][tag]['frames'] for tag in counts):
        raise ValueError('incomplete discordant frame roster')
    out.mkdir(exist_ok=True, parents=True)
    path = out / ('observed.json' if mode == 'observe' else 'frame-scores.json')
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    if mode == 'score':
        breakdown = defaultdict(lambda: defaultdict(lambda: dict(frames=0, recording_weighted_credit=0., credit_sum=0.)))
        for track in rows:
            for f in track['frames']:
                n = f['reference']['agreement_10mm']
                group = '0' if not n else ('1-11' if n < 12 else '12+')
                bucket = breakdown[f['status']][group]
                bucket['frames'] += 1
                bucket['credit_sum'] += f['credit']
                bucket['recording_weighted_credit'] += f['credit']*track['weight_per_frame']
        for status, groups in breakdown.items():
            key = 'sdk_advantage' if status == 'sdk_only' else 'native_advantage'
            if abs(sum(g['recording_weighted_credit'] for g in groups.values()) - panel['summary'][status][key]) > 1e-10:
                raise ValueError('coverage contribution does not reconcile')
        (out/'summary.json').write_text(json.dumps(breakdown, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('mode', choices=['observe', 'score'])
    args = parser.parse_args()
    run(args.cache, args.mode, DEV/'reachable-development/unilateral-ranges')
