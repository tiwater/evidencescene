"""Compare registered SDK outputs to independent source traces on opened DexYCB tracks."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

REVISION = 'b987bc13d62189a51d0f6aad0bdc1843faba1b71'


def worker(packet, target, raw, rows):
    from unittest.mock import patch
    from replay_dex_observations import run
    from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend

    observations = []
    original = MultiviewRgbdBackend.track_registered

    def record(self, frame):
        row = original(self, frame)
        observations.append([row['output_index'], row['input_evidence_hash'], row.get('reentry_evidence')])
        return row

    with patch.object(MultiviewRgbdBackend, 'track_registered', record):
        run(packet, 'sdk-cuda', target, raw)
    rows.write_text(json.dumps(observations))


def expected_rows(events, poses, code):
    from pure_reentry_risk import flags

    checked = {r['frame'] for r in flags(events, poses, code, 1) if r['origin_assignment']}
    previous = None
    longest = None
    for i, (event, pose) in enumerate(zip(events, poses, strict=True)):
        if i != event['frame']:
            raise ValueError('trace frame mismatch')
        if pose is not None:
            if i in checked:
                longest = None
            elif previous is not None:
                missing = i - previous - 1
                if missing > (0 if longest is None else longest['unissued_observations']):
                    longest = dict(last_frame_before_gap=f'{previous:06d}',
                                   last_input_hash_before_gap=events[previous]['hash'],
                                   first_frame_after_gap=f'{i:06d}',
                                   first_input_hash_after_gap=event['hash'],
                                   unissued_observations=missing)
            previous = i
        yield [i, event['hash'], None if pose is None else longest]


def collect(cache, repo, work):
    from cache_dex_s0 import digest
    from changed_dex_errors import DEV
    from score_metric_challenges import catalog_inputs
    from pure_sensor_remaining import available

    comparison = DEV/'reachable-development/pure-sensor-comparison'
    catalog = catalog_inputs()
    traces = cache/'pure-sensor-route-audit'
    index = json.loads((traces/'index-202.json').read_bytes())
    orig = subprocess.check_output(['git', 'show', 'fb3fe81:evidencescene/tracking/_grasp_reacquire.py'], cwd=repo)
    lock = json.loads((cache/'runners-pure-sensor/frozen-workers-l4.json').read_bytes())['workers']['sdk-cuda']['python_sources']
    if hashlib.sha256(orig).hexdigest() != lock['_grasp_reacquire.py']:
        raise ValueError('unexpected trace source')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip() != REVISION:
        raise ValueError('unexpected experimental SDK revision')
    src = repo/'evidencescene/tracking'
    expected_sources = dict(lock)
    for name in ('multiview_rgbd.py', '_grasp_reacquire.py'):
        content = subprocess.check_output(['git','show',f'{REVISION}:evidencescene/tracking/{name}'],cwd=repo)
        expected_sources[name] = hashlib.sha256(content).hexdigest()
    bench = repo/'benchmarks/replacements/dense-rgbd-odometry'
    env = {k:v for k,v in os.environ.items() if not k.startswith('EVIDENCESCENE_')}
    env['PYTHONPATH'] = os.pathsep.join((str(repo),str(bench)))
    work.mkdir(parents=True,exist_ok=True)
    results = []
    with ExitStack() as stack:
        archives = [stack.enter_context(tarfile.open(comparison/f)) for f in
                    ('pure-sensor-170.tar.gz','additional-trajectories.tar.gz')]
        members = {n:a for a in archives for n in a.getnames()}
        if len(index) != 202 or {r['stream'] for r in index} != members.keys():
            raise ValueError('incomplete opened panel')
        for entry in index:
            name = entry['stream']
            blob = members[name].extractfile(name).read()
            if hashlib.sha256(blob).hexdigest() != entry['trajectory_sha256'] or digest(traces/name) != entry['sha256']:
                raise ValueError(f'changed original data for {name}')
            ref = json.loads(gzip.decompress(blob))
            events = json.loads(gzip.decompress((traces/name).read_bytes()))
            expected = list(expected_rows(events,ref['poses'],orig.decode().splitlines()))
            subject, session, camera, file = name.split('/')
            target = int(file.split('.')[0])
            folder, _ = catalog[subject, session, camera, target]
            packet = next((cache/folder/'inputs').glob('*'+ref['archive_sha256']+'.zip'))
            with TemporaryDirectory(dir=work) as tmp:
                path = Path(tmp)
                raw, rows = path/'raw.gz', path/'rows.json'
                while not available():
                    time.sleep(5)
                subprocess.run([sys.executable,__file__,'worker',str(packet),str(target),str(raw),str(rows)],
                               cwd=repo,env=env,check=True)
                measured = json.loads(gzip.decompress(raw.read_bytes()))
                observed = json.loads(rows.read_bytes())
            for key in ('archive_sha256','decoded_inputs_sha256','poses','frames'):
                if measured[key] != ref[key]:
                    raise ValueError(f'{name} changed {key}')
            if measured['implementation']['python_sources'] != expected_sources:
                raise ValueError(f'{name} used unexpected SDK modules')
            for observed_row, expected_row in zip(observed, expected, strict=True):
                if observed_row != expected_row:
                    raise ValueError(f'{name} {observed_row} != {expected_row}')
            flagged = [[i, evidence] for i, _, evidence in observed if evidence is not None]
            results.append(dict(**entry, decoded_inputs_sha256=ref['decoded_inputs_sha256'],
                                frames=len(observed),issued=sum(p is not None for p in ref['poses']),flagged=flagged))
            print('verified',len(results),name,flush=True)
    data = dict(sdk_revision=REVISION, python_sources=expected_sources, tracks=results)
    (comparison/'sdk-reentry-verification.json.gz').write_bytes(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    groups = p.add_subparsers(dest='mode',required=True)
    child = groups.add_parser('worker')
    for arg in ('packet','target','raw','rows'):
        child.add_argument(arg,type=int if arg=='target' else Path)
    parent = groups.add_parser('collect')
    for arg in ('cache','repo','work'):
        parent.add_argument(arg,type=Path)
    args = vars(p.parse_args())
    (worker if args.pop('mode') == 'worker' else collect)(**args)
