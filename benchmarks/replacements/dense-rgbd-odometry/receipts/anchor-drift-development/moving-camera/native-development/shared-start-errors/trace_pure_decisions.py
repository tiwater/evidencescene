"""Capture the measured path to each pure-sensor pose without modifying its decisions."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from tempfile import TemporaryDirectory


def instrument(packet, target, output, evidence):
    import numpy as np
    from unittest.mock import patch
    from replay_dex_observations import run
    from evidencescene.tracking._grasp_reacquire import PureSensorGraspController
    from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend

    rows = []
    original = MultiviewRgbdBackend.track_registered
    selected = {fn.__code__: fn.__qualname__ for fn in
                (PureSensorGraspController.step_rgbd, MultiviewRgbdBackend._verify_large_jump_or_drift,
                 MultiviewRgbdBackend._start_measured_map, original)}

    def record(self, frame):
        events = []
        def enter(call, event, arg):
            if call.f_code not in selected:
                return None
            previous = {}
            prior_line = None
            def line(call, event, arg):
                nonlocal prior_line
                if event in ('line','return'):
                    for key in ('pose','cand_pose','link_pose','seeded','p_cyl','lk_pose'):
                        if key not in call.f_locals:
                            continue
                        val = call.f_locals[key]
                        if val is None:
                            fingerprint = None
                        elif isinstance(val,np.ndarray) and val.shape==(4,4):
                            fingerprint = hashlib.sha256(np.asarray(val,dtype='<f8').tobytes()).hexdigest()
                        else:
                            continue
                        if key not in previous or previous[key]!=fingerprint:
                            events.append(dict(method=selected[call.f_code],line=prior_line,variable=key,
                                               matrix_sha256=fingerprint))
                            previous[key] = fingerprint
                    prior_line = call.f_lineno
                return line
            return line
        before = sys.gettrace()
        try:
            sys.settrace(enter)
            row = original(self,frame)
        finally:
            sys.settrace(before)
        ctrl=self._grasp_controller
        rows.append(dict(frame=self._index-1,hash=frame.evidence_hash,events=events,
                         reacquired=bool(ctrl.last_reacquired),zero_witness=bool(ctrl.last_used_zero_witness),
                         camera_moved=bool(ctrl.camera_moved),awaits_link=bool(self._awaits_scene_link),
                         anchors=[int(a[0]) for a in ctrl._anchors],
                         mask_pixels=int(np.count_nonzero(frame.mask)),
                         measured_pixels=int(np.count_nonzero(frame.mask & (frame.depth_mm>0)))))
        return row

    with patch.object(MultiviewRgbdBackend,'track_registered',record):
        run(packet,'sdk-cuda',target,output)
    evidence.write_bytes(gzip.compress(json.dumps(rows,allow_nan=False).encode(),mtime=0))


def collect(cache, repo, work, limit):
    from changed_dex_errors import DEV
    from score_metric_challenges import catalog_inputs
    from pure_sensor_remaining import available
    from cache_dex_s0 import digest
    dev=DEV/'reachable-development/pure-sensor-comparison'
    prior=json.loads((dev/'scores.json').read_bytes())['tracks']
    extra=json.loads((dev/'all-202.json').read_bytes())['additional']
    panel=sorted((r for r in prior+extra if r['grasped']),key=lambda r:(-r['pure_sensor']['over90'],r['stream']))
    if limit==202:
        panel.extend(sorted((r for r in prior+extra if not r['grasped']),key=lambda r:r['stream']))
    if len(panel)!=(202 if limit==202 else 48):
        raise ValueError('wrong opened grasped roster')
    lock=json.loads((cache/'runners-pure-sensor/frozen-workers-l4.json').read_bytes())['workers']['sdk-cuda']
    bench=repo/'benchmarks/replacements/dense-rgbd-odometry'
    catalog=catalog_inputs()
    new_names={r['stream'] for r in extra}
    manifest=[]
    with tarfile.open(dev/'pure-sensor-170.tar.gz') as original, tarfile.open(dev/'additional-trajectories.tar.gz') as additional:
        for r in panel[:limit]:
            name=r['stream']
            blob=(additional if name in new_names else original).extractfile(name).read()
            if hashlib.sha256(blob).hexdigest()!=r['pure_sensor_sha256']:
                raise ValueError('wrong original pure-sensor trajectory')
            reference=json.loads(gzip.decompress(blob))
            subject,session,camera,file=name.split('/')
            obj=int(file.split('.')[0])
            folder,_=catalog[subject,session,camera,obj]
            packet=next((cache/folder/'inputs').glob('*'+reference['archive_sha256']+'.zip'))
            if digest(packet)!=reference['archive_sha256']:
                raise ValueError('wrong observation')
            evidence=work/name
            if not evidence.is_file():
                while not available():
                    time.sleep(5)
                evidence.parent.mkdir(parents=True,exist_ok=True)
                with TemporaryDirectory(dir=evidence.parent) as staging:
                    raw,log=[Path(staging)/f for f in ('trajectory.json.gz','trace.json.gz')]
                    env={k:v for k,v in os.environ.items() if not k.startswith('EVIDENCESCENE_')}
                    env['PYTHONPATH']=os.pathsep.join((str(repo),str(bench)))
                    subprocess.run([sys.executable,__file__,'worker',str(packet),str(obj),str(raw),str(log)],cwd=repo,env=env,check=True)
                    trial=json.loads(gzip.decompress(raw.read_bytes()))
                    if (trial['poses']!=reference['poses'] or trial['decoded_inputs_sha256']!=reference['decoded_inputs_sha256']
                            or trial['implementation']['python_sources']!=lock['python_sources']):
                        raise ValueError(f'instrumentation differs from the frozen trajectory for {name}')
                    log.replace(evidence)
            manifest.append(dict(stream=name,trajectory_sha256=r['pure_sensor_sha256'],sha256=digest(evidence)))
            print('verified',name,flush=True)
    (work/f'index-{limit}.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    worker=sub.add_parser('worker')
    for k in ('packet','target','output','evidence'):
        worker.add_argument(k,type=int if k=='target' else Path)
    parent=sub.add_parser('collect')
    for k in ('cache','repo','work'):
        parent.add_argument(k,type=Path)
    parent.add_argument('limit',type=int,choices=[1,48,202])
    args=vars(p.parse_args())
    (instrument if args.pop('cmd')=='worker' else collect)(**args)
