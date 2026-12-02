"""Evaluate two concurrent controller hypotheses with causal origin-check evidence on opened tracks."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch


def measure(other_file, out, harness, arguments):
    import numpy as np
    from evidencescene.tracking.multiview_rgbd import MultiviewRgbdBackend
    spec = importlib.util.spec_from_file_location('evidencescene.tracking._anchor_admission_trial',other_file)
    alternative = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(alternative)
    original = MultiviewRgbdBackend.track_registered
    secondary = alternative.MultiviewRgbdBackend(device='cuda')
    latest = -1
    rows = []

    def observe(primary, frame):
        nonlocal latest
        a = original(primary,frame)
        b = secondary.track_registered(frame)
        i = a['output_index']
        if b['output_index'] != i or a['input_evidence_hash'] != b['input_evidence_hash']:
            raise ValueError('different SDK input')
        pose = b['camera_from_object']
        check = secondary._grasp_controller.reference_checked_pose
        if check is not None and pose is not None and np.array_equal(check,pose):
            latest = i
        gap = a.get('reentry_evidence')
        same_gauge = (a['tracking_gauge_reference'] is not None and
                      a['tracking_gauge_reference'] == b['tracking_gauge_reference'])
        choose = bool(gap and gap['unissued_observations']>=4 and pose is not None and same_gauge and
                      latest >= int(gap['first_frame_after_gap']))
        rows.append(dict(input_hash=frame.evidence_hash,primary=a['camera_from_object'],secondary=pose,
                         latest_origin_check=latest,primary_gap=gap,same_gauge=same_gauge,select_secondary=choose))
        return a

    try:
        with patch.object(MultiviewRgbdBackend,'track_registered',observe), patch.object(sys,'argv',[str(harness),*arguments]):
            runpy.run_path(str(harness),run_name='__main__')
    finally:
        secondary.close()
    out.write_bytes(gzip.compress(json.dumps(rows,allow_nan=False).encode(),mtime=0))


def evaluate(cache, primary, secondary, models):
    from anchor_admission import REVISION
    from verify_reentry_sdk import REVISION as primary_rev
    from cache_dex_s0 import digest
    from changed_dex_errors import DEV, scoring_data, dex_frames, polar_so3
    from first_output_fallback import PC, BASE, rows, raw, aggregate
    from pure_sensor_remaining import available
    from pure_sensor_moving import DEV_SOURCES
    from score_metric_challenges import catalog_inputs
    from score_transfer import full_score
    from score_ycbm_common_start import compare_track, read_meshes, read_references
    import re

    for repo, rev in [(primary,primary_rev),(secondary,REVISION)]:
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()!=rev:
            raise ValueError('unexpected SDK revision')
        subprocess.run(['git','diff','--exit-code','HEAD','--','evidencescene','benchmarks/replacements/dense-rgbd-odometry'],
                       cwd=repo,check=True)
    bench = primary/'benchmarks/replacements/dense-rgbd-odometry'
    new_file = secondary/'evidencescene/tracking/multiview_rgbd.py'
    env = {k:v for k,v in os.environ.items() if not k.startswith('EVIDENCESCENE_')}
    env['PYTHONPATH'] = os.pathsep.join((str(primary),str(bench)))
    previous = json.loads((PC/'anchor-admission/scores.json').read_bytes())
    catalog = catalog_inputs()
    dex, moving = rows()
    dex_index = {r['stream']:r for r in dex}
    moving_index = {f"{r['scene']}/{r['object']}.json.gz":r for r in moving}
    out = PC/'origin-checked-alternative'
    out.mkdir(exist_ok=True)
    public = {}
    with ExitStack() as stack:
        archives = {}
        for name in ('pure-sensor-170.tar.gz','additional-trajectories.tar.gz','moving-17/trajectories.tar.gz'):
            a = stack.enter_context(tarfile.open(PC/name))
            archives.update({n:a for n in a.getnames()})
        controls = stack.enter_context(tarfile.open(PC/'anchor-admission/replayed-trajectories.tar.gz'))
        for dataset, roster in previous['tracks'].items():
            public[dataset] = {}
            for t in roster:
                name = t['stream']
                if 'trial_sha256' not in t or not (t['changed'] or t['max_gap']==0):
                    continue
                a = raw(archives[name],name,t['source_sha256'])
                b = raw(controls,dataset+'/'+name,t['trial_sha256'])
                if dataset=='dex':
                    subject,scene,cam,file = name.split('/')
                    obj = int(file.split('.')[0])
                    folder,_ = catalog[subject,scene,cam,obj]
                    packet, = (cache/folder/'inputs').glob('*'+a['archive_sha256']+'.zip')
                    first = 0
                else:
                    r = moving_index[name]
                    scene,obj,first = r['scene'],r['object'],r['first_visible']
                    data, = [cache/f/'data' for f in DEV_SOURCES if (cache/f/'data/inputs'/scene).is_dir()]
                with TemporaryDirectory() as tmp:
                    log = Path(tmp)/'trace.gz'
                    if dataset=='dex':
                        args = [bench/'replay_dex_observations.py',packet,'sdk-cuda',obj,Path(tmp)/'primary.gz']
                    else:
                        args = [bench/'ycbm_validation.py','--development-group',re.sub(r'_[a-z]+$','',scene),'run',
                                data/'inputs',tmp,'--scene',scene,'--target',obj,'--backend','sdk-cuda','--measure-resources']
                    while not available():
                        time.sleep(5)
                    subprocess.run([sys.executable,__file__,'worker',str(new_file),str(log),*map(str,args)],env=env,cwd=primary,check=True)
                    obs = json.loads(gzip.decompress(log.read_bytes()))
                if [x['primary'] for x in obs]!=a['poses'][first:] or [x['secondary'] for x in obs]!=b['poses'][first:]:
                    raise ValueError(f'interleaving changed an isolated trajectory for {name}')
                public[dataset][name] = [dict(frame=i+first,**o) for i,o in enumerate(obs) if o['primary_gap'] or o['select_secondary']]
        decision = out/'decisions.json.gz'
        decision.write_bytes(gzip.compress(json.dumps(public,allow_nan=False).encode(),mtime=0))
        meshes = {}
        meshes_ycb = read_meshes(models,{r['object'] for r in moving if r['first_visible'] is not None})
        truths, native = {}, {}
        native_index = {(r['scene'],r['object']):r for r in json.loads((BASE/'ycbm-native-ten.json').read_bytes())['tracks']}
        results, summaries = {}, {}
        for dataset,roster in previous['tracks'].items():
            results[dataset] = []
            for track in roster:
                name = track['stream']
                if track.get('status')=='never_visible':
                    results[dataset].append(dict(stream=name,status='never_visible'))
                    continue
                src = raw(archives[name],name,track['source_sha256'])
                trial = list(src['poses'])
                changed = []
                for o in public[dataset].get(name,[]):
                    if o['select_secondary'] and o['secondary']!=o['primary']:
                        i = o['frame']
                        if trial[i] is None or trial[i]!=o['primary'] or o['secondary'] is None:
                            raise ValueError('selection changes coverage')
                        trial[i] = o['secondary']
                        changed.append(i)
                record = dict(stream=name,source_sha256=track['source_sha256'],changed=changed)
                if dataset=='dex':
                    r = dex_index[name]
                    subject,scene,cam,file = name.split('/')
                    obj = int(file.split('.')[0])
                    folder,meta = catalog[subject,scene,cam,obj]
                    truth,mesh = scoring_data(cache,folder,subject,scene,cam,obj,src['frames'],meta,meshes)
                    after = full_score(trial,truth,mesh)
                    record.update(subject=subject,scene=scene,pure=r['pure_sensor'],native=r['native'],after=after)
                    if changed:
                        before_f,after_f = [dex_frames([polar_so3(p) for p in poses],truth,mesh,full_score(poses,truth,mesh))
                                            for poses in (src['poses'],trial)]
                        record['changes'] = [dict(frame=i,before=before_f.get(i),after=after_f.get(i)) for i in changed]
                else:
                    r = moving_index[name]
                    scene,obj = r['scene'],r['object']
                    if scene not in truths:
                        data, = [cache/f/'data' for f in DEV_SOURCES if (cache/f/'data/inputs'/scene).is_dir()]
                        truths[scene] = read_references(data/'truth'/scene,src['frames'])
                    mesh, sha = meshes_ycb[obj]
                    if sha!=r['model_sha256']:
                        raise ValueError('different moving-camera geometry')
                    arms = dict(pure=src)
                    if (scene,obj) in native_index:
                        if scene not in native:
                            native[scene] = stack.enter_context(tarfile.open(DEV/'matched-t4/integrated-all-open'/scene/'control-tracks.tar.gz'))
                        arms['native'] = raw(native[scene],obj+'.json.gz',native_index[scene,obj]['control_sha256'])
                    for group,control in arms.items():
                        record[group] = compare_track(dict(control=control['poses'],candidate=trial),truths[scene][obj],r['first_visible'],mesh)
                    record['scene'] = scene
                results[dataset].append(record)
    for group in ('pure','native'):
        summaries['dex_vs_'+group] = aggregate([(r['subject'],r['scene'],r[group],r['after']) for r in results['dex']])
        for gauge in ('primary','common'):
            summaries[f'moving_{gauge}_vs_{group}'] = aggregate([(r['scene'],r['scene'],r[group][gauge]['control'],r[group][gauge]['candidate'])
                                        for r in results['moving'] if gauge in r.get(group,{})])
    (out/'scores.json').write_text(json.dumps(dict(primary=primary_rev,secondary=REVISION,decision_sha256=digest(decision),
                                            tracks=results,summary=summaries),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='worker':
        measure(*map(Path,sys.argv[2:5]),sys.argv[5:])
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        for arg in ('cache','primary','secondary','models'):
            parser.add_argument(arg,type=Path)
        evaluate(**vars(parser.parse_args()))
