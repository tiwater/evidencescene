"""Prepare the frozen pure-sensor worker and observation-only YCB-M roster for paired L4 inference."""
import argparse
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

SDK='fb3fe81e5e62572b41716cea89d02edd8c1681fb'
WORKER_TREE='bf186f051cc6f7911dd9f55dd636050ee4b1a172'
LOCK='8160e7ac7c72483250a91e6616cf6505881188339aa4a8c855c5dd0bcf9ca809'
DEX_BUNDLE='acecfcca723cf6a94ffde61215d5ec5fcf56de3596ac4590c06c865d8c4dbcf7'
ORIGINAL_PLAN='6e9fca2b2e3f9a03b5b0097900fb823ae95ff2b019d596bec3aea7a57c32f60c'
BENCH=Path('benchmarks/replacements/dense-rgbd-odometry')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def source(repo,rev,p):
    return subprocess.check_output(['git','show',f'{rev}:{p}'],cwd=repo)


def prepare(cache,out):
    previous=cache/'holdout-e88bf9c'
    workers=cache/'runners-pure-sensor'
    repo=workers/'frozen'
    lock=workers/'frozen-workers-l4.json'
    old_bundle=workers/'sdk.tgz'
    plan=previous/'observations/plan.json'
    if (sha(lock),sha(old_bundle),sha(plan))!=(LOCK,DEX_BUNDLE,ORIGINAL_PLAN):
        raise ValueError('changed frozen SDK package, observations or hardware lock')
    meta=json.loads(lock.read_bytes())
    if meta['sdk_revision']!=SDK:
        raise ValueError('wrong registered SDK')
    out.mkdir(exist_ok=True,parents=True)
    before=json.loads(plan.read_bytes())
    expected=[c for c in before['clips'] if c['dataset']=='ycb-m']
    splitfile=repo/BENCH/'receipts/ycbm-scene-split.json'
    if sha(splitfile)!=before['ycb_split_sha256']:
        raise ValueError('different registered partition')
    split=json.loads(splitfile.read_bytes())
    held=set(split['partitions']['reserved_test'])
    histories={}
    for tag in ('ycbm22_final','ycbm22_unified'):
        seen=sorted(p.name for p in (cache/'ag-release-candidate'/tag/'candidate').iterdir() if p.is_dir())
        if len(seen)!=22 or set(seen)&held:
            raise ValueError('historical development overlaps the proposed held-out roster')
        histories[tag]=seen
    sys.path.insert(0,str(repo/BENCH))
    from stage_publication_inputs import ycb_roster
    with TemporaryDirectory(dir=out) as tmp:
        actual=ycb_roster(previous/'ycbm/inputs',split,Path(tmp))
    if actual!=expected or len(actual)!=9 or sum(len(c['targets']) for c in actual)!=189:
        raise ValueError('observation-only regeneration disagrees with original plan')
    for clip in actual:
        if sha(previous/'observations'/clip['file'])!=clip['sha256']:
            raise ValueError('different staged moving-camera packet')
    with tarfile.open(old_bundle) as ar:
        data={m.name:ar.extractfile(m).read() for m in ar if m.isfile()}
    for f in ('ycbm_validation.py','publication_pair.py','frozen_pose_workers.py','receipts/ycbm-scene-split.json'):
        name=str(BENCH/f)
        new=source(repo,WORKER_TREE,name)
        if new!=source(repo,SDK,name):
            raise ValueError('measurement sources differ from the frozen SDK')
        data[name]=new
    expected_src=meta['workers']['sdk-cuda']['python_sources']
    for name,checksum in expected_src.items():
        hits=[v for n,v in data.items() if Path(n).name==name and
              (n.startswith('evidencescene/tracking/') or n.startswith(str(BENCH)+'/') or n.endswith('/bundletrack_live_input.py'))]
        if len(hits)!=1 or hashlib.sha256(hits[0]).hexdigest()!=checksum:
            raise ValueError(f'worker source mismatch: {name}')
    bundle=out/'worker.tar.gz'
    with bundle.open('wb') as stream,gzip.GzipFile(fileobj=stream,filename='',mode='wb',mtime=0) as gz,tarfile.open(fileobj=gz,mode='w|') as ar:
        for name,blob in sorted(data.items()):
            m=tarfile.TarInfo(name)
            m.size=len(blob)
            ar.addfile(m,BytesIO(blob))
    (out/'workers.json').write_bytes(lock.read_bytes())
    planout=out/'plan.json.gz'
    planout.write_bytes(gzip.compress(json.dumps(dict(clips=actual),sort_keys=True).encode(),mtime=0))
    result=dict(sdk=SDK,worker_tree=WORKER_TREE,worker_sha256=sha(bundle),hardware_lock_sha256=LOCK,
                source_plan_sha256=ORIGINAL_PLAN,plan_sha256=sha(planout),split_sha256=sha(splitfile),
                public_scene_frames=sum(c['frames'] for c in actual),slots=sum(len(c['targets']) for c in actual),
                visible=sum(f is not None for c in actual for f in c['first_visible'].values()),
                reserved_scenes=sorted(held),prior_development_scenes=histories,
                paired_order='SHA-256 of packet digest and target determines which arm runs first',
                collection_script_sha256=hashlib.sha256(data[str(BENCH/'publication_pair.py')]).hexdigest())
    (out/'freeze.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    prepare(a.cache,a.out)
