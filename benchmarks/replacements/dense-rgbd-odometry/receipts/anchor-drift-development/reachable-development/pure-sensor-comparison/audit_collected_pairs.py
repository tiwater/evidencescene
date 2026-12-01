"""Check identity and resource evidence in completed L4 pairs without opening reference annotations."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

LOCK_SHA256 = '8160e7ac7c72483250a91e6616cf6505881188339aa4a8c855c5dd0bcf9ca809'


def audit(cache, workers):
    sys.path.insert(0, str(workers/'frozen/benchmarks/replacements/dense-rgbd-odometry'))
    from publication_pair import audit_blobs
    from cache_dex_s0 import SUBJECTS

    root=cache/'dex-s0-sealed-pure-sensor'
    snapshots=sorted(root.glob('*/*/*/*/pair.json'))
    lock_bytes=(workers/'frozen-workers-l4.json').read_bytes()
    if sha256(lock_bytes).hexdigest()!=LOCK_SHA256:
        raise ValueError('different L4 worker lock')
    lock=json.loads(lock_bytes)
    roster={}
    for subject in SUBJECTS:
        manifest=json.loads((cache/'dex-s0-observations'/subject/'manifest.json').read_bytes())
        if manifest['subject']!=subject or len(manifest['clips'])!=160:
            raise ValueError('different enrollment')
        for clip in manifest['clips']:
            key=(subject,clip['session'],clip['camera'])
            if key in roster:
                raise ValueError('duplicate clip')
            roster[key]=dict(clip,dataset='dex-s0',sha256=Path(clip['archive']).stem.rsplit('-',1)[1])
    enrolled=sum(len(c['targets']) for c in roster.values())
    if len(roster)!=1280 or enrolled!=5128:
        raise ValueError('incorrect DexYCB enrollment')
    boots=Counter()
    checked=[]
    for path in snapshots:
        subject,session,camera,obj,_=path.relative_to(root).parts
        clip=roster[subject,session,camera]
        blobs={arm:(path.parent/(arm+'.json.gz')).read_bytes() for arm in lock['workers']}
        result=audit_blobs(clip,int(obj),blobs,lock)
        marker=json.loads(path.read_bytes())
        if marker['boot']!=result['boot'] or marker['trajectories']!={arm+'.json.gz':h for arm,h in result['raw_sha256'].items()}:
            raise ValueError('different local completion record')
        for blob in blobs.values():
            raw=json.loads(gzip.decompress(blob))
            if marker['gpu']!=raw['gpu'] or raw['gpu_usage']['sampled_gpu_peak_mib']<=0:
                raise ValueError('missing device or process memory sample')
        boots[(marker['gpu']['uuid'],marker['boot'])]+=1
        checked.append(dict(pair=str(path.parent.relative_to(root)),digests=result['raw_sha256']))
    return dict(enrolled=enrolled,verified=len(checked),verified_worker_streams=2*len(checked),
                boots=[dict(device=gpu,boot=boot,pairs=n) for (gpu,boot),n in sorted(boots.items())],
                pairs=checked)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('workers',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    result=audit(a.cache,a.workers)
    a.output.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    print({k:result[k] for k in ('enrolled','verified','verified_worker_streams')},
          'GPU boots',len(result['boots']))
