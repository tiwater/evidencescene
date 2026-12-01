"""Run the fixed dense-flow gap paths with the same enrollment and scorer as the sparse matcher."""
from pathlib import Path
import sys
# Import the pinned solver before the historical decoding harness adds its own checkout.
from evidencescene.tracking._context_rgbd_flow import load_model,WEIGHTS_SHA256
from evidencescene.tracking._reciprocal_foreground_pose import ForegroundCrop
from dense_gap_paths import DenseGapPaths
import evaluate_descriptor_gaps as evaluation
import cv2
import json,gzip
from contextlib import ExitStack
import numpy as np
from zipfile import ZipFile

OUT=evaluation.PC/'dense-gap-paths'


def run(cache,group,weights):
    model=load_model(weights)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    records=[]
    with ExitStack() as stack:
        for name,folder,input_name,original,_,_,sha in evaluation.enrollment(cache,group,stack):
            target=int(name.split('/')[-1].split('.')[0])
            packet=cache/folder/'inputs'/input_name
            if evaluation.digest(packet)!=original['archive_sha256']:
                raise ValueError('different observed input')
            events=[]
            with ZipFile(packet) as z:
                info=json.loads(z.read('camera.json'))
                if info['frames']!=len(original['poses']) or target not in info['object_ids']:
                    raise ValueError('different enrollment')
                poses=original['poses']
                k=np.array(info['intrinsics'],float)
                if any(p is None for p in poses):
                    trial=DenseGapPaths(model)
                    for i,pose in enumerate(poses):
                        rgb=cv2.cvtColor(evaluation.decode(z,f'rgb/{i:06d}.jpg',1),cv2.COLOR_BGR2RGB)
                        depth=evaluation.decode(z,f'depth/{i:06d}.png',-1)
                        mask=evaluation.decode(z,f'seg/{i:06d}.png',-1)==target
                        out=trial.update(i,rgb,depth,mask,k,pose)
                        if pose is None:
                            events.append(dict(frame=i,**out))
            records.append(dict(stream=name,baseline=sha,archive_sha256=original['archive_sha256'],events=events))
            print(group,len(records),name,flush=True)
    import inspect
    from evidencescene.tracking._exterior_range_flow import _dense_pair
    from two_ended_range_pose import fit
    from pooled_metric_views import lift
    files=[Path(__file__),*(Path(inspect.getfile(s)) for s in (load_model,ForegroundCrop,_dense_pair,fit,lift,DenseGapPaths))]
    sources={p.name:evaluation.digest(p) for p in files}
    (OUT/f'{group}-decisions.json.gz').write_bytes(gzip.compress(json.dumps(dict(weights=WEIGHTS_SHA256,sources=sources,tracks=records),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    stage,group,cache,weights=sys.argv[1:]
    if stage=='collect':
        run(Path(cache),group,Path(weights))
    elif stage=='score':
        evaluation.OUT=OUT
        evaluation.score(Path(cache),group)
    else:
        raise ValueError('expected collect or score')
