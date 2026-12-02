import cv2,json,time
import numpy as np
from pathlib import Path
import cupy as cp
from evidencescene.tracking._sift_background_matches import cuda_sift_pairs

cv2.setNumThreads(1)
c=Path.home()/'.cache/evidencescene-colab'
data=c/'spatial-transfer/data/inputs/004_007_024_037_040_052'
images=sorted(data.glob('*.png'))
images=[p for p in images if p.stem.isdecimal()][::11]
if not images:images=sorted(data.glob('*.jpg'))[::11]
sift=cv2.SIFT_create(nfeatures=1600)
records=[sift.detectAndCompute(cv2.imread(str(p),cv2.IMREAD_GRAYSCALE),None)[1] for p in images]
reference=records[0];gpu=cp.asarray(reference);matcher=cv2.BFMatcher()
def cpu(q):
    reverse={m.queryIdx:m.trainIdx for m in matcher.match(reference,q)}
    return [(a.queryIdx,a.trainIdx) for a,b in matcher.knnMatch(q,reference,k=2)
            if a.distance<.75*b.distance and reverse[a.trainIdx]==a.queryIdx]
def device(q):return list(zip(*cuda_sift_pairs(q,gpu)))
device(reference);rows=[]
for i,q in enumerate(records[1:]):
    timings={};pairs={}
    for name in (('cpu','cuda') if i%2 else ('cuda','cpu')):
        start=time.perf_counter_ns();pairs[name]=(cpu if name=='cpu' else device)(q);timings[name]=(time.perf_counter_ns()-start)*1e-6
    if pairs['cpu']!=pairs['cuda']:raise ValueError(images[i+1])
    rows.append(dict(image=images[i+1].name,**timings,matches=len(pairs['cuda'])))
out=dict(rows=rows,calls=len(rows),reference_features=len(reference),
         p50_ms={a:float(np.median([r[a] for r in rows])) for a in ('cpu','cuda')},device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
print(out['calls'],out['p50_ms'])
(c/'tail-profiles/cuda-sift-bench.json').write_text(json.dumps(out,indent=2)+'\n')
