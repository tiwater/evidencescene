"""Compare original and exact GPU lookup on measured point-pair descriptors from opened streams."""
from pathlib import Path
import hashlib,json
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile
import cv2,cupy as cp,numpy as np
from scipy.spatial import cKDTree
from evidencescene.tracking._oriented_surface_pairs import PairModel
from evidencescene.tracking._pair_feature_search import PairFeatureSearch

root=Path.home()/'.cache/evidencescene-colab'
datasets=[('20200813_154808','932122061900',17),('20200813_154808','836212060125',17),('20200709_145837','836212060125',11)]
cuda=cp.cuda
rows=[]
for session,cam,obj in datasets:
    src=next((root/'dex-grasp-silhouette-transfer/inputs').glob(f'{session}-{cam}-*.zip'))
    sha=hashlib.sha256(src.read_bytes()).hexdigest()
    if not src.stem.endswith(sha):raise ValueError(src)
    with ZipFile(src) as z:
        meta=json.loads(z.read('camera.json'));k=np.array(meta['intrinsics'])
        def model(i):
            def read(key,ext):return cv2.imdecode(np.frombuffer(z.read(f'{key}/{i:06d}.{ext}'),np.uint8),-1)
            return PairModel(SimpleNamespace(mask=read('seg','png')==obj,depth_mm=read('depth','png'),
                             color_rgb=cv2.cvtColor(read('rgb','jpg'),cv2.COLOR_BGR2RGB),intrinsics=k,evidence_hash=str(i)))
        for frame in range(8,meta['frames'],8):
            a,b=model(frame-1),model(frame)
            if not a.ok or not b.ok:continue
            ids=np.arange(len(b.features))[::max(1,len(b.features)//3500)]
            queries=b.features[ids]
            cuda.Stream.null.synchronize()
            t=perf_counter();search=PairFeatureSearch(a.features);cuda.Stream.null.synchronize();build_gpu=perf_counter()-t
            t=perf_counter();tree=cKDTree(a.features);build_cpu=perf_counter()-t
            dist,idx=tree.query(queries,k=3);expected=np.where(dist<1.35,idx,-1)
            np.testing.assert_array_equal(search.query(queries,1.35),expected)
            times={'cpu':[],'cuda':[]}
            for tag in ('cpu','cuda','cuda','cpu','cpu','cuda','cuda','cpu'):
                t=perf_counter()
                if tag=='cpu':
                    ds,ii=tree.query(queries,k=3);found=np.where(ds<1.35,ii,-1)
                else:found=search.query(queries,1.35)
                times[tag].append(1000*(perf_counter()-t));np.testing.assert_array_equal(found,expected)
            rows.append(dict(session=session,camera=cam,target=obj,frame=frame,source=len(a.features),queries=len(queries),
                             packet_sha256=sha,original_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
                             build_ms=dict(cpu=1000*build_cpu,cuda=1000*build_gpu),timings_ms=times))
out=Path(__file__).parent/'sensor-benchmark.json'
out.write_text(json.dumps(rows,indent=2)+'\n')
print('pairs',len(rows),'queries',sum(r['queries'] for r in rows))
for tag in ('cpu','cuda'):
    print(tag,'median of per-pair median (ms)',float(np.median([np.median(r['timings_ms'][tag]) for r in rows])))
