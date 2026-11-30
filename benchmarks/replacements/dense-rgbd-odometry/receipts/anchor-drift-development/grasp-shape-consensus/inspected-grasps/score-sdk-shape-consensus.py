from pathlib import Path
import numpy as np,gzip,json,io,tarfile,yaml
from score_dex_pair import polar_so3,MODELS
from audit_development_poses import independent_score
c=Path.home()/'.cache/evidencescene-colab';out=Path(__file__).parent;rows=[]
for p in sorted(out.glob('sdk-shape-consensus-*.json.gz')):
 key=p.name.removeprefix('sdk-shape-consensus-').removesuffix('.json.gz');act,cam,tid=key.split('-');tid=int(tid);fresh=act in ('20200813_154304','20200813_155633')
 data=c/('dex-integrated-recovery' if fresh else 'dex-sparse-origin')
 sdk=c/('local-dex-hand-fresh' if fresh else 'local-dex-hand-grasps')
 clip=next(v for v in json.loads((data/'plan.json').read_text()) if (v['session'],v['camera'])==(act,cam))
 mesh=np.loadtxt(data/'models'/MODELS[tid-1]/'points.xyz')
 refs=[]
 with tarfile.open(data/'data'/clip['subject']/(act+'.tar')) as t:
  meta=yaml.safe_load(t.extractfile('meta.yml'));slot=meta['ycb_ids'].index(tid)
  for i in range(meta['num_frames']):
   with np.load(io.BytesIO(t.extractfile(f'{cam}/labels_{i:06}.npz').read())) as blob:refs.append(polar_so3(np.vstack((blob['pose_y'][slot],[0,0,0,1]))))
 f=Path(clip['subject'])/act/cam/(str(tid)+'.json.gz')
 primary=[polar_so3(x) for x in json.loads(gzip.decompress((sdk/'results/candidate'/f).read_bytes()))['poses']]
 score=lambda v:independent_score(v,refs,mesh)
 output=json.loads(gzip.decompress(p.read_bytes()))
 candidate=[polar_so3(x) for x in output['poses']]
 A,B=score(primary),score(candidate)
 extra=[]
 for i,(a,b) in enumerate(zip(primary,candidate)):
  if i and a is None and b is not None:
   obj=b@np.linalg.solve(candidate[0],refs[0])
   center=np.linalg.norm((obj-refs[i])[:3]@np.r_[mesh.mean(0),1.])
   degree=np.degrees(np.arccos(np.clip((np.trace(obj[:3,:3].T@refs[i][:3,:3])-1)/2,-1,1)))
   extra.append(dict(index=i,centroid_mm=1000*center,rotation_deg=degree))
 print(key,A,B, 'new >100mm',sum(v['centroid_mm']>100 for v in extra))
 rows.append(dict(key=key,prior=A,candidate=B,extra=extra))
(out/'sdk-shape-consensus-scores.json').write_text(json.dumps(rows,indent=2))
