from pathlib import Path
import numpy as np,gzip,json,io,tarfile,yaml
from score_dex_pair import polar_so3,MODELS
from audit_development_poses import independent_score
c=Path.home()/'.cache/evidencescene-colab';out=Path(__file__).parent;rows=[]
for p in sorted(out.glob('local-submaps-*.json.gz')):
 key=p.name.removeprefix('local-submaps-').removesuffix('.json.gz');act,cam,tid=key.split('-');tid=int(tid);fresh=act in ('20200813_154304','20200813_155633')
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
 print(act,cam,tid,'parent',score(primary));row=dict(key=key,parent=score(primary),maps={})
 for idx,poses in json.loads(gzip.decompress(p.read_bytes())).items():
  a=int(idx); variants={name:list(primary) for name in ('measured','oracle_centroid','oracle_seed')}
  for j,x in enumerate(poses):
   if x is None or primary[a+j] is not None:continue
   P=polar_so3(x); variants['measured'][a+j]=P
   physical_seed=primary[a]@np.linalg.solve(primary[0],refs[0])
   center=np.r_[mesh.mean(0),1.]
   diff=((refs[a]-physical_seed)@center)[:3]
   corrected=primary[a].copy();corrected[:3,3]+=diff
   local=P@np.linalg.inv(primary[a])
   variants['oracle_centroid'][a+j]=local@corrected
   variants['oracle_seed'][a+j]=local@refs[a]@np.linalg.solve(refs[0],primary[0])
  stats={k:score(v) for k,v in variants.items()};row['maps'][idx]=stats
  if stats['measured']['published']>row['parent']['published']:print(idx,{k:(round(v['auc'],4),v['published'],v['over90']) for k,v in stats.items()})
 rows.append(row)
(out/'local-submaps-scores.json').write_text(json.dumps(rows,indent=2))
