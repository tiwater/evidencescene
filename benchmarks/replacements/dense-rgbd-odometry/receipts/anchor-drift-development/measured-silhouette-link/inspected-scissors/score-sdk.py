from pathlib import Path
import json,numpy as np
from scipy.spatial.transform import Rotation
from score_dex_pair import polar_so3
c=Path.home()/'.cache/evidencescene-colab'
p=c/'multiview-bearing-study'
t=c/'spatial-transfer/data/truth/004_007_024_037_040_052';truth=[]
for f in sorted(t.glob('[0-9]*.json')):
 rows=[r for r in json.loads(f.read_text())['objects'] if r['class']=='037_scissors']
 if not rows:truth.append(None);continue
 v=np.array(rows[0]['pose_transform_permuted']).T.copy();v[:3,:3]=v[:3,:3]@[[0,0,1],[1,0,0],[0,-1,0]];v[:3,3]/=100;truth.append(polar_so3(v))
import tarfile,gzip,hashlib
from audit_development_poses import independent_score
obj='037_scissors';scene=t.name
arc=Path('/home/hugh/tc/ticos-edge/artifacts/public-benchmark-ycbm-20261029/ycb_models_aligned_cm.tar.gz')
with tarfile.open(arc) as tar:raw=tar.extractfile('ycb_models_aligned_cm/'+obj+'/google_16k/textured.obj').read()
mesh=np.array([line.split()[1:4] for line in raw.splitlines() if line.startswith(b'v ')],dtype=float)/100
data={};base=c/'cloud-combined-moving/returned/results'
for name,path in [('candidate',p/'sdk'/scene/(obj+'.json.gz')),('previous',base/'candidate'/scene/(obj+'.json.gz')),('native',base/'control'/scene/(obj+'.json.gz'))]:
 b=path.read_bytes();scores=independent_score(json.loads(gzip.decompress(b))['poses'],truth,mesh);print(name,scores)
 data[name]=dict(**scores,raw_sha256=hashlib.sha256(b).hexdigest())
official=next(r for r in json.loads((c/'cloud-combined-moving/scored'/scene/'paired-score.json').read_text()) if r['object']==obj)
for k,arm in [('previous','candidate'),('native','control')]:
 assert abs(official[arm]['auc']-data[k]['auc'])<1e-10 and official[arm]['published']==data[k]['published']
hull=json.loads((p/(obj+'-hull.json')).read_text())
data['silhouette_only_diagnostic']=independent_score(hull['poses'],truth,mesh)
(p/'inspected-scores.json').write_text(json.dumps(data,indent=2))
