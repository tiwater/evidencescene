"""Reinitialize an independent measured object map at regular trusted observations."""
from pathlib import Path
import hashlib,json,gzip,cv2,numpy as np
from zipfile import ZipFile
from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
c=Path.home()/'.cache/evidencescene-colab';out=Path(__file__).parent
def process(cohort,local,act,cam,tid):
 plan=next(v for v in json.loads((c/cohort/'plan.json').read_text()) if (v['session'],v['camera'])==(act,cam))
 path=c/cohort/'inputs'/plan['filename'];prefix=Path(plan['subject'])/act/cam/(str(tid)+'.json.gz')
 base,grasp=[json.loads(gzip.decompress((c/local/'results'/side/prefix).read_bytes()))['poses'] for side in ('control','candidate')]
 anchors=[i for i,p in enumerate(base) if p is not None and i and i%8==0]
 anchors+= [i for i,(b,p) in enumerate(zip(base,grasp)) if b is None and p is not None and (not i or grasp[i-1] is None or base[i-1] is not None)]
 with ZipFile(path) as z:
  k=np.array(json.loads(z.read('camera.json'))['intrinsics']); tracks={}
  for a in sorted(set(anchors)):
   tracker=MultiviewRgbdBackend(device='cuda')
   # Test the raw local map, independent of the global shape and motion hypotheses.
   tracker._motion_hypotheses=None
   poses=[];origin=None
   try:
    for i in range(a,len(base)):
     def im(n,e):return cv2.imdecode(np.frombuffer(z.read(f'{n}/{i:06}.{e}'),np.uint8),-1)
     rgb=cv2.cvtColor(im('rgb','jpg'),cv2.COLOR_BGR2RGB);depth=im('depth','png');mask=im('seg','png')==tid
     h=hashlib.sha256(f'{i:06}'.encode());[h.update(x) for x in (rgb,depth,mask)];t=1000000000+i*33333333
     f=RegisteredBundleTrackInput(('dexycb',path.stem.rsplit('-',1)[1],'cam','epoch','color','rgbd',tid),t,t,rgb,depth,mask,k,h.hexdigest())
     record=tracker.track_registered(f);p=record['camera_from_object']
     if i==a:
      if p is None or tracker._awaits_measured_link:break
      origin=np.linalg.solve(p,grasp[a])
     poses.append(None if p is None else (np.array(p)@origin).tolist())
   finally:tracker.close()
   tracks[a]=poses
 (out/f'local-submaps-{act}-{cam}-{tid}.json.gz').write_bytes(gzip.compress(json.dumps(tracks).encode(),mtime=0))
 print(act,cam,tid,[(k,sum(x is not None for x in v)) for k,v in tracks.items()],flush=True)
for group,local,act,cam,tid in [
 ('dex-integrated-recovery','local-dex-hand-fresh','20200813_154304','932122062010',15),
 ('dex-integrated-recovery','local-dex-hand-fresh','20200813_155633','841412060263',20),
 ('dex-sparse-origin','local-dex-hand-grasps','20200813_155058','932122061900',18),
 ('dex-sparse-origin','local-dex-hand-grasps','20200813_155356','840412060917',20)]:
 process(group,local,act,cam,tid)
