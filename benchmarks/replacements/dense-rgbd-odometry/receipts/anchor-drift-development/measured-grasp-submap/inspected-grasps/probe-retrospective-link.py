"""Can the current observation be registered against a bounded buffer of past observations?"""
from pathlib import Path
import hashlib,json,gzip,cv2,numpy as np
from zipfile import ZipFile
from scipy.spatial.transform import Rotation
from evidencescene.tracking import MultiviewRgbdBackend
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput

c=Path.home()/'.cache/evidencescene-colab'
out=Path(__file__).parent
def process(cohort,local,act,cam,tid):
    plan=next(v for v in json.loads((c/cohort/'plan.json').read_text()) if (v['session'],v['camera'])==(act,cam))
    path=c/cohort/'inputs'/plan['filename']
    prefix=Path(plan['subject'])/act/cam/(str(tid)+'.json.gz')
    base=json.loads(gzip.decompress((c/local/'results/control'/prefix).read_bytes()))['poses']
    output=list(base)
    seeds={}
    evidence={}
    with ZipFile(path) as z:
        k=np.array(json.loads(z.read('camera.json'))['intrinsics'])
        def run(start,indices):
            tracker=MultiviewRgbdBackend(device='cuda')
            tracker._motion_hypotheses=None
            result={}
            try:
                for n,i in enumerate(indices):
                    def im(v,ext):
                        return cv2.imdecode(np.frombuffer(z.read(f'{v}/{i:06}.{ext}'),np.uint8),-1)
                    rgb=cv2.cvtColor(im('rgb','jpg'),cv2.COLOR_BGR2RGB)
                    depth=im('depth','png')
                    mask=im('seg','png')==tid
                    h=hashlib.sha256(f'{i:06}'.encode())
                    for a in (rgb,depth,mask):h.update(a)
                    t=1000000000+n*33333333
                    f=RegisteredBundleTrackInput(('dexycb',path.stem.split('-')[-1],'cam','epoch','color','rgbd',tid),t,t,rgb,depth,mask,k,h.hexdigest())
                    pose=tracker.track_registered(f)['camera_from_object']
                    if i==start and (pose is None or tracker._awaits_measured_link):break
                    if pose is not None:result[i]=np.array(pose)
            finally:tracker.close()
            return result
        for a in range(1,len(base)):
            if base[a] is not None or output[a] is not None:continue
            good=[i for i in range(max(0,a-16),a) if base[i] is not None]
            if len(good)<3 or (a-good[-1]-1)%3:continue
            rev=run(a,range(a,good[0]-1,-1))
            links=[(i,rev[a]@np.linalg.solve(rev[i],base[i])) for i in good if i in rev]
            if not links:continue
            z0=cv2.imdecode(np.frombuffer(z.read(f'depth/{a:06}.png'),np.uint8),-1)
            seg=cv2.imdecode(np.frombuffer(z.read(f'seg/{a:06}.png'),np.uint8),-1)
            y,x=np.nonzero((seg==tid)&(z0>0))
            if not len(y):continue
            d=np.median(z0[y,x])*.001
            center=np.array([(np.median(x)-k[0,2])*d/k[0,0],(np.median(y)-k[1,2])*d/k[1,1],d,1])
            ranked=[]
            for i,p in links:
                q=np.linalg.solve(p,center)
                support=[j for j,qj in links if np.linalg.norm(((qj-p)@q)[:3])<=.012 and Rotation.from_matrix(qj[:3,:3]@p[:3,:3].T).magnitude()<=np.deg2rad(12)]
                ranked.append((len(support),max(support)-min(support),i,p,support))
            count,span,i,seed,support=max(ranked,key=lambda r:r[:3])
            evidence[a]=dict(available=len(links),inliers=count,span=span,support=support)
            if count<3 or span<3 or count*2<len(links):continue
            fwd=run(a,range(a,len(base)))
            if not fwd:continue
            gauge=np.linalg.solve(fwd[a],seed)
            for j,m in fwd.items():
                if output[j] is None:output[j]=(m@gauge).tolist()
            seeds[a]=[seed.tolist(),support]
    dest=out/f'retrospective-map-{act}-{cam}-{tid}.json.gz'
    dest.write_bytes(gzip.compress(json.dumps(dict(poses=output,evidence=evidence,seeds=seeds)).encode(),mtime=0))
    print(act,cam,tid,'additional',sum(x is not None for x in output)-sum(x is not None for x in base),'links',evidence,flush=True)
for group,local,act,cam,tid in [
 ('dex-integrated-recovery','local-dex-hand-fresh','20200813_154304','932122062010',15),
 ('dex-integrated-recovery','local-dex-hand-fresh','20200813_155633','841412060263',20),
 ('dex-sparse-origin','local-dex-hand-grasps','20200813_155058','932122061900',18),
 ('dex-sparse-origin','local-dex-hand-grasps','20200813_155356','840412060917',20)]:
 process(group,local,act,cam,tid)
