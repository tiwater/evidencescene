from pathlib import Path
from zipfile import ZipFile
import numpy as np, torch,json,cv2
from learn import load_model,crop,SIDE
root=Path.home()/'.cache/evidencescene-colab'
model=load_model(Path.home()/'.cache/torch/hub')
def test(a,b):
    if a is None or b is None:return None
    flow,cert=model.match(torch.stack([a[0],b[0]]),torch.stack([b[0],a[0]]))
    pos=((flow[...,2:]+1)*SIDE/2-.5).cpu().numpy();prob=cert.cpu().numpy()
    uv=a[3];px=np.rint(uv*a[2]+a[1]).astype(int).clip(0,SIDE-1)
    dest=pos[0,px[:,1],px[:,0]]
    q=np.rint(dest).astype(int).clip(0,SIDE-1)
    h,w=b[4].shape
    xy=np.rint((dest-b[1])/b[2]).astype(int);x,y=xy.T
    ok=(x>=0)&(x<w)&(y>=0)&(y<h)&(b[4][y.clip(0,h-1),x.clip(0,w-1)]!=0)
    cycle=np.linalg.norm(pos[1,q[:,1],q[:,0]]-px,axis=1)/a[2]
    prob=np.minimum(prob[0,px[:,1],px[:,0]],prob[1,q[:,1],q[:,0]])
    return list(map(int,[len(uv),ok.sum(),(ok&(cycle<1.5)).sum(),(ok&(cycle<1.5)&(prob>.4)).sum()])),np.round(np.percentile(prob,[25,50,75]),3).tolist()
for d in sorted((root/'dense-material-links').glob('dex*')):
 for f in sorted((d/'matches').rglob('*.gz')):
    import gzip
    gaps=json.loads(gzip.decompress(f.read_bytes()))['gaps']
    if len(gaps)<8:continue
    i=gaps[0]['frame']; j=max(int(k) for k in gaps[0]['views'])
    action,cam=f.parents[1].name,f.parent.name;obj=int(f.name.split('.')[0])
    with ZipFile(next((root/d.name/'inputs').glob(action+'-'+cam+'*'))) as z:
        a,b=crop(z,j,obj),crop(z,i,obj)
        print(action,cam[-4:],obj,i,j,'same',test(a,a),'gap',test(a,b))
