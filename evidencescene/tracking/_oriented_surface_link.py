"""Register measured target shape, including depth-backed silhouette edges."""
import cv2
import cupy as cp
import numpy as np

from ._multiview_registration import lift, transform


class OrientedSurface:
    def __init__(self, frame):
        self.ready = False
        m = np.uint8(frame.mask > 0)
        depth = frame.depth_mm.astype(np.float32)*.001
        k = frame.intrinsics
        x, y, w, h = cv2.boundingRect(m)
        if min(w,h) < 8:
            return
        left, top = max(0,x-5), max(0,y-5)
        cut=np.s_[top:y+h+5,left:x+w+5]
        m, depth = m[cut], depth[cut]
        self.k=k.copy()
        self.k[:2,2]-=[left,top]
        h,w=m.shape
        gy,gx=np.indices(m.shape)
        grid=np.dstack(((gx-self.k[0,2])/self.k[0,0]*depth,(gy-self.k[1,2])/self.k[1,1]*depth,depth))
        # Average normals in locally continuous measured patches.
        a=grid[2:-2,4:]-grid[2:-2,:-4];b=grid[4:,2:-2]-grid[:-4,2:-2]
        n=np.cross(a,b)
        z=depth[2:-2,2:-2]
        good=(cv2.erode(m,np.ones((5,5),np.uint8))[2:-2,2:-2]>0)&(z>0)
        for side in (depth[2:-2,4:],depth[2:-2,:-4],depth[4:,2:-2],depth[:-4,2:-2]):
            good &= (side>0)&(abs(side-z)<.012)
        normal=np.zeros_like(grid)
        normal[2:-2,2:-2]=n*good[:,:,None]/np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-9)
        sy,sx=np.nonzero(good)
        sy,sx=sy+2,sx+2
        # For a real occluding contour, a point just outside the mask is
        # farther than the measured surface. An intervening hand fails this test.
        outline=cv2.GaussianBlur(m.astype(np.float32),(7,7),1.4)
        dy,dx=np.gradient(outline);ey,ex=np.nonzero(m-cv2.erode(m,np.ones((3,3),np.uint8)))
        d=np.column_stack((dx[ey,ex],dy[ey,ex]))
        d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-6)
        pos=np.column_stack((ex,ey))
        u,v=np.rint(pos+2*d).astype(int).T
        ou,ov=np.rint(pos-3*d).astype(int).T
        u,ou=u.clip(0,w-1),ou.clip(0,w-1);v,ov=v.clip(0,h-1),ov.clip(0,h-1)
        zin=depth[v,u]
        use=(m[v,u]>0)&(m[ov,ou]==0)&(zin>0)&(depth[ov,ou]>zin+.01)
        euv=pos[use];ed=lift(euv,zin[use],self.k)
        en=np.zeros_like(ed)
        en[:,:2]=d[use]*self.k.diagonal()[:2]/ed[:,2:]
        en[:,2]=-(en[:,:2]*ed[:,:2]).sum(1)/ed[:,2]
        en/=np.maximum(np.linalg.norm(en,axis=1,keepdims=True),1e-8)
        self.sets=[]
        for pts,ns,uv in ((grid[sy,sx],normal[sy,sx],np.column_stack((sx,sy))),(ed,en,euv)):
            cell=(uv+[left,top])//4
            _,ix=np.unique(cell,axis=0,return_index=True)
            if len(ix)>500:ix=ix[np.linspace(0,len(ix)-1,500,dtype=int)]
            held=(cell[ix,0]+2*cell[ix,1])%3==0
            parts=[]
            for portion in (~held,held):
                loc=ix[portion];cloud=pts[loc]
                parts.append((cloud,ns[loc]))
            self.sets.append(parts)
        self.ready=len(self.sets[0][0][0])>=12
        if self.ready:
            self.center = np.median(self.sets[0][0][0], axis=0)
            self.device = []
            for held in (0, 1):
                stacked = [np.column_stack((q[held][0], q[held][1], np.full(len(q[held][0]), kind)))
                           for kind, q in enumerate(self.sets)]
                self.device.append(cp.asarray(np.vstack(stacked), dtype=cp.float32))


_NEAREST = cp.RawKernel(r"""
extern "C" __global__ void match(const float* src, int n, const float* dst, int m,
 const float* P, const float* c, float* rows) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if (i>=n) return;
 const float* a=src+7*i; float* row=rows+i*7;
 for(int k=0;k<7;k++) row[k]=0;
 float p[3],normal[3];
 for(int k=0;k<3;k++) {
  const float* r=P+4*k;
  p[k]=r[0]*a[0]+r[1]*a[1]+r[2]*a[2]+r[3];
  normal[k]=r[0]*a[3]+r[1]*a[4]+r[2]*a[5];
 }
 float limit=(a[6]==0.f?.016f:.012f),nearest=limit*limit; int found=-1;
 for(int j=0;j<m;j++) {
  const float* b=dst+7*j;
  if(a[6]!=b[6])continue;
  float x=p[0]-b[0],y=p[1]-b[1],z=p[2]-b[2],d=x*x+y*y+z*z;
  if(d<nearest){nearest=d;found=j;}
 }
 if(found<0)return;
 const float* b=dst+7*found; const float* g=b+3;
 if(fabsf(normal[0]*g[0]+normal[1]*g[1]+normal[2]*g[2])<=.65f)return;
 float scale=(a[6]==0.f?.003f:.0025f);
 float x=p[0]-c[0],y=p[1]-c[1],z=p[2]-c[2];
 row[0]=(y*g[2]-z*g[1])/scale;row[1]=(z*g[0]-x*g[2])/scale;row[2]=(x*g[1]-y*g[0])/scale;
 for(int k=0;k<3;k++)row[k+3]=g[k]/scale;
 row[6]=((p[0]-b[0])*g[0]+(p[1]-b[1])*g[1]+(p[2]-b[2])*g[2])/scale;
}
""","match")


def constraints(source, target, pose, held, center):
    a, b = source.device[int(held)], target.device[int(held)]
    if not len(a) or not len(b):
        return None
    result = cp.empty((len(a), 7), cp.float32)
    _NEAREST(((len(a)+127)//128,), (128,), (
        a, np.int32(len(a)), b, np.int32(len(b)), cp.asarray(pose, dtype=cp.float32, order="C"),
        cp.asarray(center, dtype=cp.float32), result))
    rows = result.get().astype(np.float64)
    rows = rows[np.any(rows[:, 3:6], axis=1)]
    if not len(rows):
        return None
    return rows[:, :6], rows[:, 6], len(rows)/len(a)


def solve(a,b,seed):
    pose=seed.copy()
    for _ in range(8):
        center=pose[:3,:3]@a.center+pose[:3,3]
        f=constraints(a,b,pose,False,center)
        if f is None:return None
        reverse=constraints(b,a,np.linalg.inv(pose),False,np.linalg.solve(pose[:3,:3],center-pose[:3,3]))
        if reverse is None:return None
        jr,rr,_=reverse
        rotation=pose[:3,:3].T
        j=np.vstack((f[0],np.column_stack((-jr[:,:3]@rotation,-jr[:,3:]@rotation))))
        r=np.r_[f[1],rr]
        weight=(1+r*r)**-.5
        normal=j.T@(j*weight[:,None]);rhs=j.T@(r*weight)
        if np.linalg.matrix_rank(normal)<6:return None
        step=-np.linalg.solve(normal+1e-5*np.eye(6),rhs)
        if np.linalg.norm(step[:3])>.35 or np.linalg.norm(step[3:])>.020:return None
        rot=cv2.Rodrigues(step[:3])[0]
        pose[:3,3]=rot@(pose[:3,3]-center)+center+step[3:]
        pose[:3,:3]=rot@pose[:3,:3]
        if np.linalg.norm(step[:3])<.002 and np.linalg.norm(step[3:])<.0002:break
    fit_cost=0.
    for x,y,P in ((a,b,pose),(b,a,np.linalg.inv(pose))):
        fit=constraints(x,y,P,False,P[:3,:3]@x.center+P[:3,3])
        if fit is None:return None
        fit_cost+=np.minimum(abs(fit[1]),3).mean()+1-fit[2]
    return pose, fit_cost


def validate(a,b,pose):
    checks=[]
    for x,y,P in ((a,b,pose),(b,a,np.linalg.inv(pose))):
        out=constraints(x,y,P,True,P[:3,:3]@x.center+P[:3,3])
        if out is None:return None
        j,r,ratio=out
        if len(r)<12 or np.linalg.matrix_rank(j)<6:return None
        cov=np.linalg.inv(j.T@j)
        angle=np.rad2deg(np.sqrt(max(0,np.linalg.eigvalsh(cov[:3,:3])[-1])))
        trans=1000*np.sqrt(max(0,np.linalg.eigvalsh(cov[3:,3:])[-1]))
        if angle>6 or trans>6 or ratio<.35 or (abs(r)<2).mean()<.8:return None
        checks.append(dict(coverage=float(ratio),validation_points=len(r),rotation_sd_deg=float(angle),center_sd_mm=float(trans)))
    return checks


def shape_link(previous,current,guess=None):
    a,b=OrientedSurface(previous),OrientedSurface(current)
    if not a.ready or not b.ready:return None
    translation=b.center-a.center
    if np.linalg.norm(translation)>.10:return None
    seeds=[] if guess is None else [guess]
    for fraction in (0.,1.):
        seed=np.eye(4);seed[:3,3]=translation*fraction;seeds.append(seed)
    from ._rectilinear_pose import rectangles, face_link
    rectangle=face_link(rectangles(previous),rectangles(current),np.eye(4) if guess is None else guess)
    if rectangle is not None:
        seeds.append(rectangle)
    fits=[r for p in seeds if (r:=solve(a,b,p)) is not None]
    if not fits:return None
    fits.sort(key=lambda r:r[1])
    pose,cost=fits[0]
    checks=validate(a,b,pose)
    if checks is None:return None
    if len(fits)>1 and fits[1][1]<cost+.1 and np.trace(pose[:3,:3].T@fits[1][0][:3,:3])<1+2*np.cos(.2):
        return None
    return pose,dict(method="held_out_oriented_depth_surfaces",source_hash=previous.evidence_hash,
                     target_hash=current.evidence_hash,forward=checks[0],reverse=checks[1],
                     source_center=a.center.tolist(), target_center=b.center.tolist(),
                     radius_m=float(np.percentile(np.linalg.norm(a.sets[0][0][0]-a.center,axis=1),90)))
