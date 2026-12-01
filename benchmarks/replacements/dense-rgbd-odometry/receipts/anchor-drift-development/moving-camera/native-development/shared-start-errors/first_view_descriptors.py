"""Recover motion directly from measured first-view material using GPU descriptors and held-out bearings."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
import torch


@dataclass
class Features:
    pixels: np.ndarray
    depth: np.ndarray
    descriptors: torch.Tensor


def target_features(model, rgb, depth, mask, turns):
    u8 = mask.astype(np.uint8)
    x,y,w,h = cv2.boundingRect(u8)
    if min(w,h)<6:
        return []
    inside = cv2.erode(u8,np.ones((3,3),np.uint8))
    size = 224
    scale = size/(max(w,h)+20)
    offset = (size-1)/2 - scale*np.array([x+(w-1)/2,y+(h-1)/2])
    affine = np.column_stack((np.eye(2)*scale,offset))
    crop = cv2.warpAffine(rgb,affine,(size,size))
    batch = np.stack([np.rot90(crop,t) for t in turns])
    tensors = torch.from_numpy(batch).permute(0,3,1,2).to(model.dev,dtype=torch.float32)/255
    banks = []
    for t,features in zip(turns,model.detectAndCompute(tensors),strict=True):
        uv = features['keypoints'].cpu().numpy()
        for _ in range(t):
            uv = np.column_stack((size-1-uv[:,1],uv[:,0]))
        uv = (uv-offset)/scale
        ix,iy = np.rint(uv).astype(int).T
        keep = (ix>=1)&(iy>=1)&(ix<mask.shape[1]-1)&(iy<mask.shape[0]-1)
        keep &= inside[iy.clip(0,mask.shape[0]-1),ix.clip(0,mask.shape[1]-1)]!=0
        ix,iy = ix[keep],iy[keep]
        samples = np.stack([depth[iy+dy,ix+dx] for dy in (-1,0,1) for dx in (-1,0,1)],axis=1)
        # Require the central range and five coherent native target returns.
        z = depth[iy,ix].astype(float)
        coherent = np.sum((samples>=80)&(samples<=4500)&(np.abs(samples-z[:,None])<=15),axis=1)
        z[(coherent<5)|(z<80)|(z>4500)] = 0
        banks.append(Features(uv[keep],z*.001,features['descriptors'][torch.from_numpy(keep).to(model.dev)]))
    return banks


def pair(a,b):
    if min(len(a.pixels),len(b.pixels))<2:
        return np.empty(0,int),np.empty(0,int)
    s = a.descriptors @ b.descriptors.T
    vals, ids = torch.topk(s,2,dim=1)
    index = torch.arange(len(a.pixels),device=s.device)
    match = (s.argmax(0)[ids[:,0]]==index)&(vals[:,0]>=.75)&((1-vals[:,0])<=.75*(1-vals[:,1]))
    return index[match].cpu().numpy(),ids[:,0][match].cpu().numpy()


def apply(p,xyz):
    return xyz@p[:3,:3].T+p[:3,3]


def errors(p,xyz,uv,k):
    xyz = apply(p,xyz)
    projected = xyz@k.T
    xy = projected[:,:2]/np.maximum(projected[:,2:],1e-8)
    return np.where(xyz[:,2]>.05,np.linalg.norm(xy-uv,axis=1),np.inf)


def rotation_distance(a,b):
    return math.degrees(math.acos(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1)))


def agreement(a,b,center):
    return rotation_distance(a,b)<=8 and np.linalg.norm(apply(a,center)-apply(b,center))<=.010


def fit(points,uv,k):
    ok,rot,tr,indices = cv2.solvePnPRansac(points,uv,k,None,iterationsCount=160,
                                            reprojectionError=2.,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
    if not ok or indices is None or len(indices)<6:
        return None
    picked=indices.ravel()
    rot,tr=cv2.solvePnPRefineLM(points[picked],uv[picked],k,None,rot,tr)
    pose=np.eye(4)
    pose[:3,:3]=cv2.Rodrigues(rot)[0]
    pose[:3,3]=tr.ravel()
    return pose


def estimate(source,dest,z,anchor,k,baseline):
    valid=z>0
    source,dest,z,anchor = source[valid],dest[valid],z[valid],anchor[valid]
    cells=np.floor(anchor/6).astype(int)
    fold=(cells[:,0]+cells[:,1])%2
    xyz=np.column_stack((source,np.ones(len(source))))@np.linalg.inv(k).T*z[:,None]
    if min(np.count_nonzero(fold==0),np.count_nonzero(fold==1))<8:
        return 'too_few_ranges',None
    fits,medians,improvements=[],[],[]
    for n in (0,1):
        use=fold==n
        if (len(np.unique(cells[use],axis=0))<4 or
            min(np.linalg.eigvalsh(np.cov(v[use].T))[0] for v in (source,dest))<9):
            return 'insufficient_spread',None
        proposal=fit(xyz[use],dest[use],k)
        if proposal is None:
            return 'no_fit',None
        e=errors(proposal,xyz[~use],dest[~use],k)
        med=float(np.median(e))
        if med>1.5 or np.mean(e<=2)<.75:
            return 'opposite_fold_rejected',None
        be=errors(baseline,xyz[~use],dest[~use],k)
        improvements.append(float(np.median(np.minimum(be,1e4)))-med)
        medians.append(med)
        fits.append(proposal)
    center=xyz.mean(axis=0)
    if not agreement(*fits,center):
        return 'folds_disagree',None
    pose=fits[np.argmin(medians)]
    return 'supported',dict(pose=pose,quality=max(medians),improvement=min(improvements),center=center)


def challenge(first,current,k,baseline):
    if not first or not current:
        return dict(result='no_features',matches=0)
    b=current[0]
    matched=[pair(a,b) for a in first]
    source=max(range(len(first)),key=lambda t:len(matched[t][0]))
    a=first[source]
    i,j=matched[source]
    base=dict(matches=len(i),quarter_turn=source)
    if len(i)<16:
        return dict(**base,result='too_few_matches')
    s,t=a.pixels[i],b.pixels[j]
    forward,f=estimate(s,t,a.depth[i],s,k,baseline)
    reverse,r=estimate(t,s,b.depth[j],s,k,np.linalg.inv(baseline))
    base.update(forward=forward,reverse=reverse)
    if r:
        r['center']=apply(r['pose'],r['center'])
        r['pose']=np.linalg.inv(r['pose'])
    proposals=[v for v in (f,r) if v is not None]
    if not proposals:
        return dict(**base,result='unresolved')
    if f and r and not all(agreement(f['pose'],r['pose'],c['center']) for c in proposals):
        return dict(**base,result='directions_disagree')
    best=min(proposals,key=lambda v:v['quality'])
    if min(v['improvement'] for v in proposals)<1.5:
        return dict(**base,result='insufficient_gain',fit=best['pose'].tolist())
    return dict(**base,result='replace',fit=best['pose'].tolist())
