"""Supply an RGB-D pose on gaps when two bounded reference views agree."""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from first_view_descriptors import agreement,apply,challenge,target_features


@dataclass
class View:
    index: int
    pose: np.ndarray
    roots: frozenset
    rgb: np.ndarray
    depth: np.ndarray
    mask: np.ndarray
    banks: list | None = None

    def features(self,model):
        if self.banks is None:
            self.banks=target_features(model,self.rgb,self.depth,self.mask,(0,1,2,3))
        return self.banks


class GapRecovery:
    def __init__(self,model):
        self.model=model
        self.first=None
        self.last=None
        self.spaced=deque(maxlen=7)

    def retain(self,i,pose,roots,rgb,depth,mask):
        material=View(i,pose,roots,rgb,depth,mask)
        if self.first is None:
            self.first=material
        if not self.spaced or i-self.spaced[-1].index>=4:
            self.spaced.append(material)
        self.last=material

    def update(self,i,rgb,depth,mask,k,primary):
        if primary is not None:
            self.retain(i,np.asarray(primary),frozenset(),rgb,depth,mask)
            return dict(result='primary')
        if self.first is None:
            return dict(result='no_reference')
        y,x=np.nonzero((cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0)&(depth>=80)&(depth<=4500))
        if len(y)<18:
            return dict(result='insufficient_current_range')
        xyz=(np.c_[x,y,np.ones(len(x))]@np.linalg.inv(k).T)*(depth[y,x,None]*.001)
        center=np.median(xyz,axis=0)
        current=target_features(self.model,rgb,depth,mask,(0,))
        references={v.index:v for v in [self.first,*self.spaced,self.last]}
        supports=[]
        attempts=[]
        for v in references.values():
            cv2.setRNGSeed(0)
            obs=challenge(v.features(self.model),current,k,np.eye(4))
            attempts.append(dict(source=v.index,matches=obs['matches'],status=obs['result']))
            if obs['result'] in ('replace','insufficient_gain'):
                supports.append((np.array(obs['fit'])@v.pose,v,obs['matches']))
        pairs=[]
        for n,(a,va,ma) in enumerate(supports):
            for b,vb,mb in supports[n+1:]:
                if (abs(va.index-vb.index)<3 or (va.roots and vb.roots) or
                    va.index in vb.roots or vb.index in va.roots):
                    continue
                if not agreement(a,b,apply(np.linalg.inv(b),center)):
                    continue
                # Favor two measured sources, then their weaker correspondence count.
                rank=(not va.roots and not vb.roots,min(ma,mb),max(ma,mb))
                selected=a if (not va.roots,ma)>=(not vb.roots,mb) else b
                pairs.append((rank,selected,va,vb))
        if not pairs:
            return dict(result='no_agreeing_pair',attempts=attempts)
        _,pose,va,vb=max(pairs,key=lambda v:v[0])
        roots=frozenset([va.index,vb.index])|va.roots|vb.roots
        if not (va.roots or vb.roots):
            self.retain(i,pose,roots,rgb,depth,mask)
        return dict(result='supplement',pose=pose.tolist(),support=[va.index,vb.index],roots=sorted(roots),attempts=attempts)
