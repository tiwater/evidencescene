"""Test causal learned query tracks as bounded, depth-checked raw-view anchors."""
from dataclasses import dataclass
import os

import cv2
import numpy as np
import torch
from tapnet.torch.tapir_model import TAPIR

from ._multiview_registration import lift,transform


@dataclass
class Queries:
    canonical: np.ndarray
    features: object
    context: list
    age: int = 0


class OnlinePointAnchors:
    def __init__(self):
        self.model=TAPIR(pyramid_level=1,use_casual_conv=True)
        self.model.load_state_dict(torch.load(os.environ["EVIDENCESCENE_TAPIR_CHECKPOINT"],
                                              map_location="cpu",weights_only=True))
        self.model=self.model.cuda().eval()
        self.banks=[]
        self.missing=0

    def initialize(self,frames,grids,rgb,mask,z,k,pose):
        corners=cv2.goodFeaturesToTrack(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),48,.002,9,mask=mask)
        if corners is None:
            return None
        xy=corners[:,0]
        x,y=np.rint(xy).astype(int).T
        keep=z[y,x]>0
        if keep.sum()<14:
            return None
        xy=xy[keep]
        coords=np.column_stack((np.zeros(len(xy)),xy[:,1],xy[:,0])).astype(np.float32)
        features=self.model.get_query_features(frames,is_training=False,
                                               query_points=torch.from_numpy(coords)[None].cuda(),feature_grids=grids)
        ctx=self.model.construct_initial_causal_state(len(xy),len(features.resolutions)-1)
        ctx=[{key:value.to("cuda") for key,value in block.items()} for block in ctx]
        return Queries(transform(lift(xy,z[y[keep],x[keep]],k),np.linalg.inv(pose)),features,ctx)

    def proposal(self,bank,uv,visible,mask,z,k,pose,fit):
        h,w=mask.shape
        x,y=np.rint(uv).astype(int).T
        keep=visible & (x>=0)&(y>=0)&(x<w)&(y<h)
        x,y=x.clip(0,w-1),y.clip(0,h-1)
        keep &= (mask[y,x]>0)&(z[y,x]>0)
        idx=np.flatnonzero(keep)
        if len(idx)<14:
            return None
        # A fixed subset of query identities verifies the pose from other identities.
        train,test=idx[idx%3!=0],idx[idx%3==0]
        if len(train)<9 or len(test)<4:
            return None
        proposed=fit(bank.canonical[train],uv[train],z[y[train],x[train]],k)
        if proposed is None:
            return None
        depth=z[y[test],x[test]]
        points=bank.canonical[test]
        def error(matrix):
            pred=transform(points,matrix)
            xy=pred[:,:2]/np.maximum(.01,pred[:,2:])*k.diagonal()[:2]+k[:2,2]
            return np.sqrt(((xy-uv[test])**2).sum(1)/2**2+((pred[:,2]-depth)/.006)**2)
        recent,past=error(proposed),error(pose)
        verified=recent<2
        if verified.sum()<4 or verified.mean()<.6 or len(np.unique(np.floor(uv[test][verified]/16),axis=0))<4:
            return None
        gain=1-np.median(recent)/max(.1,np.median(past))
        return (gain,proposed,np.median(points[verified],axis=0)) if gain>0 else None

    @torch.inference_mode()
    def refine(self,pose,rgb,mask,z,k,fit):
        frames=torch.from_numpy(np.ascontiguousarray(rgb)).cuda().float()[None,None]/127.5-1
        grids=self.model.get_feature_grids(frames,is_training=False)
        if not self.banks:
            initial=self.initialize(frames,grids,rgb,mask,z,k,pose)
            if initial is not None:
                self.banks.append(initial)
            return pose
        results=[]
        for bank in self.banks:
            pred=self.model.estimate_trajectories(frames.shape[-3:-1],is_training=False,
                feature_grids=grids,query_features=bank.features,query_points_in_video=None,
                query_chunk_size=64,causal_context=bank.context,get_causal_context=True)
            bank.context=pred["causal_context"]
            bank.age+=1
            uv=pred["tracks"][-1][0,:,0].cpu().numpy()
            visible=((1-pred["occlusion"][-1].sigmoid())*(1-pred["expected_dist"][-1].sigmoid())>.5)[0,:,0].cpu().numpy()
            result=self.proposal(bank,uv,visible,mask,z,k,pose,fit)
            if result is not None:
                results.append(result)
        if results:
            gain,target,pivot=max(results,key=lambda item:item[0])
            omega=cv2.Rodrigues(target[:3,:3]@pose[:3,:3].T)[0]
            center=(1-gain)*(pose[:3,:3]@pivot+pose[:3,3])+gain*(target[:3,:3]@pivot+target[:3,3])
            pose=pose.copy()
            pose[:3,:3]=cv2.Rodrigues(omega*gain)[0]@pose[:3,:3]
            pose[:3,3]=center-pose[:3,:3]@pivot
            self.missing=0
        else:
            self.missing+=1
        if self.missing>=5 and (len(self.banks)==1 or self.banks[-1].age>=8):
            new=self.initialize(frames,grids,rgb,mask,z,k,pose)
            if new is not None:
                self.banks=[self.banks[0],new]
                self.missing=0
        return pose
