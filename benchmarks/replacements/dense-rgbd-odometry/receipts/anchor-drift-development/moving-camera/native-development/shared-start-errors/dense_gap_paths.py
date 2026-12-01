"""Bounded two-path pose estimation on missing observations using RGB flow and measured depth."""
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

from evidencescene.tracking._context_rgbd_flow import crop
from evidencescene.tracking._reciprocal_foreground_pose import ForegroundCrop,ForegroundSource,matched_points,disagreement
from two_ended_range_pose import fit


@dataclass
class Node:
    source: ForegroundSource
    root: int
    hops: int


class DenseGapPaths:
    def __init__(self,model):
        self.model=model
        self.histories=[deque(maxlen=4),deque(maxlen=4)]

    def remember(self,frame,i,pose,root,hops):
        view=ForegroundSource.observe(frame,i,np.asarray(pose))
        if view is not None:
            self.histories[i%2].append(Node(view,root,hops))

    def update(self,i,rgb,depth,mask,k,primary):
        frame=SimpleNamespace(color_rgb=rgb,depth_mm=depth,mask=mask,intrinsics=k,evidence_hash=None)
        if primary is not None:
            self.remember(frame,i,primary,i,0)
            return dict(result='primary')
        banks=[[n for n in reversed(h) if i-n.source.index<=12 and n.hops<24] for h in self.histories]
        if not all(banks):
            return dict(result='no_two_source_paths')
        region=crop(frame)
        if region is None or np.count_nonzero(mask&(depth>0))<12:
            return dict(result='insufficient_current_range')
        target=ForegroundCrop(*region)
        options=[[],[]]
        edges=[]
        for parity,bank in enumerate(banks):
            for n in bank:
                cv2.setRNGSeed(0)
                matches=matched_points(n.source,target,frame,self.model)
                measured=np.column_stack(matches)
                solution,stats=fit(measured,k)
                edges.append(dict(source=n.source.index,root=n.root,hops=n.hops,**stats))
                if solution is None:
                    continue
                relative,center=solution
                global_center=np.linalg.solve(n.source.pose,np.r_[center,1])[:3]
                support=min(f['fraction'] for f in stats['validations'])
                options[parity].append((n,relative@n.source.pose,global_center,support))
        best=None
        for even in options[0]:
            for odd in options[1]:
                a,b=even[0],odd[0]
                if abs(a.root-b.root)<3:
                    continue
                deg,meters=disagreement(even[1],odd[1],(even[2]+odd[2])/2)
                if deg>5 or meters>.010:
                    continue
                rank=(-max(a.hops,b.hops),min(even[3],odd[3]),-deg)
                if best is None or rank>best[0]:
                    best=(rank,even,odd,deg,meters)
        if best is None:
            return dict(result='no_agreeing_pair',edges=edges)
        _,even,odd,deg,meters=best
        n,pose,_,_=(even,odd)[i%2]
        self.remember(frame,i,pose,n.root,n.hops+1)
        return dict(result='supplement',pose=pose.tolist(),sources=[v[0].source.index for v in (even,odd)],
                    roots=[v[0].root for v in (even,odd)],hops=n.hops+1,agreement_deg=deg,agreement_m=meters,edges=edges)
