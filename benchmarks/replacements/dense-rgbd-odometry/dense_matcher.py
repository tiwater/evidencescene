"""Test periodic independently matched keyframes using the baseline's LoFTR weights."""
import cv2
import numpy as np

from evidencescene.tracking.multiview_rgbd import LandmarkViews, distance, lift, transform, supported_depth, calibrated_crop, direct, samples


class MatchedKeyframes(LandmarkViews):
    def __init__(self,checkpoint):
        super().__init__(refine=True,recover=True,conditioned=True)
        import torch
        from kornia.feature import LoFTR
        torch.set_num_threads(2)
        self.matcher=LoFTR(pretrained=None).eval()
        self.matcher.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True)["state_dict"])
        self.bank=[]
        self.recent_match=None

    def pair(self,view,current):
        import torch
        a,ma,za,ka,pa,_,_=view
        b,mb,zb,kb,_,_,_=current
        with torch.inference_mode():
            result=self.matcher({"image0":a,"image1":b})
        uv=result['keypoints0'].numpy(); dest=result['keypoints1'].numpy()
        x,y=np.rint(uv).astype(int).T; u,v=np.rint(dest).astype(int).T
        x,y=x.clip(0,ma.shape[1]-1),y.clip(0,ma.shape[0]-1)
        u,v=u.clip(0,mb.shape[1]-1),v.clip(0,mb.shape[0]-1)
        valid=(ma[y,x]>0)&(mb[v,u]>0)&(za[y,x]>0)&(zb[v,u]>0)&(result['confidence'].numpy()>.25)
        obj=transform(lift(uv[valid],za[y[valid],x[valid]],ka),np.linalg.inv(pa))
        pixels=dest[valid];z=zb[v[valid],u[valid]]
        pose=self._fit(obj,pixels,z,kb)
        if pose is None:
            return None
        err=np.linalg.norm(transform(obj,pose)-lift(pixels,z,kb),axis=1)
        ok=err<.006
        if ok.sum()<max(10,len(err)*.4):
            return None
        return pose,ok.sum()

    def prepare_image(self,img,mask):
        import torch
        return torch.from_numpy(img).float()[None,None]/255

    def update(self,frame):
        previous=self.pose.copy()
        pose=super().update(frame)
        if self.bank and self.frame_index%8 and pose is not None:
            return pose
        mask,depth=supported_depth(frame.mask,frame.depth_mm*.001)
        if mask.sum()<20:
            return pose
        img=cv2.cvtColor(frame.color_rgb,cv2.COLOR_RGB2GRAY)
        img,mask,depth,k=calibrated_crop(img,mask,depth,frame.intrinsics)
        tensor=self.prepare_image(img,mask)
        observation=(tensor,mask,depth,k,pose,None,self.frame_index)
        centers=[i for i in sorted(range(len(self.bank)),key=lambda i:distance(self.bank[i][4],self.pose))[:2]]
        if self.bank and 0 not in centers:
            centers.append(0)
        checks=[self.bank[i] for i in centers]
        if self.recent_match is not None:
            checks.append(self.recent_match)
        bestscore=0
        best=None
        for view in checks:
            result=self.pair(view,observation)
            if result is None:
                continue
            proposal,count=result
            # Independently matched support at the oldest raw view reduces accumulated drift.
            quality=min(count,80)/(1+.001*view[-1])
            if quality>bestscore:
                bestscore=quality
                best=proposal,view
        if best is not None:
            new,view=best
            new=direct(new,[view[5]],img,mask,depth,k)
            if pose is not None and self.last.pose is pose:
                correction=np.linalg.inv(new)@pose
                self.last.landmarks=transform(self.last.landmarks,correction)
                pts,colors=self.last.dense
                self.last.dense=transform(pts,correction),colors
                self.last.pose=new
            pose=self.pose=new
            self.velocity=new@np.linalg.inv(previous)
        if pose is not None:
            stored=(tensor,mask,depth,k,pose,samples(img,mask,depth,k,pose),self.frame_index)
            self.recent_match=stored
            if len(self.bank)<48 and (not self.bank or min(distance(v[4],pose) for v in self.bank)>.17):
                self.bank.append(stored)
        return pose

class PatchKeyframes(MatchedKeyframes):
    """Calibrated crop keyframes with classical scale-space descriptors and subpixel LK."""
    def __init__(self):
        LandmarkViews.__init__(self,refine=True,recover=True,conditioned=True)
        self.bank=[]
        self.recent_match=None
        self.sift=cv2.SIFT_create(nfeatures=400,contrastThreshold=.006)
        self.bf=cv2.BFMatcher()

    def prepare_image(self,img,mask):
        corners=self.sift.detect(img,mask)
        g=cv2.goodFeaturesToTrack(img,200,.002,5,mask=mask)
        if g is not None:
            corners=list(corners)+[cv2.KeyPoint(float(x),float(y),6,0) for x,y in g[:,0]]
        if not corners:
            return img,np.empty((0,2),np.float32),None
        kp,desc=self.sift.compute(img,corners)
        uv=np.asarray([pt.pt for pt in kp],np.float32)
        desc=np.sqrt(desc/np.maximum(1.,desc.sum(1,keepdims=True)))
        return img,uv,desc

    def pair(self,view,current):
        (image,uv,desc),ma,za,ka,pa,_,_=view
        (target,xy,now),mb,zb,kb,_,_,_=current
        if desc is None or now is None or min(len(desc),len(now))<8:
            return None
        pairs=self.bf.knnMatch(desc,now,k=2)
        back=self.bf.match(now,desc)
        pairs=[a for a,b in pairs if a.distance < .90*b.distance and back[a.trainIdx].trainIdx==a.queryIdx]
        if len(pairs)<8:
            return None
        src=uv[[m.queryIdx for m in pairs]]
        init=xy[[m.trainIdx for m in pairs]]
        opts=dict(winSize=(13,13),maxLevel=1,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        uv2,fw,_=cv2.calcOpticalFlowPyrLK(image,target,src,init.copy(),**opts)
        back,rv,_=cv2.calcOpticalFlowPyrLK(target,image,uv2,src.copy(),**opts)
        valid=(fw.ravel()>0)&(rv.ravel()>0)&(np.linalg.norm(src-back,axis=1)<1.5)&(np.linalg.norm(uv2-init,axis=1)<4)
        x,y=np.rint(src).astype(int).T
        u,v=np.rint(uv2).astype(int).T
        h,w=mb.shape
        x,y=x.clip(0,w-1),y.clip(0,h-1)
        u,v=u.clip(0,w-1),v.clip(0,h-1)
        valid&=(ma[y,x]>0)&(mb[v,u]>0)&(za[y,x]>0)&(zb[v,u]>0)
        src3=transform(lift(src[valid],za[y[valid],x[valid]],ka),np.linalg.inv(pa))
        dst=uv2[valid];z=zb[v[valid],u[valid]]
        pose=self._fit(src3,dst,z,kb)
        if pose is None:
            return None
        err=np.linalg.norm(transform(src3,pose)-lift(dst,z,kb),axis=1)
        cells=len(np.unique(np.floor(dst[err<.006]/7),axis=0))
        return (pose,cells) if cells>=8 else None
