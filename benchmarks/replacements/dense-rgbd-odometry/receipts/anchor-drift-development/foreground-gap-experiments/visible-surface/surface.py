"""Test camera-stationary surface contact against RGB, measured range, free space and alternate motions."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from evidencescene.tracking._observed_surface_comparison import Surface,direction


def observations(anchor,current):
    # Unchanged pixels outside both targets independently witness a stable scene background.
    skip=np.s_[::8,::8]
    bg=(~anchor.mask[skip]) & (~current.mask[skip])
    za=anchor.depth_mm[skip].astype(float);zb=current.depth_mm[skip].astype(float)
    bg &= (za>0)&(zb>0)
    rgb=np.max(abs(anchor.color_rgb[skip].astype(float)-current.color_rgb[skip]),axis=2)
    scene=bg & (abs(za-zb)<8) & (rgb<16)
    tile=np.array_split(scene,3,axis=0)
    stable=sum(part.mean()>.40 for line in tile for part in np.array_split(line,4,axis=1))
    if stable<8:return None
    a,b=anchor.mask,current.mask
    ad,bd=anchor.depth_mm,current.depth_mm
    both=a&b&(ad>0)&(bd>0)
    y,x=np.nonzero(both)
    if len(x)<24:return None
    color=np.max(np.abs(anchor.color_rgb[y,x].astype(float)-current.color_rgb[y,x]),axis=1)
    z=np.abs(ad[y,x].astype(float)-bd[y,x].astype(float))
    good=(color<26)&(z<8)
    cell=np.column_stack((y//5,x//5))
    if good.mean()<.72 or len(np.unique(cell[good],axis=0))<5:return None
    # Changed silhouette can be accounted for by a newly observed closer occluder.
    # Farther observed returns at a vanished target are genuine contradictions.
    def conflict(mask,old,new):
        reliable=mask&(old>0)&(new>0)
        bad=reliable & (new.astype(float)>old.astype(float)+12.)
        return bad.sum()/max(1,min(a.sum(),b.sum()))
    if max(conflict(a&~b,ad,bd),conflict(b&~a,bd,ad))>.10:return None
    return dict(stable_background_regions=int(stable),matched_cells=len(np.unique(cell[good],axis=0)),
                jointly_visible=int(len(y)),median_depth_delta_mm=float(np.median(z)),agreement=float(good.mean()))


def verify(anchor,current):
    obs=observations(anchor,current)
    if obs is None:return None
    a,b=Surface(anchor),Surface(current)
    if not(a.ready and b.ready):return None
    point=a.samples[0][:,:3].get()
    center=np.median(point,axis=0)
    _,_,axes=np.linalg.svd(point-center,full_matrices=False)
    hypotheses=[np.eye(4)]
    for axis in axes:
        for deg in (-90,-30,30,90,180):
            rot=Rotation.from_rotvec(axis*np.deg2rad(deg)).as_matrix()
            m=np.eye(4);m[:3,:3]=rot;m[:3,3]=center-rot@center
            hypotheses.append(m)
        for t in [-.015,.015]:
            m=np.eye(4);m[:3,3]=axis*t;hypotheses.append(m)
    hs=np.array(hypotheses)
    summary=[]
    for hold in (False,True):
        ab=direction(a,b,hs,hold)
        ba=direction(b,a,np.linalg.inv(hs),hold)
        def quality(vals):
            measured,conflict,support,material=vals.T
            return .3*support+.7*material-.40*conflict
        score=quality(ab)+quality(ba)
        summary.append([float(score[0]),float(score[0]-score[1:].max())])
    return dict(**obs,fit=summary[0],validation=summary[1])
