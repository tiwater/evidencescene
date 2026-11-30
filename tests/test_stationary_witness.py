from types import SimpleNamespace

import cv2
import numpy as np

from evidencescene.tracking._stationary_witness import StationaryWitness


def test_stationary_witness_needs_visible_texture_and_metric_agreement():
    rng = np.random.default_rng(4331)
    texture = rng.integers(0,256,(96,110,3),dtype=np.uint8)
    mask = np.zeros(texture.shape[:2],bool)
    mask[8:88,10:100] = True
    depth = np.where(mask, 650, 0).astype(np.uint16)
    def frame(image, mm, region=mask):
        return SimpleNamespace(color_rgb=image, depth_mm=mm, mask=region, evidence_hash="observed")
    ref=frame(texture,depth)
    witness=StationaryWitness(ref, np.eye(4))
    assert witness.check(ref)["method"] == "verified_stationary_rgbd"
    assert witness.check(frame(texture,depth + mask.astype(np.uint16)*12)) is None
    assert witness.check(frame(texture,depth,np.zeros_like(mask))) is None
    assert StationaryWitness(frame(np.full_like(texture,127), depth),np.eye(4)).check(ref) is None
    # The unchanged reference bounds any accumulated drift. Incremental
    # subpixel motion cannot repeatedly rebase the witness.
    estimates=[]
    for offset in [.15,.30,.60,1.20]:
        warp=np.array([[1.,0.,offset],[0.,1.,0.]])
        shifted=cv2.warpAffine(texture,warp,(texture.shape[1],texture.shape[0]))
        estimates.append(witness.check(frame(shifted,depth)))
    assert estimates[-2:] == [None, None]
