import numpy as np
from evidencescene.tracking._metric_bootstrap import sparse_patch_scales


def test_distinct_sensor_patches_cross_check_one_scalar_per_prediction():
    depth = np.zeros((96,128),np.uint16)
    target = np.zeros_like(depth,bool)
    direct = np.full(depth.shape,2.)
    reflected = np.full(depth.shape,1.5)
    for y,x in ((8,8),(8,88),(72,48)):
        depth[y:y+2,x:x+2]=900
    # A separate inconsistent return does not outweigh spatially distinct support.
    depth[77:79,100:102]=5000
    scales, info=sparse_patch_scales(depth,target,direct,reflected)
    np.testing.assert_allclose(scales,[.45,.6])
    assert info["consistent_range_patches"]==3 and info["measured_range_patches"]==4
    target[72:74,48:50]=True
    assert sparse_patch_scales(depth,target,direct,reflected) is None


def test_single_connected_or_collinear_range_samples_cannot_calibrate():
    depth = np.zeros((96,128),np.uint16)
    target = np.zeros_like(depth,bool)
    predicted = np.ones(depth.shape)
    depth[20:24,:] = 750
    assert sparse_patch_scales(depth,target,predicted,predicted) is None
    depth[:]=0
    for x in (8,40,84,120):depth[20:22,x:x+2]=750
    assert sparse_patch_scales(depth,target,predicted,predicted) is None
