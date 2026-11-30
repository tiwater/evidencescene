"""Compare grasp hypotheses against the current measured depth and segmentation."""
import numpy as np


def ray_agreement(points, pose, frame):
    """Count known surfaces found at the target and surfaces occupying observed free space."""
    xyz = points @ pose[:3, :3].T + pose[:3, 3]
    xyz = xyz[xyz[:, 2] > 0]
    if not len(xyz):
        return 0, 0, 0
    uvz = xyz @ frame.intrinsics.T
    x, y = np.rint(uvz[:, :2] / uvz[:, 2, None]).astype(int).T
    height, width = frame.depth_mm.shape
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, depth = x[inside], y[inside], xyz[inside, 2]
    # Several source samples may project to one pixel. Only the nearest can be seen.
    order = np.argsort(depth)
    _, first = np.unique(y[order] * width + x[order], return_index=True)
    first = order[first]
    x, y, depth = x[first], y[first], depth[first]
    measured = frame.depth_mm[y, x] * .001
    target = frame.mask[y, x] != 0
    valid = measured > 0
    tolerance = .008 + .01 * depth
    same_range = np.abs(measured - depth) < tolerance
    hits = valid & target & same_range
    conflicts = valid & ((measured - depth > tolerance) | (~target & same_range))
    return int(hits.sum()), int(conflicts.sum()), int(valid.sum())

