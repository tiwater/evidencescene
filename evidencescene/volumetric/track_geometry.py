"""Pure 3D OBB geometry-similarity and footprint-occlusion helpers for 4D tracking.

Extracted from ``evidencescene.volumetric.tracking_4d`` so that module stays within its
size budget and so these leaf functions can be unit-tested without a tracker.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def obb_geometry_similarity(
    ref_extents_xyz_m: Sequence[float],
    cand_extents_xyz_m: Sequence[float],
    *,
    undersize_allowance: float = 0.0,
) -> float:
    """Rotation-invariant 3D OBB geometry similarity in ``[0.0, 1.0]``.

    Compares sorted 3D extents and vertical height plus cubic-root volume ratio so
    foreign objects with different 3D dimensions (even of identical color!) score < 0.60.

    ``undersize_allowance`` in ``[0.0, 1.0]`` is the fraction of the *expected* footprint
    that independent evidence shows to be occluded, and it scales how much an
    under-sized candidate extent is penalised:

    * ``0.0`` (default) -- fully symmetric, the strict gate. An under-sized candidate is
      assumed to be a different, smaller object.
    * ``1.0`` -- fully one-sided: under-size is never penalised. This is UNSAFE on its
      own, because a genuinely smaller foreign object would then match.

    The value must therefore be derived from measured occlusion (see
    :func:`expected_footprint_robot_masked_fraction`), never set to relax a gate.
    Over-size is always penalised, so a candidate can never be accepted for being
    bigger than the reference.
    """
    allowance = float(np.clip(undersize_allowance, 0.0, 1.0))
    r = np.asarray(ref_extents_xyz_m, dtype=np.float64).reshape(3)
    c = np.asarray(cand_extents_xyz_m, dtype=np.float64).reshape(3)
    if not (np.isfinite(r).all() and np.isfinite(c).all()):
        return 0.0
    r_pos = np.maximum(r, 0.004)
    c_pos = np.maximum(c, 0.004)

    def _err(cand_v: float, ref_v: float) -> float:
        over = max(0.0, cand_v - ref_v)
        under = max(0.0, ref_v - cand_v) * (1.0 - allowance)
        return (over + under) / max(0.020, 0.45 * ref_v)

    # Compare sorted horizontal footprint + explicit vertical height Z
    r_xy = np.sort(r_pos[:2])
    c_xy = np.sort(c_pos[:2])
    xy_err = np.array([_err(float(c_xy[i]), float(r_xy[i])) for i in range(2)], dtype=np.float64)
    z_err = _err(float(c_pos[2]), float(r_pos[2]))
    dim_err = 0.65 * float(np.mean(xy_err)) + 0.35 * float(z_err)
    dim_sim = float(np.clip(1.0 - 0.65 * dim_err, 0.0, 1.0))

    # Sorted 3D extent & volume consistency (catches swapped thin plates vs cubes).
    # The volume term is only relaxed by the same evidence-backed allowance.
    r_s = np.sort(r_pos)
    c_s = np.sort(c_pos)
    v_r = float(np.prod(r_s))
    v_c = float(np.prod(c_s))
    if v_c <= v_r:
        eff_v_c = v_c + (v_r - v_c) * allowance
    else:
        eff_v_c = v_c
    vol_ratio = min(v_r, eff_v_c) / max(v_r, eff_v_c, 1e-9)
    return float(np.clip(0.65 * dim_sim + 0.35 * math.sqrt(vol_ratio), 0.0, 1.0))

def expected_footprint_robot_masked_fraction(
    centroid_xyz_m: Sequence[float],
    ref_extents_xyz_m: Sequence[float],
    robot_link_capsules_world: Sequence[Any],
    *,
    pad_m: float = 0.014,
    grid_n: int = 5,
) -> float:
    """Fraction of the expected OBB surface that lies inside robot link capsules.

    A non-zero result is *evidence* that the observed cluster is legitimately clipped by
    the robot's own geometry, which is exactly the situation for a mid-flight drop under
    the effector that released it. Zero means nothing occludes the expected footprint, so
    an under-sized candidate is genuinely a different, smaller object and the strict
    symmetric geometry gate must stand.

    Returns ``0.0`` when there are no robot capsules at all.
    """
    if not robot_link_capsules_world:
        return 0.0
    from evidencescene.volumetric.clearance_primitives import mask_points_in_world_capsules

    ctr = np.asarray(centroid_xyz_m, dtype=np.float64).reshape(3)
    ext = np.maximum(np.asarray(ref_extents_xyz_m, dtype=np.float64).reshape(3), 0.004)
    half = 0.5 * ext
    lin = np.linspace(-1.0, 1.0, max(2, int(grid_n)))
    # Sample the six faces of the expected box.
    pts: list[np.ndarray] = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            a1, a2 = [ax for ax in range(3) if ax != axis]
            g1, g2 = np.meshgrid(lin, lin, indexing="ij")
            p = np.zeros((g1.size, 3), dtype=np.float64)
            p[:, axis] = sign * half[axis]
            p[:, a1] = g1.reshape(-1) * half[a1]
            p[:, a2] = g2.reshape(-1) * half[a2]
            pts.append(p + ctr[None, :])
    samples = np.vstack(pts)
    inside = mask_points_in_world_capsules(samples, robot_link_capsules_world, pad_m=float(pad_m))
    return float(np.count_nonzero(inside)) / float(max(1, len(samples)))
