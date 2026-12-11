"""What a handle-wrap query still needs before its opposing pad faces can be certified."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from evidencescene.affordance.types import ProtrudingHandleGeometry3D
from evidencescene.spatial_relations import AlternativeViewpoint


@dataclass(frozen=True)
class _HandleReobservation:
    """What is still needed to certify a handle wrap, without cycling one camera between faces."""

    missing_evidence: tuple[str, ...]
    region_id: str | None
    camera_role: str
    camera_id: str | None
    viewpoint: tuple[float, float, float] | None
    unobserved_centroid: tuple[float, float, float] | None
    advice: str
    repositioning_supported: bool
    occupied_missing: bool = False
    alternatives: tuple[AlternativeViewpoint, ...] = ()


def _handle_contact_reobservation(
    entity_id: str,
    handle: ProtrudingHandleGeometry3D,
    witnesses: Sequence[Mapping[str, Any]],
    views: Mapping[str, Any],
    occupied_sides: Sequence[Sequence[int]] = (),
) -> _HandleReobservation:
    """Describe the missing opposing pad faces and which camera could supply them.

    Both faces must be witnessed at the same scene cursor, so a camera that alone witnesses an
    already observed face is never recommended for a move: doing so would discard that evidence
    and make the next query ask for the face that was just seen. When every movable camera is
    such a sole witness the hint names no camera and no viewpoint and says why. A face whose
    outward pad space is already occupied by measured material cannot be witnessed at all, so no
    viewpoint is offered for it either.
    """
    center = np.asarray(handle.handle_center_xyz_m, dtype=np.float64)
    dx, dy = handle.handle_direction_xy
    axis = np.asarray([-dy, dx, 0.0], dtype=np.float64)
    candidates = list(witnesses) or [{}]
    best_index = max(range(len(candidates)), key=lambda i: len(candidates[i]))
    best = candidates[best_index]
    occupied = set(occupied_sides[best_index]) if len(occupied_sides) > best_index else set()
    missing_sides = [side for side in (-1, 1) if str(side) not in best]
    observed_sides = [side for side in (-1, 1) if side not in missing_sides]
    mobile = [v for v in views.values() if v.camera_role in ("wrist", "eye_in_hand", "mobile", "mobile_wrist")]
    sole_witnesses = {
        str(cam)
        for side in observed_sides
        for cam in (set(best.get(str(side)) or ()) if len(set(best.get(str(side)) or ())) == 1 else set())
    }
    half_width = 0.5 * float(getattr(handle, "handle_width_m", 0.0) or 0.0)
    advice = ("Both opposing pad faces and the depth in the outward finger space must be witnessed at the "
              "same scene cursor; one face alone cannot certify a handle wrap.")
    region_id = f"{entity_id}:handle_contact_side_{missing_sides[0]:+d}" if missing_sides else None
    unobserved = (tuple(float(v) for v in (center + half_width * missing_sides[0] * axis))
                  if missing_sides else None)
    open_sides = [side for side in missing_sides if side not in occupied]
    alternatives = [
        (str(v.camera_id) in sole_witnesses, float(np.linalg.norm(np.asarray(v.camera_position_m) - point)),
         str(v.camera_id), tuple(float(c) for c in point), str(v.camera_role))
        for side in open_sides
        for point in [center + .22 * side * axis + np.array([0., 0., .035])]
        for v in mobile
    ]
    preserving = [a for a in alternatives if not a[0]]
    occupied_missing = bool(missing_sides) and not open_sides
    ranked = sorted(preserving, key=lambda a: (a[1], a[2]))
    alternatives_out: tuple[AlternativeViewpoint, ...] = ()
    if ranked:
        _, _, camera_id, viewpoint, camera_role = ranked[0]
        alternatives_out = tuple(
            AlternativeViewpoint(camera_id=a[2], camera_role=a[4], viewpoint_xyz_m=a[3], reposition_distance_m=a[1],
                                 look_at_xyz_m=tuple(float(v) for v in center), frame="world")
            for a in ranked[1:5]
        )
        advice += " EvidenceScene does not certify reachability or IK; choose among the alternatives you can reach."
    elif alternatives:
        camera_id, viewpoint, camera_role = None, None, "mobile"
        advice += (" Every movable camera already witnesses the opposite face, so moving one would discard "
                   "that evidence; supply a second calibrated view of the missing side at the same exposure.")
    else:
        camera_id, viewpoint, camera_role = None, None, "mobile"
        if occupied_missing:
            advice += (" The outward pad space on the missing side is already occupied by measured material, so no "
                       "view can witness that contact face while it stays occupied; verify the hold from measured "
                       "motion instead of re-observing the grasp.")
        else:
            advice += " No movable calibrated camera is available to observe the missing side."
    return _HandleReobservation(
        missing_evidence=tuple(f"opposing_handle_contact_surface_side_{side:+d}:{entity_id}" for side in missing_sides),
        region_id=region_id, camera_role=camera_role, camera_id=camera_id, viewpoint=viewpoint,
        unobserved_centroid=unobserved, advice=advice, repositioning_supported=bool(mobile),
        occupied_missing=occupied_missing, alternatives=alternatives_out,
    )

