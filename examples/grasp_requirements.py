"""Compare local pose requirements for grasping a cylindrical body and its side handle."""
from dataclasses import asdict
import json

import numpy as np

from evidencescene.observability import evaluate_schur_observability_gate
from evidencescene.observability.task_observability import inspection_point_jacobian
from evidencescene.spatial_state import PoseTangent, SceneStore


def assess_grasps(snapshot, entity_id, *, body_center_m, handle_center_m, body_axis,
                  reference_clock_id, reference_ns, maximum_age_ns):
    """Assess grasp centers and the cylinder axis in the declared optimizer tangent.

    Centers and axis are caller-supplied measurements in the entity frame.
    A grasp on a round body is invariant to rotation about its symmetry axis.
    """
    transform = snapshot.entity_poses[entity_id].scene_from_entity
    axis = np.asarray(body_axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not np.any(axis):
        raise ValueError("Expected a finite nonzero body axis")
    axis = axis / np.max(np.abs(axis))
    direction = transform[:3, :3] @ (axis / np.linalg.norm(axis))
    # A direction rotates like a point under an inverse-pose right perturbation,
    # but is invariant to translation. Its differential is direction x omega.
    x, y, z = direction
    axis_rows = [[0, -z, y, 0, 0, 0], [z, 0, -x, 0, 0, 0], [-y, x, 0, 0, 0, 0]]
    # The unit sphere has two tangent coordinates; its radial component
    # cannot change at first order even for a perfectly measured rotation.
    basis = np.eye(3)[np.argmin(np.abs(direction))]
    first = np.cross(direction, basis)
    first /= np.linalg.norm(first)
    angular_rows = np.stack((first, np.cross(direction, first))) @ axis_rows
    results = {}
    for name, center in (("body", body_center_m), ("handle", handle_center_m)):
        rows = np.vstack([inspection_point_jacobian(transform, center), angular_rows])
        results[name] = snapshot.assess_spatial_requirements(
            entity_id, rows, required_tangent=PoseTangent("entity_from_scene", "right"),
            reference_clock_id=reference_clock_id, reference_ns=reference_ns, maximum_age_ns=maximum_age_ns)
    return results


def main():
    store = SceneStore("camera")
    information_factor = np.diag([10., 10., 0., 100., 100., 100.])
    gate = evaluate_schur_observability_gate(pose_jacobian_ax=information_factor, candidate_pose_index=0,
                                             required_pose_rank=5)
    snapshot = store.publish_pose(store.snapshot().cursor, "cup", np.eye(4), frame_id="camera",
                                  gate=gate, tangent=PoseTangent("entity_from_scene", "right"),
                                  source_id="controlled_fixture", observation_id="yaw_unobserved",
                                  sensor_clock_id="fixture", observation_ns=0)
    results = assess_grasps(snapshot, "cup", body_center_m=[0, 0, 0], handle_center_m=[.05, 0, 0],
                            body_axis=[0, 0, 1], reference_clock_id="fixture", reference_ns=0, maximum_age_ns=0)
    print(json.dumps({name: asdict(result) for name, result in results.items()}))


if __name__ == "__main__":
    main()
