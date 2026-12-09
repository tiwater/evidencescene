"""Interop tests for `benchmarks.tracking` pose runtime and SE(3) gap prediction."""

from __future__ import annotations

import math

import numpy as np

from benchmarks.tracking import (
    CausalThreeCameraPoseRuntime,
    PinholeCameraModel,
    TableMetricPointObservation,
    predict_bounded_constant_velocity_se3,
)


def test_bounded_constant_velocity_se3_and_three_camera_pose_runtime() -> None:
    # 2. Test bounded constant-velocity SE(3) gap prediction
    T_old = np.eye(4, dtype=np.float64)
    T_lat = np.eye(4, dtype=np.float64)
    T_lat[:3, 3] = [0.01, 0.0, 0.0]
    gap_pred = predict_bounded_constant_velocity_se3(
        older_pose=T_old,
        older_timestamp_ns=1_000_000_000,
        latest_pose=T_lat,
        latest_timestamp_ns=1_100_000_000,
        target_timestamp_ns=1_200_000_000,
    )
    assert np.allclose(gap_pred.pose[:3, 3], [0.02, 0.0, 0.0], atol=1e-6)

    # 3. Test CausalThreeCameraPoseRuntime fast path + constrained Top XY refinement
    landmarks = {
        i: np.array(
            [
                0.03 * math.cos(2.0 * math.pi * i / 8.0),
                0.03 * math.sin(2.0 * math.pi * i / 8.0),
                0.02 * (i % 2),
            ],
            dtype=np.float64,
        )
        for i in range(8)
    }
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    T_cam_table = np.eye(4, dtype=np.float64)
    T_cam_table[:3, 3] = [0.0, 0.0, 0.8]
    models = [
        PinholeCameraModel("chest", T_cam_table, K),
        PinholeCameraModel("head", T_cam_table, K),
        PinholeCameraModel("top", T_cam_table, K),
    ]
    init_pose = np.eye(4, dtype=np.float64)
    runtime = CausalThreeCameraPoseRuntime(
        landmarks_object_frame_m=landmarks,
        camera_models=models,
        initial_table_from_object=init_pose,
    )
    metric_obs = []
    for cam in ("chest", "head"):
        for lid, pt in landmarks.items():
            metric_obs.append(
                TableMetricPointObservation(
                    frame_index=1,
                    timestamp_ns=1_000_000_000,
                    camera_id=cam,
                    landmark_id=lid,
                    point_table_frame_m=pt + np.array([0.002, -0.001, 0.0]),
                    uncertainty_m=0.003,
                )
            )
    pub = runtime.publish_fast(
        event_sequence=1,
        frame_index=1,
        timestamp_ns=1_000_000_000,
        arrival_timestamp_ns=1_005_000_000,
        metric_observations=metric_obs,
    )
    assert pub.published is True
    assert pub.degraded is False
