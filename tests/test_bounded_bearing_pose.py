from types import SimpleNamespace

import cv2
import numpy as np

from evidencescene.tracking._bearing_range_support import (
    BoundedBearingRegistration,
    local_ranges,
)


def frame(image, mask, depth, digest):
    h, w = mask.shape
    return SimpleNamespace(
        color_rgb=image,
        mask=mask,
        depth_mm=depth,
        evidence_hash=digest,
        intrinsics=np.array([[300.0, 0, w / 2], [0, 300.0, h / 2], [0, 0, 1.0]]),
    )


def test_local_calibration_requires_separate_background_support():
    target = np.zeros((96, 112), bool)
    target[36:60, 44:72] = True
    depth = np.where(target, 0, 1200).astype(np.uint16)
    dummy = np.zeros((*target.shape, 3), np.uint8)
    obs = frame(dummy, target, depth.copy(), "calibration")
    direct = np.full(target.shape, 2.0)
    reflected = np.full(target.shape, 1.5)
    calibrated, evidence = local_ranges(obs, direct, reflected)
    np.testing.assert_array_equal(obs.depth_mm, depth)
    np.testing.assert_array_equal(calibrated, np.full(target.shape, 1200))
    assert evidence["validation_cells"] >= 2
    assert evidence["measured_foreground_pixels"] == 0
    obs.depth_mm[:] = 0
    obs.depth_mm[30:32, 44:48] = 1200
    assert local_ranges(obs, direct, reflected) is None


def test_external_camera_motion_requires_observed_target_agreement():
    mask = np.zeros((96, 112), bool)
    mask[30:66, 30:72] = True
    rng = np.random.default_rng(12)
    patch = cv2.GaussianBlur(
        rng.integers(0, 255, (36, 42, 3), dtype=np.uint8), (3, 3), 0
    )
    image = np.zeros((*mask.shape, 3), np.uint8)
    image[mask] = patch.reshape(-1, 3)
    raw = np.where(mask, 0, 1200).astype(np.uint16)
    origin = frame(image, mask, raw, "first")
    anchor = BoundedBearingRegistration(
        origin,
        np.full(mask.shape, 1200, np.uint16),
        {"target_p90_abs_log_disagreement": 0.10},
    )
    assert anchor.ready
    background = SimpleNamespace(
        estimate_background=lambda obs: (np.eye(4), None, None, {})
    )
    static = anchor.link(frame(image, mask, raw, "later"), background)
    np.testing.assert_allclose(static[0], np.eye(4), atol=1e-9)
    assert static[1]["method"] == "measured_camera_motion_validated_on_target_bearings"
    shift = np.float32([[1, 0, 4], [0, 1, 2]])
    moved_mask = cv2.warpAffine(mask.astype(np.uint8), shift, (112, 96)) > 0
    moved_image = cv2.warpAffine(image, shift, (112, 96))
    moved = anchor.link(frame(moved_image, moved_mask, raw, "moved"), background)
    if moved is not None:
        assert moved[1]["method"] == "bounded_depth_prior_target_bearings"
        assert np.linalg.norm(moved[0][:3, 3]) > 0.005
    assert anchor.link(frame(image, mask & False, raw, "occluded"), background) is None


def test_measured_object_cannot_borrow_camera_motion_across_a_range_change():
    mask = np.zeros((80, 100), bool)
    mask[24:57, 30:74] = True
    image = np.random.default_rng(21).integers(0, 255, (*mask.shape, 3), np.uint8)
    measured = np.full(mask.shape, 900, np.uint16)
    origin = frame(image, mask, measured, "source")
    anchor = BoundedBearingRegistration(origin, measured, None)
    camera = SimpleNamespace(
        estimate_background=lambda observation: (np.eye(4), None, None, {})
    )
    link = anchor.link(frame(image, mask, measured, "same"), camera)
    assert link is not None and link[1]["metric_target_range_measured"]
    moved = measured.copy()
    moved[mask] += 200
    assert anchor.link(frame(image, mask, moved, "range-changed"), camera) is None
