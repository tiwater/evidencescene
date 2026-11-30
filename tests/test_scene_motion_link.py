from types import SimpleNamespace

import cv2
import numpy as np

from evidencescene.tracking._scene_motion_link import SceneMotionLink


def test_background_translation_requires_consistent_object_evidence():
    cv2.setRNGSeed(0)
    rng = np.random.default_rng(912)
    height, width = 240, 320
    rgb = cv2.GaussianBlur(rng.integers(0, 256, (height, width, 3), dtype=np.uint8), (3, 3), .6)
    mask = np.zeros((height, width), np.uint8)
    mask[70:170, 108:208] = 1
    k = np.array([[300., 0, 160.], [0, 300., 120.], [0, 0, 1.]])
    def frame(image, region, key):
        return SimpleNamespace(color_rgb=image, mask=region,
                               depth_mm=np.full(region.shape, 1000, np.uint16),
                               evidence_hash=key, intrinsics=k)
    source = SceneMotionLink(frame(rgb, mask, "first"))
    moved = np.roll(rgb, 6, axis=1)
    moved_mask = np.roll(mask, 6, axis=1)
    result = source.estimate(frame(moved, moved_mask, "second"))
    assert result is not None
    pose, log = result
    np.testing.assert_allclose(pose[:3,3], [6 / 300, 0, 0], atol=.002)
    assert log["target_photometric_regions"] >= 4
    inconsistent = moved.copy()
    inconsistent[moved_mask > 0] = np.roll(moved, 18, axis=1)[moved_mask > 0]
    assert source.estimate(frame(inconsistent, moved_mask, "independent-motion")) is None


def test_cuda_background_matching_preserves_exact_cpu_pairs_across_tiles_and_ties():
    from evidencescene.tracking._sift_background_matches import cuda_sift_pairs

    rng = np.random.default_rng(107)
    ref = rng.integers(0, 256, (2080, 128), dtype=np.uint8).astype(np.float32)
    query = ref[rng.permutation(len(ref))[:600]].copy()
    query += rng.integers(-4, 5, query.shape)
    query = query.clip(0, 255)
    ref[[2, 2049]] = query[1]
    query[552] = query[0]
    matcher = cv2.BFMatcher()
    reverse = {m.queryIdx: m.trainIdx for m in matcher.match(ref, query)}
    expected = [(a.queryIdx, a.trainIdx) for a, b in matcher.knnMatch(query, ref, k=2)
                if a.distance < .75*b.distance and reverse[a.trainIdx] == a.queryIdx]
    q, r = cuda_sift_pairs(query, ref)
    assert list(zip(q, r)) == expected
