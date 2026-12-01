import numpy as np

from evidencescene.tracking._bidirectional_surface import exposure_corrected


def test_batched_fit_offsets_match_per_pose_median():
    rng = np.random.default_rng(507)
    for poses in (1, 12):
        for samples in (11, 12, 13, 128, 901):
            data = rng.uniform(-1, 1, (poses, samples, 7)).astype(np.float32)
            data[:, :, 4] *= 0.03
            data[0, :, 4:6] = (0, 1)
            data[1::3, :, 4] = np.float32(0.02)
            data[2::4, :, 1:4] = 0.5
            for fit in (np.ones(samples, bool), rng.random(samples) > 0.3):
                expected = data.copy()
                for e in expected:
                    usable = (
                        fit
                        & (e[:, 5] > 0)
                        & (np.abs(e[:, 4]) < 0.02)
                        & (np.abs(e[:, 0]) < 5)
                    )
                    if usable.sum() >= 12:
                        e[:, 1:4] -= np.median(e[usable, 1:4], axis=0)
                got = exposure_corrected(data.copy(), fit)
                np.testing.assert_array_equal(
                    got.view(np.uint32), expected.view(np.uint32)
                )
