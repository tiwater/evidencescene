"""Replay the SDK's first-view sensor calibration with fingerprinted, cached depth predictions."""

import numpy as np

from evidencescene.tracking._metric_bootstrap import MetricBootstrap


class CachedBootstrap(MetricBootstrap):
    def __init__(self, frame, pair, identity):
        super().__init__(".")
        self.rgb = frame.color_rgb
        self.direct, self.reflected = (v.astype(np.float32) for v in pair)
        self.artifact_sha256 = identity

    def infer(self, rgb):
        if np.array_equal(rgb, self.rgb):
            return self.direct
        if np.array_equal(rgb, self.rgb[:, ::-1]):
            return np.ascontiguousarray(self.reflected[:, ::-1])
        raise ValueError("cached prediction requested on a different image")


def surface_errors(frame, grids, receipts, use, reference, summary):
    methods = {}
    common = use & (frame.depth_mm == 0)
    outputs = {}
    for receipt in receipts:
        method = receipt["method"]
        bootstrap = CachedBootstrap(frame, grids[method], receipt["model"])
        depth, evidence = bootstrap.complete(frame)
        measured = frame.depth_mm > 0
        if not np.array_equal(depth[measured], frame.depth_mm[measured]):
            raise ValueError("sensor measurement overwritten")
        fill = use & ~measured & (depth > 0)
        common &= fill
        outputs[method] = depth
        methods[method] = dict(
            calibration=evidence
            and {
                k: v
                for k, v in evidence.items()
                if k not in ("model", "model_artifact_sha256")
            },
            scored_filled_pixels=int(fill.sum()),
            filled_surface_error=summary(depth[fill] * 0.001 - reference[fill])
            if fill.any()
            else None,
        )
    for method, depth in outputs.items():
        methods[method]["paired_surface_error"] = (
            summary(depth[common] * 0.001 - reference[common]) if common.any() else None
        )
    return dict(paired_filled_pixels=int(common.sum()), calibration_methods=methods)
