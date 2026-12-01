"""Open one isolated SDK or pinned native backend for a registered RGB-D replay."""

import os
import sys
import tempfile
from pathlib import Path


def open_tracker(stack, backend_name):
    if backend_name in ("bundletrack", "bundletrack-online"):
        suite = (
            Path(__file__).resolve().parents[2] / "competitors/2026-11-21-public-suite"
        )
        sys.path.insert(0, str(suite))
        from suite_common import default_paths
        from evidencescene.tracking.pinned_bundletrack_runner import (
            open_pinned_bundletrack_runtime,
        )

        paths = default_paths()
        temporary = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        return stack.enter_context(
            open_pinned_bundletrack_runtime(
                output_root=temporary / "native",
                source_root=paths["bundlesdf_source"],
                build_root=paths["bundlesdf_build"],
                dependency_prefix=paths["bundlesdf_prefix"],
                checkpoint_path=paths["loftr_checkpoint"],
                runtime_output_mode="online_pose" if backend_name == "bundletrack-online" else "full_audit",
                tracking_only=True,
                depth_zfar_m=2.0,
            )
        )

    from evidencescene.tracking import MultiviewRgbdBackend

    tracker = MultiviewRgbdBackend(
        device=backend_name.removeprefix("sdk-"),
        gap_flow_weights=os.environ.get("EVIDENCESCENE_GAP_FLOW_WEIGHTS"),
    )
    stack.callback(tracker.close)
    return tracker
