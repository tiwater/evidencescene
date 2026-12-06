"""EvidenceScene: A shared spatial state engine for robot operators and agents.

Project Page: https://tiwater.github.io/evidencescene/
Repository:   https://github.com/tiwater/evidencescene
"""

from __future__ import annotations

from evidencescene import (
    affordance,
    contact_verification,
    datasets,
    dynamic_tracking,
    metrics,
    observability,
    primitives,
    runtime,
    spatial_relations,
    spatial_runtime,
    spatial_state,
    surface,
    teleop,
    tracking,
    volumetric,
)

from evidencescene.primitives.calibrated_frame import CalibratedRGBDFrame

__version__ = "4.0.0"
__all__ = [
    "CalibratedRGBDFrame",
    "__version__",
    "affordance",
    "contact_verification",
    "datasets",
    "dynamic_tracking",
    "metrics",
    "observability",
    "primitives",
    "runtime",
    "spatial_relations",
    "spatial_runtime",
    "spatial_state",
    "surface",
    "teleop",
    "tracking",
    "volumetric",
]
