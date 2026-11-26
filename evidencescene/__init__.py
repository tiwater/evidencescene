"""EvidenceScene: Observability-Conditioned 3D Scene Reconstruction for Robot Manipulation.

Project Page: https://tiwater.github.io/evidencescene/
Repository:   https://github.com/tiwater/evidencescene
"""

from __future__ import annotations

from evidencescene import (
    datasets,
    metrics,
    observability,
    primitives,
    runtime,
    spatial_state,
    surface,
    teleop,
    tracking,
)

__version__ = "3.0.0.dev0"
__all__ = [
    "__version__",
    "datasets",
    "metrics",
    "observability",
    "primitives",
    "runtime",
    "spatial_state",
    "surface",
    "teleop",
    "tracking",
]
