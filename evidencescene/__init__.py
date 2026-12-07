"""EvidenceScene: A stateful spatial state service for robot operators and agents.

Project Page: https://tiwater.github.io/evidencescene/
Repository:   https://github.com/tiwater/evidencescene
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "4.12.0"

_LAZY_SUBMODULES = frozenset(
    {
        "affordance",
        "client",
        "contact_verification",
        "datasets",
        "dynamic_tracking",
        "metrics",
        "observability",
        "primitives",
        "protocol",
        "runtime",
        "service",
        "spatial_relations",
        "spatial_runtime",
        "spatial_state",
        "surface",
        "teleop",
        "tracking",
        "volumetric",
    }
)

_LAZY_SYMBOLS: dict[str, tuple[str, str]] = {
    "CalibratedRGBDFrame": ("evidencescene.primitives.calibrated_frame", "CalibratedRGBDFrame"),
    "EvidenceSceneRuntime": ("evidencescene.spatial_runtime", "EvidenceSceneRuntime"),
    "PlaneHint": ("evidencescene.spatial_runtime", "PlaneHint"),
    "SceneClient": ("evidencescene.client.scene_client", "SceneClient"),
    "SceneCursor": ("evidencescene.protocol.types", "SceneCursor"),
    "SceneHTTPServer": ("evidencescene.service.http_server", "SceneHTTPServer"),
    "SceneService": ("evidencescene.service.scene_service", "SceneService"),
}

__all__ = sorted({"__version__", *_LAZY_SUBMODULES, *_LAZY_SYMBOLS})


def __getattr__(name: str) -> Any:
    if name in _LAZY_SYMBOLS:
        mod_name, attr_name = _LAZY_SYMBOLS[name]
        value = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        module = importlib.import_module(f"evidencescene.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'evidencescene' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
