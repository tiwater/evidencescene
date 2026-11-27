"""EvidenceScene v3 Spatial State Runtime Service (One Spatial State, Two Interfaces).

Provides:
  1. `EvidenceSceneRuntime`: thread-safe spatial state runtime uniting
     `SceneStore`, `PersistentPlanarSurfaceReconstructor`, `RevisableSurfelMap`,
     SE(3) Schur observability gating, task-conditioned observability queries,
     active-perception viewpoint forecasting, and operator surface target selection.
  2. `EvidenceSceneHTTPApp` & `create_evidencescene_server`: standalone HTTP
     service exposing BOTH the Machine Spatial State API (`/v1/*`, including
     compact `ESTM` binary surface meshes) and the Human Visual Interface
     (`/viewer`) from the exact same committed `SceneCursor`.

Completely independent of TRAX, LLMs, and specific robot hardware/simulators.
"""

from __future__ import annotations

from evidencescene.service.runtime import (
    EntityObservationHint,
    EvidenceSceneRuntime,
    PlaneHint,
    RGBDFrameInput,
)
from evidencescene.service.server import (
    EvidenceSceneHTTPApp,
    create_evidencescene_server,
)

__all__ = [
    "EntityObservationHint",
    "EvidenceSceneHTTPApp",
    "EvidenceSceneRuntime",
    "PlaneHint",
    "RGBDFrameInput",
    "create_evidencescene_server",
]
