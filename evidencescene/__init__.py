"""EvidenceScene: The Spatial Engine for Robot Agents.

Project Page: https://tiwater.github.io/evidencescene/
Repository:   https://github.com/tiwater/evidencescene

The package root exports **only** the thin-client SDK entrypoints and Layer-0 value,
spec and receipt types. Every symbol below resolves to ``evidencescene.client`` or
``evidencescene.protocol``, both of which are pure stdlib at import time, so
``import evidencescene`` never pulls in a geometry kernel, a perception model or a
server stack.

Server entrypoints live in :mod:`evidencescene.server`. Numpy-backed geometric value
types (``CalibratedRGBDFrame``, ``Capsule3D``, ``OrientedBox3D``, ...) are imported
from their own subpackages rather than from the package root, because they are not
Layer-0.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.14.0"

_LAZY_SYMBOLS: dict[str, tuple[str, str]] = {
    # Thin-client SDK entrypoints (pure stdlib: client -> protocol only)
    "SceneClient": ("evidencescene.client.scene_client", "SceneClient"),
    "SceneHandle": ("evidencescene.client.scene_client", "SceneHandle"),
    "SceneWriter": ("evidencescene.client.scene_client", "SceneWriter"),
    "SceneQueries": ("evidencescene.client.scene_client", "SceneQueries"),
    "SceneViewer": ("evidencescene.client.scene_client", "SceneViewer"),
    "SceneWatcher": ("evidencescene.client.scene_client", "SceneWatcher"),
    "Snapshot": ("evidencescene.client._snapshot_handle", "Snapshot"),
    "Scene": ("evidencescene.client.scene_client", "Scene"),
    "EntityRef": ("evidencescene.protocol.claims", "EntityRef"),
    "EffectorRef": ("evidencescene.protocol.claims", "EffectorRef"),
    "Projection": ("evidencescene.protocol.claims", "Projection"),
    "ENTITY": ("evidencescene.protocol.claims", "ENTITY"),
    "CATEGORY": ("evidencescene.protocol.claims", "CATEGORY"),
    "NAME": ("evidencescene.protocol.claims", "NAME"),
    "REGION": ("evidencescene.protocol.claims", "REGION"),
    "Holds": ("evidencescene.protocol.claims", "Holds"),
    "Inside": ("evidencescene.protocol.claims", "Inside"),
    "Category": ("evidencescene.protocol.claims", "Category"),
    "AssignedName": ("evidencescene.protocol.claims", "AssignedName"),
    "Present": ("evidencescene.protocol.claims", "Present"),
    "Retained": ("evidencescene.protocol.claims", "Retained"),
    "Exists": ("evidencescene.protocol.claims", "Exists"),
    "QueryScope": ("evidencescene.protocol.claims", "QueryScope"),
    "ClaimReceipt": ("evidencescene.protocol.claims", "ClaimReceipt"),
    "CompleteMatches": ("evidencescene.protocol.claims", "CompleteMatches"),
    "PartialMatches": ("evidencescene.protocol.claims", "PartialMatches"),
    "PARTIAL_REASONS": ("evidencescene.protocol.claims", "PARTIAL_REASONS"),
    "FrameObservation": ("evidencescene.protocol.observations", "FrameObservation"),
    "RobotObservation": ("evidencescene.protocol.observations", "RobotObservation"),
    "ObservationReceipt": ("evidencescene.protocol.observations", "ObservationReceipt"),
    "INGEST_MODES": ("evidencescene.protocol.observations", "INGEST_MODES"),
    "INGEST_MODE_FULL": ("evidencescene.protocol.observations", "INGEST_MODE_FULL"),
    "INGEST_MODE_TRACK": ("evidencescene.protocol.observations", "INGEST_MODE_TRACK"),
    "describe_surface": ("evidencescene.describe", "describe_surface"),
    # Layer-0 protocol types, constants & errors
    "PROTOCOL_VERSION": ("evidencescene.protocol.types", "PROTOCOL_VERSION"),
    "CONTACT_MODES": ("evidencescene.protocol.requests", "CONTACT_MODES"),
    "SceneCursor": ("evidencescene.protocol.types", "SceneCursor"),
    "SceneInfo": ("evidencescene.protocol.types", "SceneInfo"),
    "ChangeRecord": ("evidencescene.protocol.types", "ChangeRecord"),
    "ChangeEventBatch": ("evidencescene.protocol.types", "ChangeEventBatch"),
    "SceneStateError": ("evidencescene.protocol.errors", "SceneStateError"),
    "InvalidRequestError": ("evidencescene.protocol.errors", "InvalidRequestError"),
    "RevisionConflict": ("evidencescene.protocol.errors", "RevisionConflict"),
    "SceneNotFoundError": ("evidencescene.protocol.errors", "SceneNotFoundError"),
    "SceneAlreadyExistsError": ("evidencescene.protocol.errors", "SceneAlreadyExistsError"),
    "SceneCapacityError": ("evidencescene.protocol.errors", "SceneCapacityError"),
    "ServiceTransportError": ("evidencescene.protocol.errors", "ServiceTransportError"),
    # Layer-0 first-class geometric robot specs
    "UNSET": ("evidencescene.protocol.robot", "UNSET"),
    "RobotSpec": ("evidencescene.protocol.robot", "RobotSpec"),
    "EffectorSpec": ("evidencescene.protocol.robot", "EffectorSpec"),
    "ParallelJawPadCalibration": ("evidencescene.protocol.robot", "ParallelJawPadCalibration"),
    "RobotState": ("evidencescene.protocol.robot", "RobotState"),
    "EffectorState": ("evidencescene.protocol.robot", "EffectorState"),
    "GripperSpec": ("evidencescene.protocol.robot", "GripperSpec"),
    "ReachCapabilitySpec": ("evidencescene.protocol.robot", "ReachCapabilitySpec"),
    # Layer-0 write & scene parameter specs
    "IngestConfig": ("evidencescene.protocol.requests", "IngestConfig"),
    "SceneResetParams": ("evidencescene.protocol.requests", "SceneResetParams"),
    "SceneOpenParams": ("evidencescene.protocol.requests", "SceneOpenParams"),
    "ContactProposalParams": ("evidencescene.protocol.requests", "ContactProposalParams"),
    "ArticulationQueryParams": ("evidencescene.protocol.requests", "ArticulationQueryParams"),
    "TrackConfig": ("evidencescene.protocol.requests", "TrackConfig"),
    "PlaneHint": ("evidencescene.protocol.requests", "PlaneHint"),
    "HoldEntity": ("evidencescene.protocol.requests", "HoldEntity"),
    "ReleaseEntity": ("evidencescene.protocol.requests", "ReleaseEntity"),
    "RelocateEntity": ("evidencescene.protocol.requests", "RelocateEntity"),
    "LifecycleUpdate": ("evidencescene.protocol.requests", "LifecycleUpdate"),
    "ReceptacleSpec": ("evidencescene.protocol.requests", "ReceptacleSpec"),
    "RegionMergeParams": ("evidencescene.protocol.requests", "RegionMergeParams"),
    "RegionClearParams": ("evidencescene.protocol.requests", "RegionClearParams"),
    "PrismaticFixtureSpec": ("evidencescene.protocol.requests", "PrismaticFixtureSpec"),
    "RevoluteFixtureSpec": ("evidencescene.protocol.requests", "RevoluteFixtureSpec"),
    "ReanchorFixtureSpec": ("evidencescene.protocol.requests", "ReanchorFixtureSpec"),
    "PixelQueryItem": ("evidencescene.protocol.requests", "PixelQueryItem"),
    "RoiChangeQuery": ("evidencescene.protocol.requests", "RoiChangeQuery"),
    "DropSlotQueryParams": ("evidencescene.protocol.requests", "DropSlotQueryParams"),
    "EntityUpdateSpec": ("evidencescene.protocol.requests", "EntityUpdateSpec"),
    "RegionMemorySpec": ("evidencescene.protocol.requests", "RegionMemorySpec"),
    "FixtureSpec": ("evidencescene.protocol.requests", "FixtureSpec"),
    # Layer-0 algebraic query specs (Clearance, Verification, Precision)
    "ClearanceQuery": ("evidencescene.protocol.queries", "ClearanceQuery"),
    "VerificationCheck": ("evidencescene.protocol.queries", "VerificationCheck"),
    "PrecisionQuery": ("evidencescene.protocol.queries", "PrecisionQuery"),
    "SweptPathQuery": ("evidencescene.protocol.queries", "SweptPathQuery"),
    "ContactCandidateBinding": ("evidencescene.protocol.queries", "ContactCandidateBinding"),
    "CorridorQuery": ("evidencescene.protocol.queries", "CorridorQuery"),
    "ToolTipQuery": ("evidencescene.protocol.queries", "ToolTipQuery"),
    "WholeArmTrajectoryQuery": ("evidencescene.protocol.queries", "WholeArmTrajectoryQuery"),
    "ContactCheck": ("evidencescene.protocol.queries", "ContactCheck"),
    "RelocationCheck": ("evidencescene.protocol.queries", "RelocationCheck"),
    "StabilityCheck": ("evidencescene.protocol.queries", "StabilityCheck"),
    "ContainmentCheck": ("evidencescene.protocol.queries", "ContainmentCheck"),
    "GraspRetentionCheck": ("evidencescene.protocol.queries", "GraspRetentionCheck"),
    "SeparationCheck": ("evidencescene.protocol.queries", "SeparationCheck"),
    "LiftEvacuationCheck": ("evidencescene.protocol.queries", "LiftEvacuationCheck"),
    "SurfaceContinuityCheck": ("evidencescene.protocol.queries", "SurfaceContinuityCheck"),
    "ForegroundQuery": ("evidencescene.protocol.queries", "ForegroundQuery"),
    "PrecisionFeatureQuery": ("evidencescene.protocol.queries", "PrecisionFeatureQuery"),
    "MatingAlignmentQuery": ("evidencescene.protocol.queries", "MatingAlignmentQuery"),
    # Layer-0 typed frozen Receipts
    "WriteReceipt": ("evidencescene.protocol.receipts", "WriteReceipt"),
    "IngestReceipt": ("evidencescene.protocol.receipts", "IngestReceipt"),
    "TrackReceipt": ("evidencescene.protocol.receipts", "TrackReceipt"),
    "ReceptacleReceipt": ("evidencescene.protocol.receipts", "ReceptacleReceipt"),
    "SnapshotReceipt": ("evidencescene.protocol.receipts", "SnapshotReceipt"),
    "EntitiesReceipt": ("evidencescene.protocol.receipts", "EntitiesReceipt"),
    "ChangeReceipt": ("evidencescene.protocol.receipts", "ChangeReceipt"),
    "PixelsReceipt": ("evidencescene.protocol.receipts", "PixelsReceipt"),
    "PinnedCursorsReceipt": ("evidencescene.protocol.receipts", "PinnedCursorsReceipt"),
    "RoiObservationReceipt": ("evidencescene.protocol.receipts", "RoiObservationReceipt"),
    "ContactProposalsReceipt": ("evidencescene.protocol.receipts", "ContactProposalsReceipt"),
    "DropSlotsReceipt": ("evidencescene.protocol.receipts", "DropSlotsReceipt"),
    "ClearanceReceipt": ("evidencescene.protocol.receipts", "ClearanceReceipt"),
    "ArticulationReceipt": ("evidencescene.protocol.receipts", "ArticulationReceipt"),
    "VerificationReceipt": ("evidencescene.protocol.receipts", "VerificationReceipt"),
    "PrecisionReceipt": ("evidencescene.protocol.receipts", "PrecisionReceipt"),
    "VoAlignmentReceipt": ("evidencescene.protocol.receipts", "VoAlignmentReceipt"),
    "ViewerReceipt": ("evidencescene.protocol.receipts", "ViewerReceipt"),
}

__all__ = sorted({"__version__", *_LAZY_SYMBOLS})


def __getattr__(name: str) -> Any:
    if name in _LAZY_SYMBOLS:
        mod_name, attr_name = _LAZY_SYMBOLS[name]
        value = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = value
        return value
    if name in ("SceneService", "SceneHTTPServer"):
        raise AttributeError(
            f"module 'evidencescene' no longer exports {name!r}; server entrypoints moved to "
            "'evidencescene.server' to keep the package root Layer-0 pure. "
            "Use `from evidencescene.server import SceneService`."
        )
    raise AttributeError(f"module 'evidencescene' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
