"""EvidenceScene: The Spatial Engine for Robot Agents.

Project Page: https://tiwater.github.io/evidencescene/
Repository:   https://github.com/tiwater/evidencescene
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.13.0"

_LAZY_SYMBOLS: dict[str, tuple[str, str]] = {
    # SDK entrypoints & service host
    "SceneClient": ("evidencescene.client.scene_client", "SceneClient"),
    "SceneHandle": ("evidencescene.client.scene_client", "SceneHandle"),
    "SceneWriter": ("evidencescene.client.scene_client", "SceneWriter"),
    "SceneQueries": ("evidencescene.client.scene_client", "SceneQueries"),
    "SceneViewer": ("evidencescene.client.scene_client", "SceneViewer"),
    "SceneWatcher": ("evidencescene.client.scene_client", "SceneWatcher"),
    "SceneService": ("evidencescene.service.scene_service", "SceneService"),
    "SceneHTTPServer": ("evidencescene.service.http_server", "SceneHTTPServer"),
    # Core sensor & geometric value types
    "CalibratedRGBDFrame": ("evidencescene.primitives.calibrated_frame", "CalibratedRGBDFrame"),
    "Capsule3D": ("evidencescene.volumetric", "Capsule3D"),
    "ContactObservationInput": ("evidencescene.contact_verification", "ContactObservationInput"),
    "EntityMaskHint2D": ("evidencescene.volumetric", "EntityMaskHint2D"),
    "EntityObservationHint": ("evidencescene.spatial_runtime", "EntityObservationHint"),
    "OrientedBox3D": ("evidencescene.volumetric", "OrientedBox3D"),
    "PlaneHint": ("evidencescene.spatial_runtime", "PlaneHint"),
    "PrecisionFeature3D": ("evidencescene.volumetric", "PrecisionFeature3D"),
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
    "RobotState": ("evidencescene.protocol.robot", "RobotState"),
    "EffectorState": ("evidencescene.protocol.robot", "EffectorState"),
    "GripperSpec": ("evidencescene.protocol.robot", "GripperSpec"),
    "ReachCapabilitySpec": ("evidencescene.protocol.robot", "ReachCapabilitySpec"),
    # Layer-0 write & scene parameter specs
    "IngestConfig": ("evidencescene.protocol.requests", "IngestConfig"),
    "TrackConfig": ("evidencescene.protocol.requests", "TrackConfig"),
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
    raise AttributeError(f"module 'evidencescene' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
