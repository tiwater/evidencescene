"""Layer-0 transport-agnostic wire contracts, errors, and binary/SHM frame codecs."""

from __future__ import annotations

from evidencescene.protocol.errors import (
    InvalidRequestError,
    RevisionConflict,
    SceneAlreadyExistsError,
    SceneCapacityError,
    SceneNotFoundError,
    SceneStateError,
    ServiceTransportError,
    error_from_payload,
)
from evidencescene.protocol.frame_wire import (
    BINARY_FRAMES_MIME,
    SHM_FRAMES_MIME,
    WireFrame,
    WireMaskHint,
    decode_binary_envelope,
    decode_shm_envelope,
    encode_binary_envelope,
    open_shm_envelope,
)
from evidencescene.protocol.requests import (
    DropSlotQueryParams,
    PixelQueryItem,
    ReachCapabilitySpec,
    ReanchorRevoluteParams,
    ReceptacleStabilityParams,
    RegionMergeParams,
)
from evidencescene.protocol.transport import LocalServiceDispatch, ServiceTransport
from evidencescene.protocol.types import (
    PROTOCOL_VERSION,
    ChangeEventBatch,
    ChangeRecord,
    SceneCursor,
    SceneInfo,
    json_sanitize,
)

__all__ = [
    "BINARY_FRAMES_MIME",
    "ChangeEventBatch",
    "ChangeRecord",
    "DropSlotQueryParams",
    "InvalidRequestError",
    "LocalServiceDispatch",
    "PROTOCOL_VERSION",
    "PixelQueryItem",
    "ReachCapabilitySpec",
    "ReanchorRevoluteParams",
    "ReceptacleStabilityParams",
    "RegionMergeParams",
    "RevisionConflict",
    "SHM_FRAMES_MIME",
    "SceneAlreadyExistsError",
    "SceneCapacityError",
    "SceneCursor",
    "SceneInfo",
    "SceneNotFoundError",
    "SceneStateError",
    "ServiceTransport",
    "ServiceTransportError",
    "WireFrame",
    "WireMaskHint",
    "decode_binary_envelope",
    "decode_shm_envelope",
    "encode_binary_envelope",
    "error_from_payload",
    "json_sanitize",
    "open_shm_envelope",
]
