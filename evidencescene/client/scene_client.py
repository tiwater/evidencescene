"""EvidenceScene SDK for local and remote services. The client requires only the protocol and standard library."""

from __future__ import annotations

from evidencescene.protocol.types import _BoundSceneId

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from evidencescene.client._snapshot_handle import Snapshot
from evidencescene.client.transports import HttpTransport, LocalTransport
from evidencescene.protocol.errors import InvalidRequestError, ServiceTransportError
from evidencescene.protocol.queries import (
    CONTACT_CERTIFICATION_VERSION,
    ClearanceQuery,
    ContactCandidateBinding,
    ContactCheck,
    CorridorQuery,
    PrecisionQuery,
    SweptPathQuery,
    ToolTipQuery,
    VerificationCheck,
    WholeArmTrajectoryQuery,
)
from evidencescene.protocol.receipts import (
    ArticulationReceipt,
    ChangeReceipt,
    ClearanceReceipt,
    ContactProposalsReceipt,
    DropSlotsReceipt,
    EntitiesReceipt,
    IngestReceipt,
    PinnedCursorsReceipt,
    PixelsReceipt,
    PrecisionReceipt,
    ReceptacleReceipt,
    RoiObservationReceipt,
    SnapshotReceipt,
    TrackReceipt,
    VerificationReceipt,
    ViewerReceipt,
    VoAlignmentReceipt,
    WriteReceipt,
)
from evidencescene.protocol.observations import (
    INGEST_MODES,
    INGEST_MODE_FULL,
    INGEST_MODE_TRACK,
    FrameObservation,
    Observation,
    ObservationReceipt,
    RobotObservation,
)
from evidencescene.protocol.requests import (
    CONTACT_MODES,
    SceneOpenParams,
    SceneResetParams,
    ArticulationQueryParams,
    ContactProposalParams,
    DropSlotQueryParams,
    EntityUpdateSpec,
    FixtureSpec,
    IngestConfig,
    PixelQueryItem,
    PlaneHint,
    ReceptacleSpec,
    RegionMemorySpec,
    RoiChangeQuery,
    TrackConfig,
)
from evidencescene.protocol.robot import (
    GripperSpec,
    ReachCapabilitySpec,
    RobotSpec,
    RobotState,
)
from evidencescene.protocol.transport import LocalServiceDispatch, ServiceTransport
from evidencescene.protocol.types import ChangeEventBatch, SceneCursor, SceneInfo, ServiceHealth


def _cursor_opt(
    value: SceneCursor | Mapping[str, Any] | None,
    *,
    default_scene_id: str | None = None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        raw = value.get("cursor", value) if "cursor" in value and isinstance(value.get("cursor"), Mapping) else value
        if "epoch" in raw and "revision" in raw and not raw.get("scene_id"):
            if default_scene_id:
                return SceneCursor(str(default_scene_id), int(raw["epoch"]), int(raw["revision"])).to_dict()
            return {"epoch": int(raw["epoch"]), "revision": int(raw["revision"])}
    return SceneCursor.from_any(value, default_scene_id=default_scene_id).to_dict()


def _serialize_plane_hint(hint: Any) -> dict[str, Any] | None:
    """Serialize a Layer-0 :class:`PlaneHint` for the wire.

    Accepts the L0 dataclass or an equivalent mapping. The field names are NOT
    duck-typed here: `PlaneHint` is a Layer-0 type imported from `protocol`, so this
    module depends only on `protocol` and renaming a field cannot silently break it.
    """
    if hint is None:
        return None
    if isinstance(hint, PlaneHint):
        return hint.to_dict()
    if isinstance(hint, Mapping):
        return PlaneHint.from_dict(hint).to_dict()
    raise TypeError(
        f"plane_hint must be a PlaneHint or Mapping, got {type(hint).__name__}"
    )


class SceneWriter:
    """Plane 1 (Write / Command): MVCC robot state, sensor ingestion, 4D tracking, and world mutations."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = scene_id

    def upsert_robot(
        self,
        spec: RobotSpec,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> WriteReceipt:
        """Register or update static geometric robot morphology in ``SceneStore``."""
        raw = self._transport.write(
            self._scene_id,
            "upsert_robot",
            {
                "robot_spec": spec.to_payload(),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
                "transaction_id": transaction_id,
            },
        )
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def update_robot(
        self,
        state: RobotState,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> WriteReceipt:
        """Commit high-rate dynamic robot kinematics and atomically sync held-entity lifecycles."""
        raw = self._transport.write(
            self._scene_id,
            "update_robot",
            {
                "robot_state": state.to_payload(),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
                "transaction_id": transaction_id,
            },
        )
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def ingest_frames(
        self,
        frames: Sequence[Any],
        *,
        config: IngestConfig | None = None,
        robot_state: RobotState | None = None,
        plane_hint: Any = None,
        roi_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
        entity_hints: Sequence[Any] = (),
        mask_hints: Sequence[Any] = (),
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> IngestReceipt:
        """Ingest calibrated RGB-D frames (with optional atomic frame-synced ``robot_state``)."""
        cfg = config if config is not None else IngestConfig()
        payload: dict[str, Any] = {
            **cfg.to_payload(),
            "robot_state": robot_state.to_payload() if robot_state is not None else None,
            "plane_hint": _serialize_plane_hint(plane_hint),
            "roi_bounds_m": (
                [[float(a), float(b)] for a, b in roi_bounds_m] if roi_bounds_m is not None else None
            ),
            "entity_hints": list(entity_hints),
            "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            "transaction_id": transaction_id,
        }
        raw = self._transport.write(
            self._scene_id,
            "ingest_frames",
            payload,
            frames=frames,
            mask_hints=mask_hints,
        )
        return IngestReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def track_step(
        self,
        frames: Sequence[Any],
        *,
        config: TrackConfig | None = None,
        robot_state: RobotState | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> TrackReceipt:
        """Run full or sub-step (``TrackConfig(fast=True)``) 4D tracking (with optional frame-synced ``robot_state``)."""
        cfg = config if config is not None else TrackConfig()
        payload: dict[str, Any] = {
            **cfg.to_payload(),
            "robot_state": robot_state.to_payload() if robot_state is not None else None,
            "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
            "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            "transaction_id": transaction_id,
        }
        raw = self._transport.write(self._scene_id, "track_step", payload, frames=frames)
        return TrackReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def update_region_memory(
        self,
        params: RegionMemorySpec,
        frames: Sequence[Any] = (),
        *,
        robot_state: RobotState | None = None,
        mask_hints: Sequence[Any] = (),
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> WriteReceipt:
        """Merge close-up frames into (``RegionMergeParams``) or clear (``RegionClearParams``) persistent region memory."""
        payload: dict[str, Any] = {
            **params.to_payload(),
            "robot_state": robot_state.to_payload() if robot_state is not None else None,
            "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            "transaction_id": transaction_id,
        }
        raw = self._transport.write(
            self._scene_id,
            "update_region_memory",
            payload,
            frames=frames,
            mask_hints=mask_hints,
        )
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def bind_entity(
        self,
        entity_id: str,
        camera_id: str,
        pixel_uv: Sequence[int],
        *,
        station_xyyaw: Sequence[float] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> WriteReceipt:
        """Bind a persistent semantic entity ID to a calibrated 2D pixel observation."""
        raw = self._transport.write(
            self._scene_id,
            "bind_entity",
            {
                "entity_id": str(entity_id),
                "camera_id": str(camera_id),
                "pixel_uv": [int(pixel_uv[0]), int(pixel_uv[1])],
                "station_xyyaw": [float(v) for v in station_xyyaw] if station_xyyaw is not None else None,
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
                "transaction_id": transaction_id,
            },
        )
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def update_entity(
        self,
        entity_id: str,
        state: EntityUpdateSpec,
        *,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> WriteReceipt:
        """Apply a typed entity state transition (``HoldEntity | ReleaseEntity | RelocateEntity | LifecycleUpdate``)."""
        payload: dict[str, Any] = {
            "entity_id": str(entity_id),
            **state.to_payload(),
            "before_cursor": _cursor_opt(before_cursor, default_scene_id=self._scene_id),
            "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
            "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            "transaction_id": transaction_id,
        }
        raw = self._transport.write(self._scene_id, "update_entity", payload)
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def upsert_receptacle(
        self,
        spec: ReceptacleSpec,
        *,
        mask_bool_hw: Any | None = None,
        mask_hints: Sequence[Any] = (),
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> ReceptacleReceipt:
        """Register or update a persistent 3D container/surface receptacle from a declarative spec."""
        eff_masks: list[Any] = list(mask_hints or ())
        if mask_bool_hw is not None:
            eff_masks.insert(
                0,
                {
                    "camera_id": str(spec.camera_id or ""),
                    "mask_bool_hw": mask_bool_hw,
                    "hint_id": f"receptacle:{spec.receptacle_id}",
                    "source_id": "upsert_receptacle",
                },
            )
        payload: dict[str, Any] = {
            **spec.to_payload(),
            "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
            "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            "transaction_id": transaction_id,
        }
        raw = self._transport.write(
            self._scene_id,
            "upsert_receptacle",
            payload,
            mask_hints=eff_masks,
        )
        return ReceptacleReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def upsert_fixture(
        self,
        spec: FixtureSpec,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> WriteReceipt:
        """Register or re-anchor an articulated fixture (``PrismaticFixtureSpec | RevoluteFixtureSpec | ReanchorFixtureSpec``)."""
        payload: dict[str, Any] = {
            **spec.to_payload(),
            "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
            "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            "transaction_id": transaction_id,
        }
        raw = self._transport.write(self._scene_id, "upsert_fixture", payload)
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def select_surface_target(
        self,
        entity_id: str,
        *,
        point_index: int | None = None,
        target_xyz_m: Sequence[float] | None = None,
        reviewer_id: str = "operator",
        reason: str = "operator_selection",
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> WriteReceipt:
        """Commit an operator-reviewed measured surface vertex on ``entity_id``."""
        raw = self._transport.write(
            self._scene_id,
            "select_surface_target",
            {
                "entity_id": str(entity_id),
                "point_index": point_index,
                "target_xyz_m": [float(v) for v in target_xyz_m] if target_xyz_m is not None else None,
                "reviewer_id": str(reviewer_id),
                "reason": str(reason),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
                "transaction_id": transaction_id,
            },
        )
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)


class SceneQueries:
    """Plane 2 (Query): 12 strictly orthogonal, read-only, cursor-pinned spatial queries (zero ``**options``)."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = scene_id

    def _call(
        self,
        query_name: str,
        payload: Mapping[str, Any],
        *,
        frames: Sequence[Any] | None = None,
        mask_hints: Sequence[Any] = (),
    ) -> Any:
        return self._transport.query(
            self._scene_id,
            query_name,
            payload,
            frames=frames,
            mask_hints=mask_hints,
        )

    def snapshot(
        self,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> SnapshotReceipt:
        """Read the full cursor-pinned MVCC scene snapshot (entities, lifecycles, surfaces, robot_specs/states)."""
        raw = self._call(
            "snapshot",
            {
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        return SnapshotReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def entities(
        self,
        *,
        entity_id: str | None = None,
        states: Sequence[str] | None = None,
        include_projected_bboxes: bool = True,
        include_lifecycles: bool = True,
        include_tracks: bool = True,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> EntitiesReceipt:
        """Unified entity readout returning 3D states, lifecycle records, and 4D tracks."""
        raw = self._call(
            "entities",
            {
                "entity_id": entity_id,
                "states": list(states) if states is not None else None,
                "include_projected_bboxes": bool(include_projected_bboxes),
                "include_lifecycles": bool(include_lifecycles),
                "include_tracks": bool(include_tracks),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        return EntitiesReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def query_pixels(
        self,
        queries: Sequence[PixelQueryItem | Mapping[str, Any]] = (),
        *,
        mode: str = "depth",
        frames: Sequence[Any] = (),
        mask_hints: Sequence[Any] = (),
        plane_z_m: float | None = None,
        region_id: str | None = None,
        entity_id: str | None = None,
        dedup_radius_m: float = 0.045,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> PixelsReceipt:
        """Backproject calibrated 2D pixels ``(camera_id, u, v, patch_radius_px)`` to 3D world coords & surface normals."""
        if mode == "rgb_ray_plane":
            if queries:
                raise ValueError("RGB ray-plane mode accepts mask hints instead of pixel items")
            raw = self._call("query_pixels", {
                "mode": mode, "plane_z_m": plane_z_m, "region_id": region_id, "entity_id": entity_id,
                "dedup_radius_m": dedup_radius_m, "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            }, frames=frames, mask_hints=mask_hints)
            return PixelsReceipt.from_dict(raw, default_scene_id=self._scene_id)
        if mode != "depth" or frames or mask_hints or plane_z_m is not None or entity_id is not None or region_id is not None:
            raise ValueError("Unsupported query_pixels mode or arguments")
        norm_q = [item.to_payload() if hasattr(item, "to_payload") else dict(item) for item in queries]
        raw = self._call(
            "query_pixels",
            {
                "queries": norm_q,
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        return PixelsReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def observe_roi(
        self,
        camera_id: str,
        *,
        bbox_px: Sequence[float] | None = None,
        zoom: float = 1.0,
        include_rgb_crop: bool = False,
        reference_rgb_patch: Any | None = None,
        reference_lab: Sequence[float] | None = None,
        read_symbols: bool = False,
        max_keypoints: int = 12,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> RoiObservationReceipt:
        """Cursor-pinned read-only calibrated ROI inspection returning crop intrinsics, depth quantiles, appearance, keypoints, and entities."""
        ref_patch_payload = reference_rgb_patch.tolist() if hasattr(reference_rgb_patch, "tolist") else reference_rgb_patch
        raw = self._call(
            "observe_roi",
            {
                "camera_id": str(camera_id),
                "bbox_px": [float(v) for v in bbox_px] if bbox_px is not None else None,
                "zoom": float(zoom),
                "include_rgb_crop": bool(include_rgb_crop),
                "reference_rgb_patch": ref_patch_payload,
                "reference_lab": [float(v) for v in reference_lab] if reference_lab is not None else None,
                "read_symbols": bool(read_symbols),
                "max_keypoints": int(max_keypoints),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        return RoiObservationReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def align_vo_frame(
        self,
        frame: Any,
        *,
        dynamic_entities: Mapping[str, Any] | None = None,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> VoAlignmentReceipt:
        """Run read-only Schur-gated RGB-D visual odometry alignment for a single calibrated frame."""
        raw = self._call(
            "align_vo_frame",
            {
                "dynamic_entities": dynamic_entities,
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
            frames=[frame],
        )
        return VoAlignmentReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def changes(
        self,
        before_cursor: SceneCursor | Mapping[str, Any] | None = None,
        after_cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        entity_ids: Sequence[str] | None = None,
        roi: RoiChangeQuery | None = None,
        translation_threshold_m: float = 0.012,
        rotation_threshold_deg: float = 8.0,
        lift_threshold_m: float = 0.015,
    ) -> ChangeReceipt:
        """Unified pre/post scene diff combining 3D entity deltas and/or local 3D ROI micro-change."""
        raw = self._call(
            "changes",
            {
                "before_cursor": _cursor_opt(before_cursor, default_scene_id=self._scene_id),
                "after_cursor": _cursor_opt(after_cursor, default_scene_id=self._scene_id),
                "entity_ids": list(entity_ids) if entity_ids is not None else None,
                "roi": roi.to_payload() if roi is not None else None,
                "translation_threshold_m": float(translation_threshold_m),
                "rotation_threshold_deg": float(rotation_threshold_deg),
                "lift_threshold_m": float(lift_threshold_m),
            },
        )
        return ChangeReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def check_clearance(
        self,
        query: Sequence[Any] | ClearanceQuery,
        *,
        robot_id: str = "default",
        effector_id: str = "default",
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> ClearanceReceipt:
        """Unified tri-state 3D clearance query (bare ``waypoints`` | ``SweptPathQuery`` | ``ContactCandidateBinding`` | ``CorridorQuery`` | ``ToolTipQuery`` | ``WholeArmTrajectoryQuery``)."""
        if isinstance(query, ContactCandidateBinding):
            q_spec: ClearanceQuery = SweptPathQuery(waypoints=(), held_obb=None, contact_candidate=query)
        elif isinstance(query, (SweptPathQuery, CorridorQuery, ToolTipQuery, WholeArmTrajectoryQuery)):
            q_spec = query
        elif isinstance(query, Sequence) and not isinstance(query, (str, bytes)):
            q_spec = SweptPathQuery(waypoints=tuple(query))
        else:
            raise InvalidRequestError(
                "check_clearance expects a waypoints sequence or SweptPathQuery | ContactCandidateBinding | CorridorQuery | ToolTipQuery | WholeArmTrajectoryQuery"
            )
        raw = self._call(
            "check_clearance",
            {
                **q_spec.to_payload(),
                "robot_id": str(robot_id),
                "effector_id": str(effector_id),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        receipt = ClearanceReceipt.from_dict(raw, default_scene_id=self._scene_id)
        if (isinstance(q_spec, SweptPathQuery) and q_spec.contact_candidate is not None
                and receipt.status == "clear" and raw.get("contact_certification") != CONTACT_CERTIFICATION_VERSION):
            raise ServiceTransportError("Service did not confirm measured contact patch certification")
        return receipt

    def propose_contacts(
        self,
        entity_id: str,
        params: ContactProposalParams | None = None,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> ContactProposalsReceipt:
        """Synthesize ranked Top-K 6-DoF geometric contact proposals using registered MVCC robot geometry.

        A ready receipt contains candidates with measured target contacts and a clear
        pregrasp-to-grasp sweep at the receipt cursor. Replay a candidate with its ID,
        cursor and queried effector. The suggested opening is the opening checked.
        An unknown receipt identifies missing evidence and may include unverified poses.
        """
        q = params if params is not None else ContactProposalParams()
        cmode = str(q.contact_mode or "auto").strip().lower()
        if cmode not in CONTACT_MODES:
            raise InvalidRequestError(
                f"Unsupported contact_mode {q.contact_mode!r}; expected one of {sorted(CONTACT_MODES)}"
            )
        eff_masks: list[Any] = list(q.mask_hints or ())
        if q.entity_mask_by_camera:
            for cid_e, m_e in q.entity_mask_by_camera.items():
                if m_e is not None:
                    eff_masks.append(
                        {
                            "camera_id": str(cid_e),
                            "mask_bool_hw": m_e,
                            "hint_id": f"contact:{entity_id}:{cid_e}",
                            "source_id": "propose_contacts",
                        }
                    )
        obb_payload: Any = None
        if q.entity_obb is not None:
            if hasattr(q.entity_obb, "to_dict") and callable(q.entity_obb.to_dict):
                obb_payload = dict(q.entity_obb.to_dict())
            elif isinstance(q.entity_obb, Mapping):
                obb_payload = dict(q.entity_obb)
            else:
                obb_payload = q.entity_obb
        payload: dict[str, Any] = {
            "entity_id": str(entity_id),
            "contact_mode": cmode,
            "keep_upright": bool(q.keep_upright),
            "max_tilt_rad": float(q.max_tilt_rad) if q.max_tilt_rad is not None else None,
            "max_candidates": max(1, int(q.max_candidates)),
            "robot_id": str(q.robot_id),
            "effector_id": str(q.effector_id),
            "gripper_override": q.gripper_override.to_payload() if q.gripper_override is not None else None,
            "reach_override": q.reach_override.to_payload() if q.reach_override is not None else None,
            "include_grasp_geometry": bool(q.include_grasp_geometry),
            "seed_world_xyz_m": [float(v) for v in q.seed_world_xyz_m] if q.seed_world_xyz_m is not None else None,
            "push_target_xy_m": (
                [float(q.push_target_xy_m[0]), float(q.push_target_xy_m[1])]
                if q.push_target_xy_m is not None
                else None
            ),
            "entity_obb": obb_payload,
            "support_plane_z_m": float(q.support_plane_z_m) if q.support_plane_z_m is not None else None,
            "avoid_parts": [str(a) for a in q.avoid_parts],
            "part_regions_3d": dict(q.part_regions_3d) if q.part_regions_3d is not None else None,
            "external_part_scores": dict(q.external_part_scores) if q.external_part_scores is not None else None,
            "prior_label_or_spec_id": (
                str(q.prior_label_or_spec_id) if q.prior_label_or_spec_id is not None else None
            ),
            "prior_spec": (
                q.prior_spec.to_dict()
                if hasattr(q.prior_spec, "to_dict") and callable(q.prior_spec.to_dict)
                else (dict(q.prior_spec) if isinstance(q.prior_spec, Mapping) else None)
            ),
            "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
            "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
        }
        raw = self._call("propose_contacts", payload, mask_hints=eff_masks)
        receipt = ContactProposalsReceipt.from_dict(raw, default_scene_id=self._scene_id)
        if receipt.status == "ready" and raw.get("contact_certification") != CONTACT_CERTIFICATION_VERSION:
            raise ServiceTransportError("Service did not confirm measured contact patch certification")
        return receipt

    def propose_drop_slots(
        self,
        region_id: str,
        *,
        item: str | tuple[float, float] | None = None,
        spec: DropSlotQueryParams | None = None,
        robot_id: str = "default",
        effector_id: str = "default",
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> DropSlotsReceipt:
        """Query ranked collision-free drop slots (auto-resolves held item & robot reach when registered)."""
        item_payload: Any = None
        if isinstance(item, str):
            item_payload = str(item)
        elif item is not None:
            item_payload = [float(item[0]), float(item[1])]
        spec_payload = spec.to_payload() if spec is not None else {}
        spec_payload["region_id"] = str(region_id)
        raw = self._call(
            "propose_drop_slots",
            {
                "region_id": str(region_id),
                "item": item_payload,
                "spec": spec_payload,
                "robot_id": str(robot_id),
                "effector_id": str(effector_id),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        return DropSlotsReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def query_articulation(
        self,
        fixture_id: str,
        params: ArticulationQueryParams | None = None,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> ArticulationReceipt:
        """Read-only articulation query (revolute or prismatic) from registered baselines or stateless 3D state.

        Parameters live in the closed :class:`ArticulationQueryParams` spec; this used to be
        a 13-parameter flat keyword-only signature with six bare numeric thresholds.
        """
        q = params if params is not None else ArticulationQueryParams()
        raw = self._call(
            "query_articulation",
            {
                "fixture_id": str(fixture_id),
                "kind": str(q.kind),
                "hinge_xyz_m": [float(v) for v in q.hinge_xyz_m] if q.hinge_xyz_m is not None else None,
                "axis_xyz": [float(v) for v in q.axis_xyz] if q.axis_xyz is not None else None,
                "before_cursor": _cursor_opt(q.before_cursor, default_scene_id=self._scene_id),
                "closed_threshold_rad": float(q.closed_threshold_rad),
                "open_threshold_rad": float(q.open_threshold_rad),
                "max_opening_angle_rad": float(q.max_opening_angle_rad),
                "closed_threshold_m": float(q.closed_threshold_m),
                "open_threshold_m": float(q.open_threshold_m),
                "max_travel_m": float(q.max_travel_m),
                "camera_ids": list(q.camera_ids) if q.camera_ids is not None else None,
                "robot_id": str(q.robot_id),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        return ArticulationReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def verify(
        self,
        check: VerificationCheck,
        *,
        robot_id: str = "default",
        effector_id: str = "default",
        mask_bool_hw: Any | None = None,
        mask_hints: Sequence[Any] = (),
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> VerificationReceipt:
        """Unified typed post-action physical verification across all 8 ``VerificationCheck`` specs."""
        chk_payload = check.to_payload()
        eff_masks: list[Any] = list(mask_hints or ())
        if mask_bool_hw is not None:
            cam_id = chk_payload.get("camera_id") or ""
            tgt = chk_payload.get("region_id") or chk_payload.get("entity_id") or "target"
            eff_masks.insert(
                0,
                {
                    "camera_id": str(cam_id),
                    "mask_bool_hw": mask_bool_hw,
                    "hint_id": f"verify:{chk_payload.get('kind', 'check')}:{tgt}",
                    "source_id": "verify",
                },
            )
        payload: dict[str, Any] = {
            **chk_payload,
            "robot_id": str(robot_id),
            "effector_id": str(effector_id),
            "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
            "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
        }
        raw = self._call("verify", payload, mask_hints=eff_masks)
        receipt = VerificationReceipt.from_dict(raw, default_scene_id=self._scene_id)
        if isinstance(check, ContactCheck) and receipt.details.get("expect_contact") is not check.expect_contact:
            raise ServiceTransportError("Contact verification requires a service that confirms the requested contact expectation")
        return receipt

    def measure_precision(
        self,
        query: PrecisionQuery,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> PrecisionReceipt:
        """Millimeter-scale metrology (``ForegroundQuery | PrecisionFeatureQuery | MatingAlignmentQuery``)."""
        raw = self._call(
            "measure_precision",
            {
                **query.to_payload(),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        return PrecisionReceipt.from_dict(raw, default_scene_id=self._scene_id)


class SceneViewer:
    """Cursor-pinned scene geometry and camera projections."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = scene_id

    def surfels(
        self,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> ViewerReceipt:
        raw = self._transport.view(
            self._scene_id,
            "surfels",
            {"expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id)},
        )
        return ViewerReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def surface_target_view(
        self,
        entity_id: str,
        *,
        include_voxel_components: bool = False,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> ViewerReceipt:
        """Read the entity surface in the scene frame at a retained cursor.

        With include_voxel_components, data.voxel_components partitions the attributed
        occupancy into 26-connected sets. Each component_id is a relation endpoint scoped
        to the returned cursor. relation_edges link each component to its indexed entity
        through voxel_component_of. cells_ijk are integer scene grid coordinates, with each
        cell spanning [ijk, ijk + 1) times voxel_size_m. Missing evidence yields unknown.
        """
        raw = self._transport.view(
            self._scene_id,
            "surface_target_view",
            {"entity_id": str(entity_id), "include_voxel_components": bool(include_voxel_components),
             "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
             "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id)},
        )
        receipt = ViewerReceipt.from_dict(raw, default_scene_id=self._scene_id)
        if include_voxel_components and "voxel_components" not in receipt.data:
            raise ServiceTransportError("Service did not return the requested voxel components")
        return receipt

    def views_metadata(
        self,
        *,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> ViewerReceipt:
        """Public read-only camera/supporting-observation/reference-pose metadata for ``at_cursor``."""
        raw = self._transport.view(
            self._scene_id,
            "views_metadata",
            {
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        return ViewerReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def project_active_entities(
        self,
        camera_obs_or_id: Any,
        *,
        include_affordances: bool = True,
        query_points_xyz_m: Mapping[str, Sequence[float]] | None = None,
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.018,
        occluder_margin_m: float = 0.015,
        patch_radius_px: int = 2,
        at_cursor: SceneCursor | Mapping[str, Any] | None = None,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
    ) -> ViewerReceipt:
        raw = self._transport.view(
            self._scene_id,
            "project_active_entities",
            {
                "camera_obs_or_id": camera_obs_or_id,
                "include_affordances": bool(include_affordances),
                "query_points_xyz_m": query_points_xyz_m,
                "surface_tol_m": float(surface_tol_m),
                "free_margin_m": float(free_margin_m),
                "occluder_margin_m": float(occluder_margin_m),
                "patch_radius_px": int(patch_radius_px),
                "at_cursor": _cursor_opt(at_cursor, default_scene_id=self._scene_id),
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
            },
        )
        return ViewerReceipt.from_dict(raw, default_scene_id=self._scene_id)


class SceneWatcher:
    """Plane 4 (Watch): reactive change and 4D dynamic-event subscriptions."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = scene_id

    def changes_since(self, cursor: SceneCursor | Mapping[str, Any]) -> ChangeEventBatch:
        return self._transport.changes_since(
            self._scene_id,
            SceneCursor.from_any(cursor, default_scene_id=self._scene_id),
        )

    def wait_for_changes(
        self,
        cursor: SceneCursor | Mapping[str, Any],
        *,
        timeout_s: float | None = 5.0,
    ) -> ChangeEventBatch:
        return self._transport.wait_for_changes(
            self._scene_id,
            SceneCursor.from_any(cursor, default_scene_id=self._scene_id),
            timeout_s=timeout_s,
        )

    def watch(
        self,
        from_cursor: SceneCursor | Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        poll_interval_s: float = 0.5,
        stop_event: Any = None,
    ) -> Iterator[ChangeEventBatch]:
        cur = (
            SceneCursor.from_any(from_cursor, default_scene_id=self._scene_id)
            if from_cursor is not None
            else None
        )
        return self._transport.watch(
            self._scene_id,
            from_cursor=cur,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            stop_event=stop_event,
        )


class SceneHandle:
    """Client handle to one live stateful scene, exposing Write, Query, View, and Watch planes."""

    def __init__(self, transport: ServiceTransport, scene_id: str) -> None:
        self._transport = transport
        self._scene_id = scene_id
        self.writer = SceneWriter(transport, self._scene_id)
        self.queries = SceneQueries(transport, self._scene_id)
        self.viewer = SceneViewer(transport, self._scene_id)
        self.watcher = SceneWatcher(transport, self._scene_id)

    @property
    def scene_id(self) -> str:
        return str(self._scene_id)

    def info(self) -> SceneInfo:
        return SceneInfo.from_dict(self._transport.get_scene_info(self._scene_id))

    @property
    def cursor(self) -> SceneCursor:
        return self.info().cursor

    def pin_cursor(
        self,
        cursor: SceneCursor | Mapping[str, Any],
        *,
        label: str | None = None,
    ) -> WriteReceipt:
        """Pin a retained milestone cursor against snapshot, RGB-D, and clearance-field eviction."""
        raw = self._transport.write(
            self._scene_id,
            "pin_cursor",
            {"cursor": _cursor_opt(cursor, default_scene_id=self._scene_id), "label": label},
        )
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def unpin_cursor(self, cursor: SceneCursor | Mapping[str, Any]) -> WriteReceipt:
        """Release a previously pinned milestone cursor."""
        raw = self._transport.write(
            self._scene_id,
            "unpin_cursor",
            {"cursor": _cursor_opt(cursor, default_scene_id=self._scene_id)},
        )
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def pinned_cursors(self) -> PinnedCursorsReceipt:
        """List currently pinned milestone cursors for this scene."""
        res = self._transport.query(self._scene_id, "pinned_cursors", {})
        return PinnedCursorsReceipt.from_dict(res, default_scene_id=self._scene_id)

    def reset(
        self,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        reason: str = "explicit_reset",
        epoch_transform_4x4: Sequence[Sequence[float]] | None = None,
        preserve_fixtures: bool | None = None,
    ) -> WriteReceipt:
        raw = self._transport.reset_scene(
            self._scene_id,
            {
                "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self._scene_id),
                "reason": reason,
                "epoch_transform_4x4": (
                    [[float(v) for v in row] for row in epoch_transform_4x4]
                    if epoch_transform_4x4 is not None
                    else None
                ),
                "preserve_fixtures": bool(preserve_fixtures) if preserve_fixtures is not None else None,
            },
        )
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)

    def close(self) -> WriteReceipt:
        raw = self._transport.close_scene(self._scene_id)
        return WriteReceipt.from_dict(raw, default_scene_id=self._scene_id)


class Scene:
    """The evolving world selected by a scene id.

    A thin receiver over the existing write path. Every operation here delegates to the
    v0.13 planes, so the two surfaces observe the same MVCC store and the same cursors;
    this class only gives the proposed operation names and the batch-shaped ingest.

    The v0.13 handle and its planes keep working unchanged.
    """

    def __init__(self, handle: "SceneHandle") -> None:
        self._handle = handle

    @property
    def scene_id(self) -> str:
        return self._handle.scene_id

    @property
    def cursor(self) -> SceneCursor:
        return self._handle.cursor

    def observe(
        self,
        observations: Sequence[Observation | Mapping[str, Any]],
        *,
        mode: str = INGEST_MODE_FULL,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> ObservationReceipt:
        """Publish a nonempty batch of typed observations as one atomic input."""
        from evidencescene.protocol.observations import (
            FrameObservation,
            RobotObservation,
            parse_observation,
        )

        if mode not in INGEST_MODES:
            raise InvalidRequestError(
                f"observe mode must be one of {sorted(INGEST_MODES)}, got {mode!r}"
            )
        batch = [
            o if isinstance(o, (FrameObservation, RobotObservation)) else parse_observation(o)
            for o in observations
        ]
        if not batch:
            raise InvalidRequestError("observe requires a nonempty batch of observations")

        frames = [o.frame for o in batch if isinstance(o, FrameObservation)]
        readings = [o.robot_state for o in batch if isinstance(o, RobotObservation)]

        if mode == INGEST_MODE_TRACK and not frames:
            raise InvalidRequestError(
                "TRACK mode is valid only for batches containing frames; it makes no "
                "keyframe retention promise and a robot reading alone cannot be tracked"
            )

        # A batch is atomic: every sample in it must be published, or the batch is refused.
        # The write path takes one robot reading per call, so a batch carrying several
        # cannot be published atomically and must be rejected rather than partly dropped.
        if len(readings) > 1:
            raise InvalidRequestError(
                f"a batch may carry at most one robot reading, got {len(readings)}; the write "
                "path publishes one reading per call and cannot make several atomic. Submit "
                "them as separate batches, or wait for a batch write path."
            )

        refs = tuple(
            {"kind": type(o).__name__, "source_id": o.source_id, "clock_id": o.clock_id, "observation_ns": o.observation_ns}
            for o in batch
        )
        # The service hashes the full request before retry lookup. Include producer
        # provenance in that request even for two producers delivering identical buffers.
        payload = {
            "expected_cursor": _cursor_opt(expected_cursor, default_scene_id=self.scene_id),
            "transaction_id": transaction_id,
            "robot_state": readings[0].to_payload() if readings else None,
            "observation_refs": refs,
        }
        if not frames:
            action = "update_robot"
        elif mode == INGEST_MODE_TRACK:
            action = "track_step"
            payload.update(TrackConfig(retain_frames=False).to_payload())
        else:
            action = "ingest_frames"
            payload.update(IngestConfig().to_payload())
        raw = self._handle._transport.write(self.scene_id, action, payload, frames=frames)
        receipt = WriteReceipt.from_dict(raw, default_scene_id=self.scene_id)
        return ObservationReceipt(
            cursor=receipt.cursor,
            status=receipt.status,
            mode=mode,
            observation_refs=refs,
            frame_count=len(frames),
            robot_reading_count=len(readings),
            reason=getattr(receipt, "reason", "") or "",
            metrics=dict(getattr(receipt, "metrics", {}) or {}),
        )

    def configure(
        self,
        spec: RobotSpec | ReceptacleSpec | FixtureSpec,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        transaction_id: str | None = None,
    ) -> WriteReceipt | ReceptacleReceipt:
        """Declare robot, receptacle or fixture geometry."""
        writer = self._handle.writer
        if isinstance(spec, RobotSpec):
            return writer.upsert_robot(spec, expected_cursor=expected_cursor, transaction_id=transaction_id)
        if isinstance(spec, ReceptacleSpec):
            return writer.upsert_receptacle(spec, expected_cursor=expected_cursor, transaction_id=transaction_id)
        if isinstance(spec, FixtureSpec):
            return writer.upsert_fixture(spec, expected_cursor=expected_cursor, transaction_id=transaction_id)
        raise InvalidRequestError(f"unsupported configuration spec {type(spec).__name__}")

    def snapshot(self, cursor: SceneCursor | Mapping[str, Any] | None = None) -> Snapshot:
        """Read the cursor-pinned snapshot: the receipt, and the handle that answers evaluate/find."""
        return Snapshot(self._handle.queries._call, self._handle.queries.snapshot(at_cursor=cursor))

    def pin(self, cursor: SceneCursor | Mapping[str, Any], *, label: str | None = None) -> WriteReceipt:
        return self._handle.pin_cursor(cursor, label=label)

    def unpin(self, cursor: SceneCursor | Mapping[str, Any]) -> WriteReceipt:
        return self._handle.unpin_cursor(cursor)

    def pinned_cursors(self) -> PinnedCursorsReceipt:
        return self._handle.pinned_cursors()

    def reset(
        self,
        spec: SceneResetParams | None = None,
        *,
        expected_cursor: SceneCursor | Mapping[str, Any] | None = None,
        reason: str = "explicit_reset",
    ) -> WriteReceipt:
        if spec is None:
            return self._handle.reset(expected_cursor=expected_cursor, reason=reason)
        if expected_cursor is not None or reason != "explicit_reset":
            raise InvalidRequestError("supply reset options together in SceneResetParams")
        return self._handle.reset(
            expected_cursor=spec.expected_cursor, reason=spec.reason,
            epoch_transform_4x4=spec.epoch_transform_4x4, preserve_fixtures=spec.preserve_fixtures,
        )

    def destroy(self) -> WriteReceipt:
        return self._handle.close()


class SceneClient:
    """Thin client for an EvidenceScene Stateful Spatial State Service."""

    def __init__(self, transport: ServiceTransport) -> None:
        self._transport = transport

    @classmethod
    def in_process(cls, service: LocalServiceDispatch) -> SceneClient:
        """Attach directly to an in-process ``SceneService`` with zero-copy RGB-D ingestion."""
        return cls(LocalTransport(service))

    @classmethod
    def connect(
        cls,
        url: str,
        *,
        timeout_s: float = 30.0,
        use_shm: bool | None = None,
    ) -> SceneClient:
        """Connect to a running EvidenceScene daemon via ``http://host:port`` or ``unix:///path.sock``."""
        return cls(HttpTransport(url, timeout_s=timeout_s, use_shm=use_shm))

    @property
    def is_local(self) -> bool:
        return self._transport.is_local

    def health(self) -> ServiceHealth:
        """Typed service liveness probe (connection-level, so not a scene Receipt)."""
        return ServiceHealth.from_dict(self._transport.health())

    def list_scenes(self) -> list[SceneInfo]:
        return [SceneInfo.from_dict(item) for item in self._transport.list_scenes()]

    def _opened_handle(self, info: SceneInfo) -> SceneHandle:
        address = info.scene_id
        if info.stats.get("instance_routing"):
            address = _BoundSceneId(info.scene_id, info.created_at_ns)
        return SceneHandle(self._transport, address)

    def open_scene(
        self,
        scene_id: str | None = None,
        params: SceneOpenParams | None = None,
    ) -> SceneHandle:
        """Open (or attach to) a scene and return its handle.

        Construction options live in the closed :class:`SceneOpenParams` spec; this used
        to be a 10-parameter flat keyword-only signature.
        """
        q = params if params is not None else SceneOpenParams()
        payload: dict[str, Any] = {
            "scene_id": scene_id,
            "frame_id": q.frame_id,
            "robot": q.robot.to_payload() if q.robot is not None else None,
            "if_exists": q.if_exists,
            "voxel_size_m": q.voxel_size_m,
            "max_points": q.max_points,
            "planar_cell_size_m": q.planar_cell_size_m,
            "max_retained_rgbd_revisions": q.max_retained_rgbd_revisions,
            "max_retained_rgbd_bytes": q.max_retained_rgbd_bytes,
            "max_retained_rgbd_window_ns": q.max_retained_rgbd_window_ns,
            "max_pinned_cursors": q.max_pinned_cursors,
        }
        info = SceneInfo.from_dict(self._transport.open_scene(payload))
        return self._opened_handle(info)

    def get_scene(self, scene_id: str) -> SceneHandle:
        info = SceneInfo.from_dict(self._transport.get_scene_info(scene_id))
        return self._opened_handle(info)

    def scene(self, scene_id: str) -> SceneHandle:
        """Return a lazy handle bound to ``scene_id`` without a round-trip."""
        return SceneHandle(self._transport, scene_id)

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> SceneClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
