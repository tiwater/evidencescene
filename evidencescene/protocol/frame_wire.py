"""High-bandwidth binary & POSIX shared-memory wire encoding for RGB-D frame bundles.

Supports two zero-base64 transports for calibrated RGB-D frames and optional 2D mask hints:
  1. ``application/vnd.evidencescene.frames+bin``:
       ``[4-byte magic b"ESF1"][4-byte big-endian header_len][UTF-8 JSON header][raw contiguous array bytes]``
     Works over any TCP/HTTP or Unix socket across hosts.
  2. ``application/vnd.evidencescene.frames+shm+json``:
       Packs all arrays into a single POSIX ``multiprocessing.shared_memory.SharedMemory``
       segment and transmits only a tiny JSON manifest over IPC/loopback HTTP.
     Eliminates redundant socket copies for high-rate same-host RGB-D sensors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from multiprocessing import shared_memory
import re
import secrets
import struct
import sys
import threading
from typing import Any, Iterator

from evidencescene.protocol.types import json_sanitize

BINARY_FRAMES_MIME = "application/vnd.evidencescene.frames+bin"
SHM_FRAMES_MIME = "application/vnd.evidencescene.frames+shm+json"
_MAGIC = b"ESF1"
_HEADER_STRUCT = struct.Struct(">4sI")
_OWNED_SHM_LOCK = threading.Lock()
_OWNED_SHM_NAMES: set[str] = set()
_ALLOWED_WIRE_DTYPES = frozenset({
    "bool",
    "uint8",
    "int8",
    "uint16",
    "int16",
    "uint32",
    "int32",
    "int64",
    "float16",
    "float32",
    "float64",
})
_SHM_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _import_numpy() -> Any:
    import numpy as np

    return np


@dataclass(frozen=True)
class WireFrame:
    """Decoded calibrated RGB-D frame independent of server perception internals."""

    camera_id: str
    rgb_u8: Any  # np.ndarray HxWx3 uint8
    depth_m: Any  # np.ndarray HxW float32/float64
    intrinsics_3x3: Any  # np.ndarray 3x3 float64
    world_from_camera_4x4: Any | None = None
    camera_position_m: tuple[float, float, float] | None = None
    camera_quaternion_wxyz: tuple[float, float, float, float] | None = None
    distortion_coeffs: tuple[float, ...] = ()
    already_rectified: bool = False
    camera_convention: str = "opencv"
    mount: str = "fixed_world"
    valid_mask: Any | None = None
    exclude_mask: Any | None = None
    fovy_deg: float = 60.0
    aspect: float = 1.7778
    pose_source: str = "calibrated_known"
    observation_id: str | None = None
    sensor_clock_id: str | None = None
    observation_ns: int | None = None
    min_depth_m: float = 0.05
    max_depth_m: float = 5.0
    far_plane_is_free_space: bool = False
    robot_surface_masks: Mapping[tuple[str, str], Any] | None = None

    @classmethod
    def from_frame(cls, frame: object) -> WireFrame:
        """Adapt a calibrated camera exposure with the same normalization as the binary transport."""
        if (frame.get("depth_m") if isinstance(frame, Mapping) else getattr(frame, "depth_m", None)) is None:
            raise ValueError("a calibrated RGB-D observation requires measured depth_m")
        meta, arrays = _extract_frame_fields(frame)
        owners = meta.pop("robot_surface_owners")
        masks = {tuple(owner): arrays.pop(f"robot_surface_{i}") for i, owner in enumerate(owners)}
        np = _import_numpy()
        meta["intrinsics_3x3"] = np.asarray(meta["intrinsics_3x3"], dtype=np.float64)
        if meta["world_from_camera_4x4"] is not None:
            meta["world_from_camera_4x4"] = np.asarray(meta["world_from_camera_4x4"], dtype=np.float64)
        return cls(**meta, **arrays, robot_surface_masks=masks)

    def to_dict(self) -> dict[str, Any]:
        """Export one exposure as JSON. Live transport sends these arrays in binary."""
        np = _import_numpy()
        meta, arrays = _extract_frame_fields(self)
        for name, array in arrays.items():
            if name == "depth_m" and not np.isfinite(array).all():
                values = array.astype(object)
                # JSON numbers cannot express the sensor's nonfinite depth sentinels.
                for sentinel, mask in (("NaN", np.isnan(array)), ("Infinity", np.isposinf(array)),
                                       ("-Infinity", np.isneginf(array))):
                    values[mask] = sentinel
                array = values
            meta[name] = array.tolist()
        return meta

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WireFrame:
        """Restore a JSON exposure exported by to_dict."""
        data = dict(payload)
        owners = data.pop("robot_surface_owners", ())
        data["robot_surface_masks"] = {
            tuple(owner): data.pop(f"robot_surface_{i}") for i, owner in enumerate(owners)
        }
        return cls.from_frame(data)


@dataclass(frozen=True)
class WireMaskHint:
    """Decoded 2D mask/bbox hint attached to an ingest_frames request."""

    camera_id: str
    mask_bool_hw: Any | None = None
    bbox_xyxy: tuple[float, float, float, float] | None = None
    hint_id: str = ""
    source_id: str = "external_2d_detector"
    entity_id_hint: str | None = None
    confidence: float = 1.0
    concept_label: str | None = None
    observed_instance_mask: bool = False
    mask_derivation: str | None = None


def _extract_frame_fields(frame: Any, *, rgb_only: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract JSON metadata and NumPy array payloads from any frame object or mapping."""
    np = _import_numpy()

    def _get(obj: Any, *names: str, default: Any = None) -> Any:
        for name in names:
            if isinstance(obj, Mapping):
                if name in obj and obj[name] is not None:
                    return obj[name]
            else:
                val = getattr(obj, name, None)
                if val is not None:
                    return val
        return default

    camera_id = str(_get(frame, "camera_id", default=""))
    if not camera_id:
        raise ValueError("Frame is missing camera_id")

    rgb_raw = _get(frame, "rgb_u8", "rgb")
    depth_raw = None if rgb_only else _get(frame, "depth_m")
    if depth_raw is None:
        if rgb_raw is None:
            raise ValueError(f"Frame {camera_id!r} is missing depth_m")
        rgb_arr = np.ascontiguousarray(np.asarray(rgb_raw, dtype=np.uint8))
        if rgb_arr.ndim < 2:
            raise ValueError(f"Frame {camera_id!r} rgb_u8 must have shape (H, W, 3)")
        depth_arr = None if rgb_only else np.zeros(rgb_arr.shape[:2], dtype=np.float32)
    else:
        depth_arr = np.ascontiguousarray(np.asarray(depth_raw, dtype=np.float32))
        if rgb_raw is None:
            rgb_arr = np.zeros((*depth_arr.shape[:2], 3), dtype=np.uint8)
        else:
            rgb_arr = np.ascontiguousarray(np.asarray(rgb_raw, dtype=np.uint8))

    intr_raw = _get(frame, "intrinsics_3x3", "intrinsics_matrix")
    if intr_raw is None:
        raise ValueError(f"Frame {camera_id!r} is missing intrinsics_3x3")
    intr_arr = np.ascontiguousarray(np.asarray(intr_raw, dtype=np.float64).reshape(3, 3))

    T_raw = _get(frame, "world_from_camera_4x4", "world_from_optical_4x4")
    pos_raw = _get(frame, "camera_position_m")
    quat_raw = _get(frame, "camera_quaternion_wxyz")
    if T_raw is None and (pos_raw is None or quat_raw is None):
        raise ValueError(f"Frame {camera_id!r} requires world_from_camera_4x4 or (camera_position_m, camera_quaternion_wxyz)")

    arrays: dict[str, Any] = {
        "rgb_u8": rgb_arr,
        **({"depth_m": depth_arr} if depth_arr is not None else {}),
    }
    valid_mask = _get(frame, "valid_mask")
    if valid_mask is not None:
        arrays["valid_mask"] = np.ascontiguousarray(np.asarray(valid_mask, dtype=np.bool_))
    exclude_mask = _get(frame, "exclude_mask")
    if exclude_mask is not None:
        arrays["exclude_mask"] = np.ascontiguousarray(np.asarray(exclude_mask, dtype=np.bool_))

    owners = []
    for index, (owner, mask) in enumerate((_get(frame, "robot_surface_masks") or {}).items()):
        owners.append(list(owner))
        arrays[f"robot_surface_{index}"] = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_))
    dist_raw = _get(frame, "distortion_coeffs", default=())
    meta: dict[str, Any] = {
        "camera_id": camera_id,
        "robot_surface_owners": owners,
        "intrinsics_3x3": intr_arr.tolist(),
        "world_from_camera_4x4": (
            np.asarray(T_raw, dtype=np.float64).reshape(4, 4).tolist() if T_raw is not None else None
        ),
        "camera_position_m": [float(v) for v in pos_raw] if pos_raw is not None else None,
        "camera_quaternion_wxyz": [float(v) for v in quat_raw] if quat_raw is not None else None,
        "distortion_coeffs": [float(v) for v in dist_raw] if dist_raw else [],
        "already_rectified": bool(_get(frame, "already_rectified", default=False)),
        "camera_convention": str(_get(frame, "camera_convention", default="opencv")),
        "mount": str(_get(frame, "mount", default="fixed_world")),
        "fovy_deg": float(_get(frame, "fovy_deg", default=60.0)),
        "aspect": float(_get(frame, "aspect", default=1.7778)),
        "pose_source": str(_get(frame, "pose_source", default="calibrated_known")),
        "observation_id": _get(frame, "observation_id"),
        "sensor_clock_id": _get(frame, "sensor_clock_id"),
        "observation_ns": (
            int(_get(frame, "observation_ns")) if _get(frame, "observation_ns") is not None else None
        ),
        "min_depth_m": float(_get(frame, "min_depth_m", default=0.05)),
        "max_depth_m": float(_get(frame, "max_depth_m", default=5.0)),
        "far_plane_is_free_space": bool(_get(frame, "far_plane_is_free_space", default=False)),
    }
    return meta, arrays


def _extract_mask_hint_fields(hint: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    np = _import_numpy()

    def _get(obj: Any, name: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(name, default)
        return getattr(obj, name, default)

    bbox = _get(hint, "bbox_xyxy")
    meta = {
        "camera_id": str(_get(hint, "camera_id", "")),
        "bbox_xyxy": [float(v) for v in bbox] if bbox is not None else None,
        "hint_id": str(_get(hint, "hint_id", "")),
        "source_id": str(_get(hint, "source_id", "external_2d_detector")),
        "entity_id_hint": _get(hint, "entity_id_hint"),
        "concept_label": _get(hint, "concept_label"),
        "mask_derivation": _get(hint, "mask_derivation"),
        "observed_instance_mask": _get(hint, "observed_instance_mask", False),
        "confidence": float(_get(hint, "confidence", 1.0)),
    }
    arrays: dict[str, Any] = {}
    mask = _get(hint, "mask_bool_hw")
    if mask is not None:
        arrays["mask_bool_hw"] = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_))
    return meta, arrays


def _prepare_bundle_layout(
    frames: Sequence[Any],
    meta: Mapping[str, Any],
    *,
    mask_hints: Sequence[Any] = (),
) -> tuple[dict[str, Any], list[Any], int]:
    """Compute aligned contiguous byte layout for all arrays in a frame bundle."""
    frame_specs: list[dict[str, Any]] = []
    mask_specs: list[dict[str, Any]] = []
    buffers: list[Any] = []
    offset = 0

    def _register_array(arr: Any) -> dict[str, Any]:
        nonlocal offset
        # Align each buffer to an 8-byte boundary for zero-copy float64/float32 views.
        pad = (-offset) & 7
        if pad:
            offset += pad
        nbytes = int(arr.nbytes)
        spec = {
            "offset": offset,
            "nbytes": nbytes,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }
        buffers.append((offset, arr))
        offset += nbytes
        return spec

    for fr in frames:
        f_meta, f_arrays = _extract_frame_fields(fr, rgb_only=meta.get("mode") == "rgb_ray_plane")
        f_meta["arrays"] = {name: _register_array(arr) for name, arr in f_arrays.items()}
        frame_specs.append(f_meta)

    for mh in mask_hints:
        m_meta, m_arrays = _extract_mask_hint_fields(mh)
        m_meta["arrays"] = {name: _register_array(arr) for name, arr in m_arrays.items()}
        mask_specs.append(m_meta)

    header = {
        "meta": json_sanitize(dict(meta)),
        "frames": frame_specs,
        "mask_hints": mask_specs,
        "total_bytes": offset,
    }
    return header, buffers, offset


def encode_binary_envelope(
    frames: Sequence[Any],
    meta: Mapping[str, Any],
    *,
    mask_hints: Sequence[Any] = (),
) -> bytes:
    """Encode a frame bundle into the length-prefixed binary wire envelope."""
    header, buffers, total_bytes = _prepare_bundle_layout(frames, meta, mask_hints=mask_hints)
    header_bytes = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    out = bytearray(_HEADER_STRUCT.size + len(header_bytes) + total_bytes)
    _HEADER_STRUCT.pack_into(out, 0, _MAGIC, len(header_bytes))
    data_start = _HEADER_STRUCT.size + len(header_bytes)
    out[_HEADER_STRUCT.size : data_start] = header_bytes
    for offset, arr in buffers:
        mv = memoryview(arr)
        raw = mv.cast("B")
        try:
            out[data_start + offset : data_start + offset + len(raw)] = raw
        finally:
            raw.release()
            mv.release()
    return bytes(out)


def _decode_from_buffer(header: Mapping[str, Any], buf: memoryview, *, copy_arrays: bool) -> tuple[list[WireFrame], list[WireMaskHint], dict[str, Any]]:
    if not isinstance(header, Mapping):
        raise ValueError("Wire frame header must be a JSON object")
    np = _import_numpy()
    buf_len = len(buf)

    def _read_arr(spec: Mapping[str, Any]) -> Any:
        if not isinstance(spec, Mapping):
            raise ValueError("Wire array spec must be an object")
        off = int(spec["offset"])
        nbytes = int(spec["nbytes"])
        if off < 0 or nbytes < 0 or off + nbytes > buf_len:
            raise ValueError(
                f"Wire array bounds out of range: offset={off}, nbytes={nbytes}, buffer_len={buf_len}"
            )
        raw_shape = spec["shape"]
        if not isinstance(raw_shape, Sequence) or isinstance(raw_shape, (str, bytes)):
            raise ValueError("Wire array shape must be a sequence of non-negative integers")
        shape = tuple(int(d) for d in raw_shape)
        if any(d < 0 for d in shape):
            raise ValueError(f"Wire array shape must be non-negative: {shape}")
        dtype_name = str(spec["dtype"])
        if dtype_name not in _ALLOWED_WIRE_DTYPES:
            raise ValueError(f"Unsupported wire array dtype: {dtype_name!r}")
        dtype = np.dtype(dtype_name)
        expected_nbytes = math.prod(shape) * int(dtype.itemsize)
        if expected_nbytes != nbytes:
            raise ValueError(
                f"Wire array byte size mismatch: shape={shape} dtype={dtype_name} expects {expected_nbytes} bytes, got {nbytes}"
            )
        arr_slice = buf[off : off + nbytes]
        raw_arr: Any = None
        arr: Any = None
        try:
            raw_arr = np.frombuffer(arr_slice, dtype=dtype)
            arr = raw_arr.reshape(shape)
            if copy_arrays:
                out = np.array(arr, copy=True)
                arr = None
                raw_arr = None
                arr_slice.release()
                return out
            return arr
        except BaseException:
            arr = None
            raw_arr = None
            arr_slice.release()
            raise

    raw_frames = header.get("frames", ())
    if not isinstance(raw_frames, Sequence) or isinstance(raw_frames, (str, bytes)):
        raise ValueError("Wire frame header 'frames' must be a list")

    frames_out: list[WireFrame] = []
    for f in raw_frames:
        if not isinstance(f, Mapping):
            raise ValueError("Each wire frame entry must be an object")
        arr_specs = f.get("arrays", {})
        if not isinstance(arr_specs, Mapping):
            raise ValueError("Wire frame 'arrays' must be an object")
        T_raw = f.get("world_from_camera_4x4")
        pos_raw = f.get("camera_position_m")
        quat_raw = f.get("camera_quaternion_wxyz")
        if pos_raw is not None and len(pos_raw) != 3:
            raise ValueError("Wire frame camera_position_m must have length 3")
        if quat_raw is not None and len(quat_raw) != 4:
            raise ValueError("Wire frame camera_quaternion_wxyz must have length 4")
        cam_id = str(f["camera_id"])
        if not cam_id:
            raise ValueError("Wire frame camera_id must be non-empty")
        frames_out.append(
            WireFrame(
                camera_id=cam_id,
                rgb_u8=_read_arr(arr_specs["rgb_u8"]),
                depth_m=_read_arr(arr_specs["depth_m"]) if "depth_m" in arr_specs else None,
                intrinsics_3x3=np.asarray(f["intrinsics_3x3"], dtype=np.float64).reshape(3, 3),
                world_from_camera_4x4=(
                    np.asarray(T_raw, dtype=np.float64).reshape(4, 4) if T_raw is not None else None
                ),
                camera_position_m=(
                    (float(pos_raw[0]), float(pos_raw[1]), float(pos_raw[2])) if pos_raw is not None else None
                ),
                camera_quaternion_wxyz=(
                    (float(quat_raw[0]), float(quat_raw[1]), float(quat_raw[2]), float(quat_raw[3]))
                    if quat_raw is not None
                    else None
                ),
                distortion_coeffs=tuple(float(v) for v in f.get("distortion_coeffs", ())),
                already_rectified=bool(f.get("already_rectified", False)),
                camera_convention=str(f.get("camera_convention", "opencv")),
                mount=str(f.get("mount", "fixed_world")),
                valid_mask=_read_arr(arr_specs["valid_mask"]) if "valid_mask" in arr_specs else None,
                exclude_mask=_read_arr(arr_specs["exclude_mask"]) if "exclude_mask" in arr_specs else None,
                fovy_deg=float(f.get("fovy_deg", 60.0)),
                aspect=float(f.get("aspect", 1.7778)),
                pose_source=str(f.get("pose_source", "calibrated_known")),
                observation_id=f.get("observation_id"),
                sensor_clock_id=f.get("sensor_clock_id"),
                observation_ns=int(f["observation_ns"]) if f.get("observation_ns") is not None else None,
                min_depth_m=float(f.get("min_depth_m", 0.05)),
                max_depth_m=float(f.get("max_depth_m", 5.0)),
                robot_surface_masks={
                    tuple(owner): _read_arr(arr_specs[f"robot_surface_{index}"])
                    for index, owner in enumerate(f.get("robot_surface_owners", ()))
                },
                far_plane_is_free_space=bool(f.get("far_plane_is_free_space", False)),
            )
        )

    raw_masks = header.get("mask_hints", ())
    if not isinstance(raw_masks, Sequence) or isinstance(raw_masks, (str, bytes)):
        raise ValueError("Wire frame header 'mask_hints' must be a list")

    masks_out: list[WireMaskHint] = []
    for m in raw_masks:
        if not isinstance(m, Mapping):
            raise ValueError("Each wire mask_hint entry must be an object")
        arr_specs = m.get("arrays", {})
        if not isinstance(arr_specs, Mapping):
            raise ValueError("Wire mask_hint 'arrays' must be an object")
        bbox = m.get("bbox_xyxy")
        if bbox is not None and len(bbox) != 4:
            raise ValueError("Wire mask_hint bbox_xyxy must have length 4")
        masks_out.append(
            WireMaskHint(
                camera_id=str(m["camera_id"]),
                mask_bool_hw=_read_arr(arr_specs["mask_bool_hw"]) if "mask_bool_hw" in arr_specs else None,
                bbox_xyxy=(
                    (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])) if bbox is not None else None
                ),
                hint_id=str(m.get("hint_id", "")),
                source_id=str(m.get("source_id", "external_2d_detector")),
                entity_id_hint=m.get("entity_id_hint"),
                concept_label=m.get("concept_label"),
                mask_derivation=m.get("mask_derivation"),
                observed_instance_mask=m.get("observed_instance_mask", False),
                confidence=float(m.get("confidence", 1.0)),
            )
        )

    meta_raw = header.get("meta", {})
    if not isinstance(meta_raw, Mapping):
        raise ValueError("Wire frame header 'meta' must be an object")
    return frames_out, masks_out, dict(meta_raw)


def decode_binary_envelope(payload: bytes | bytearray | memoryview) -> tuple[list[WireFrame], list[WireMaskHint], dict[str, Any]]:
    """Decode a binary RGB-D wire envelope."""
    view = memoryview(payload)
    try:
        if len(view) < _HEADER_STRUCT.size:
            raise ValueError("Truncated EvidenceScene binary frame envelope")
        magic, header_len = _HEADER_STRUCT.unpack_from(view, 0)
        if magic != _MAGIC:
            raise ValueError(f"Invalid binary frame envelope magic: {magic!r}")
        data_start = _HEADER_STRUCT.size + header_len
        if len(view) < data_start:
            raise ValueError("Truncated EvidenceScene binary frame header")
        header = json.loads(bytes(view[_HEADER_STRUCT.size : data_start]).decode("utf-8"))
        if not isinstance(header, Mapping):
            raise ValueError("Binary frame envelope header must be a JSON object")
        total_bytes = int(header.get("total_bytes", 0))
        if total_bytes < 0:
            raise ValueError(f"Invalid negative total_bytes in binary frame envelope: {total_bytes}")
        if len(view) - data_start < total_bytes:
            raise ValueError("Truncated EvidenceScene binary frame data payload")
        data_view = view[data_start : data_start + total_bytes]
        try:
            return _decode_from_buffer(header, data_view, copy_arrays=True)
        finally:
            data_view.release()
    finally:
        view.release()


@contextmanager
def open_shm_envelope(
    frames: Sequence[Any],
    meta: Mapping[str, Any],
    *,
    mask_hints: Sequence[Any] = (),
) -> Iterator[bytes]:
    """Allocate a transient POSIX SharedMemory block holding the frame arrays and yield the JSON manifest."""
    header, buffers, total_bytes = _prepare_bundle_layout(frames, meta, mask_hints=mask_hints)
    shm_name = f"es_shm_{secrets.token_hex(8)}"
    shm = shared_memory.SharedMemory(name=shm_name, create=True, size=max(1, total_bytes))
    with _OWNED_SHM_LOCK:
        _OWNED_SHM_NAMES.add(shm.name)
    try:
        shm_buf = shm.buf
        for offset, arr in buffers:
            mv = memoryview(arr)
            raw = mv.cast("B")
            try:
                shm_buf[offset : offset + len(raw)] = raw
            finally:
                raw.release()
                mv.release()
        header["shm_name"] = shm.name
        yield json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    finally:
        with _OWNED_SHM_LOCK:
            _OWNED_SHM_NAMES.discard(shm.name)
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


def _validate_shm_name(shm_name: str) -> str:
    if not shm_name or ".." in shm_name or not _SHM_NAME_RE.match(shm_name):
        raise ValueError(f"Invalid SHM segment name: {shm_name!r}")
    return shm_name


def decode_shm_envelope(manifest_bytes: bytes | str | Mapping[str, Any]) -> tuple[list[WireFrame], list[WireMaskHint], dict[str, Any]]:
    """Attach to a client-supplied POSIX SharedMemory manifest, copy out pinned arrays, and detach cleanly."""
    if isinstance(manifest_bytes, (bytes, bytearray)):
        header = json.loads(bytes(manifest_bytes).decode("utf-8"))
    elif isinstance(manifest_bytes, str):
        header = json.loads(manifest_bytes)
    else:
        header = dict(manifest_bytes)
    if not isinstance(header, Mapping):
        raise ValueError("SHM frame manifest must be a JSON object")
    shm_name = _validate_shm_name(str(header.get("shm_name") or ""))
    total_bytes = int(header.get("total_bytes", 0))
    if total_bytes < 0:
        raise ValueError(f"Invalid negative total_bytes in SHM manifest: {total_bytes}")
    try:
        if sys.version_info >= (3, 13):
            shm = shared_memory.SharedMemory(name=shm_name, create=False, track=False)
        else:
            shm = shared_memory.SharedMemory(name=shm_name, create=False)
            with _OWNED_SHM_LOCK:
                is_locally_owned = shm.name in _OWNED_SHM_NAMES
            if not is_locally_owned:
                try:
                    from multiprocessing import resource_tracker

                    resource_tracker.unregister(getattr(shm, "_name", f"/{shm_name}"), "shared_memory")
                except Exception:
                    pass
    except FileNotFoundError as exc:
        raise ValueError(f"SHM segment not found: {shm_name!r}") from exc
    try:
        if shm.size < total_bytes:
            raise ValueError("SHM segment smaller than declared total_bytes")
        shm_slice = shm.buf[:total_bytes]
        try:
            return _decode_from_buffer(header, shm_slice, copy_arrays=True)
        finally:
            shm_slice.release()
    finally:
        shm.close()
