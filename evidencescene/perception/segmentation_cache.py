"""Bounded content-addressed result cache for single-frame concept segmentation.

Concept segmentation is a pure function of the image bytes, the prompts, every threshold and the
model, so repeating the same request on the same retained observation must not pay the inference
cost twice. Any difference in any input misses, so the cache can never change a result; it only
removes repeated work for a reader that re-summarizes an unchanged scene revision.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
import os
from typing import Any

import numpy as np

DEFAULT_SEGMENTATION_CACHE_ENTRIES = 8

_CACHE: "OrderedDict[str, Any]" = OrderedDict()
_STATS = {"hits": 0, "misses": 0}


def _capacity() -> int:
    raw = os.environ.get("EVIDENCESCENE_SEGMENTATION_CACHE_ENTRIES")
    if raw is None or not str(raw).strip():
        return DEFAULT_SEGMENTATION_CACHE_ENTRIES
    try:
        return max(0, int(str(raw).strip()))
    except ValueError:
        return DEFAULT_SEGMENTATION_CACHE_ENTRIES


def concept_segmentation_cache_stats() -> dict[str, int]:
    """Return ``{"hits", "misses", "entries"}`` for the content-addressed segmentation cache."""
    return {"hits": int(_STATS["hits"]), "misses": int(_STATS["misses"]), "entries": len(_CACHE)}


def clear_concept_segmentation_cache() -> None:
    """Drop every memoized segmentation result."""
    _CACHE.clear()


def _image_content_digest(image_rgb: np.ndarray | Any) -> str:
    digest = hashlib.sha256()
    if isinstance(image_rgb, np.ndarray):
        arr = np.ascontiguousarray(image_rgb)
        digest.update(repr((arr.shape, str(arr.dtype))).encode())
        digest.update(arr.tobytes())
        return digest.hexdigest()
    pil_img = image_rgb.convert("RGB")
    digest.update(repr((pil_img.size, pil_img.mode)).encode())
    digest.update(pil_img.tobytes())
    return digest.hexdigest()


def segmentation_cache_key(kind: str, segmenter: Any, image_rgb: np.ndarray | Any, params: Mapping[str, Any]) -> str:
    """Key one request by model, image content and every parameter that affects the result."""
    payload = {
        "kind": kind,
        "model_id": str(getattr(segmenter, "model_id", "")),
        "device_pref": str(getattr(segmenter, "device_pref", "")),
        "dtype_pref": str(getattr(segmenter, "dtype_pref", "")),
        "image": _image_content_digest(image_rgb),
        "params": dict(params),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=repr).encode()).hexdigest()


def _copy_detection(det: Any) -> Any:
    return replace(det, mask_bool_hw=np.array(det.mask_bool_hw, copy=True))


def copy_segmentation_result(result: Any) -> Any:
    """Return a caller-owned copy so an in-place edit can never corrupt the cache."""
    fields = {
        name: tuple(_copy_detection(d) for d in values)
        for name in ("detections", "suppressed_detections", "subthreshold_detections")
        if (values := getattr(result, name, None)) is not None
    }
    return replace(result, **fields) if fields else result


def segmentation_cache_lookup(key: str) -> Any | None:
    """Return a caller-owned copy of a memoized result, or ``None`` on a miss."""
    if key not in _CACHE:
        _STATS["misses"] += 1
        return None
    _CACHE.move_to_end(key)
    _STATS["hits"] += 1
    return copy_segmentation_result(_CACHE[key])


def segmentation_cache_store(key: str, result: Any) -> None:
    """Memoize ``result`` under ``key`` within the configured capacity (0 disables the cache)."""
    capacity = _capacity()
    if capacity <= 0:
        return
    _CACHE[key] = copy_segmentation_result(result)
    _CACHE.move_to_end(key)
    while len(_CACHE) > capacity:
        _CACHE.popitem(last=False)
