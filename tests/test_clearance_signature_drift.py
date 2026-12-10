"""Regression tests for clearance-field call-site signature drift.

`classify_probes_free_from_registered_history` gained two positional parameters and a
required keyword-only `voxel_size_m`. Five of its six call sites were updated; the one in
`VolumetricClearanceField.evaluate_tool_pose_clearance` was not, and it additionally passed
the history map into the `active_views` slot.

That path is only reached when a pinned snapshot carries registered free history, which no
earlier test exercised -- so the defect survived a green suite until an external consumer
hit it in production.

These tests exercise the free-history branch directly so signature drift fails here.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from evidencescene.volumetric.clearance_field import VolumetricClearanceField
from evidencescene.volumetric.clearance_primitives import (
    Capsule3D,
    _ClearanceFieldSnapshot,
)
from evidencescene.volumetric.free_history import (
    classify_probes_free_from_registered_history,
)
from evidencescene.volumetric.graph_types import CalibratedViewAdapter


def _view() -> CalibratedViewAdapter:
    return CalibratedViewAdapter(
        camera_id="top",
        rgb_u8=np.zeros((4, 4, 3), np.uint8),
        depth_m=np.full((4, 4), 0.8, np.float32),
        intrinsics_3x3=np.array([[50.0, 0.0, 2.0], [0.0, 50.0, 2.0], [0.0, 0.0, 1.0]]),
        world_from_camera_4x4=np.eye(4),
    )


def _field_with_free_history() -> tuple[VolumetricClearanceField, int]:
    """A field whose pinned snapshot carries registered free history."""
    v = _view()
    cf = VolumetricClearanceField(voxel_size_m=0.01)
    cf.integrate_views([v], robot_link_capsules_world=())
    snap = _ClearanceFieldSnapshot(
        version=1,
        voxel_keys=np.empty((0,), np.int64),
        voxel_xyz=np.zeros((0, 3)),
        views_by_cam={"top": v},
        owner_voxel_keys=None,
        entity_voxel_keys=None,
        entity_surface_pts=None,
        denoised_isolated_voxel_count=0,
        robot_link_capsules_world=(),
        robot_capsule_filtered_points=0,
        free_history_by_cam={"top": (v,)},
        history_invalidations={},
    )
    cf._snapshots[1] = snap
    return cf, 1


def test_tool_pose_clearance_survives_the_free_history_branch() -> None:
    """The free-history branch must not raise.

    Regression: it called `classify_probes_free_from_registered_history` with two
    positional arguments instead of four (and the history map in the `active_views` slot),
    so every call raised TypeError once a scene accumulated registered exposures. Callers
    that fail closed on TypeError returned `unknown` with zero candidates.
    """
    cf, version = _field_with_free_history()
    T = np.eye(4)
    T[:3, 3] = [0.0, 0.0, 0.2]
    caps = (Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.018),)
    result = cf.evaluate_tool_pose_clearance(T, caps, field_version=version, support_plane_z_m=0.0)
    assert isinstance(result, dict)
    assert result.get("decision") in ("clear", "blocked", "unknown", "unchecked", "self_occluded_in_fov")


def test_tool_pose_clearance_without_free_history_still_works() -> None:
    """The branch is conditional; the no-history path must be unaffected."""
    v = _view()
    cf = VolumetricClearanceField(voxel_size_m=0.01)
    cf.integrate_views([v], robot_link_capsules_world=())
    T = np.eye(4)
    T[:3, 3] = [0.0, 0.0, 0.2]
    caps = (Capsule3D((0.0, 0.0, 0.0), (0.0, 0.0, 0.03), 0.018),)
    result = cf.evaluate_tool_pose_clearance(T, caps, support_plane_z_m=0.0)
    assert isinstance(result, dict)


@pytest.mark.parametrize(
    "module_name",
    [
        "evidencescene.volumetric.clearance_field",
        "evidencescene.volumetric.whole_arm_clearance",
        "evidencescene.volumetric.probe_clearance",
        "evidencescene.volumetric.terminal_contact_clearance",
    ],
)
def test_every_call_site_matches_the_current_signature(module_name: str) -> None:
    """Guard against the drift class itself: no call site may fall behind the signature.

    A parameter added to a shared helper must be threaded through at every call site. This
    parses each module and checks arity and required keyword arguments, so a future
    signature change that misses a call site fails here rather than in a consumer.
    """
    import ast
    import importlib
    import pathlib

    mod = importlib.import_module(module_name)
    src = pathlib.Path(inspect.getfile(mod)).read_text()
    sig = inspect.signature(classify_probes_free_from_registered_history)
    req_pos = [
        p.name
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty and p.kind.name == "POSITIONAL_OR_KEYWORD"
    ]
    req_kw = [
        p.name
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty and p.kind.name == "KEYWORD_ONLY"
    ]

    calls = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", getattr(n.func, "attr", "")) == "classify_probes_free_from_registered_history"
    ]
    assert calls, f"{module_name} has no call site to check"
    for call in calls:
        assert len(call.args) >= len(req_pos), (
            f"{module_name}:{call.lineno} passes {len(call.args)} positional arguments, "
            f"needs {len(req_pos)} ({req_pos})"
        )
        passed_kw = {k.arg for k in call.keywords if k.arg}
        missing = [k for k in req_kw if k not in passed_kw]
        assert not missing, f"{module_name}:{call.lineno} omits required keyword arguments {missing}"
