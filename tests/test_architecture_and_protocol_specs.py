"""Architecture guardrails, Layer-0 protocol request specs, two-level cursors, and rejection lattice tests."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

from evidencescene.affordance import GraspRejectionTracker
from evidencescene.protocol import (
    DropSlotQueryParams,
    ReachCapabilitySpec,
    ReanchorRevoluteParams,
    ReceptacleStabilityParams,
    RegionMergeParams,
)
from evidencescene.spatial_state import SceneCursor, SceneStore


def test_protocol_request_specs_roundtrip_and_pure_stdlib():
    """Verify Layer-0 protocol request specs are pure stdlib and round-trip losslessly."""
    req_path = Path(__file__).resolve().parents[1] / "evidencescene" / "protocol" / "requests.py"
    tree = ast.parse(req_path.read_text(encoding="utf-8"))
    forbidden = {"numpy", "scipy", "cv2", "torch", "PIL", "evidencescene"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] not in forbidden, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] not in forbidden, node.module

    reach = ReachCapabilitySpec(
        base_xy_m=(0.0, -0.35),
        r_vertical_max_m=0.52,
        max_approach_tilt_rad=0.42,
        open_jaw_span_m=0.078,
        finger_pad_length_m=0.045,
        wrist_to_tcp_m=0.130,
    )
    assert ReachCapabilitySpec.from_payload(reach.to_payload()) == reach

    drop = DropSlotQueryParams(
        region_id="bin_a",
        item_footprint_xy_m=(0.06, 0.08),
        item_entity_id="mug_1",
        max_slots=6,
        min_wall_margin_m=0.02,
        min_clearance_m=0.025,
        allow_stable_stacking=True,
        max_stack_height_m=0.18,
        packing_mode="tight",
        use_merged_region_memory=False,
        reachable_xy_bounds_m=(-0.4, 0.4, -0.4, 0.4),
        reachable_circles_xy_m=({"center_xy_m": [0.0, -0.3], "max_radius_m": 0.65, "min_radius_m": 0.15},),
    )
    assert DropSlotQueryParams.from_payload(drop.to_payload()) == drop

    stab = ReceptacleStabilityParams(
        region_id="tray_1",
        entity_id="tray_ent",
        camera_id="cam_top",
        displacement_threshold_m=0.015,
        min_visible_envelope_fraction=0.7,
        min_extent_consistency_ratio=0.75,
    )
    assert ReceptacleStabilityParams.from_payload(stab.to_payload()) == stab

    merge = RegionMergeParams(
        region_id="drawer_1",
        replace=True,
        max_age_revisions=12,
        update_entity_graph=True,
        update_clearance_field=False,
        unmerge_crowded_clusters=True,
        plane_z_m=0.72,
        dedup_radius_m=0.035,
        clock_id="sim",
        observation_ns=123456,
    )
    assert RegionMergeParams.from_payload(merge.to_payload()) == merge

    reanchor = ReanchorRevoluteParams(
        fixture_id="door_left",
        hinge_xyz_m=(0.2, 0.4, 0.8),
        camera_id="cam_front",
        panel_pixel_uv=(320, 240),
        panel_xyz_m=(0.45, 0.4, 0.8),
        closed_panel_normal_xyz=(0.0, -1.0, 0.0),
        hinge_axis="z",
        baseline_state="closed",
        preserve_baseline_state=False,
    )
    assert ReanchorRevoluteParams.from_payload(reanchor.to_payload()) == reanchor


def test_two_level_snapshot_cursor_pointers():
    """Verify SpatialSnapshot tracks cursor_kind and O(1) last_full_observation_cursor."""
    store = SceneStore("two-level-cursor-scene")
    snap0 = store.snapshot()
    assert snap0.cursor_kind == "full_observation"
    assert snap0.last_full_observation_cursor is None

    snap_full = store.commit_bundle(
        snap0.cursor,
        entity_states_3d={"mug_1": {"entity_id": "mug_1"}},
        cause="observation",
        cursor_kind="full_observation",
        last_full_observation_cursor=SceneCursor(snap0.cursor.scene_id, snap0.cursor.epoch, snap0.cursor.revision + 1),
    )
    assert snap_full.cursor_kind == "full_observation"
    assert snap_full.last_full_observation_cursor == snap_full.cursor

    snap_eph = store.commit_bundle(
        snap_full.cursor,
        entity_states_3d={"mug_1": {"entity_id": "mug_1", "step": 1}},
        cause="physical_motion",
        cursor_kind="ephemeral_substep",
    )
    assert snap_eph.cursor_kind == "ephemeral_substep"
    assert snap_eph.last_full_observation_cursor == snap_full.cursor
    assert store.snapshot_at(snap_eph.cursor) == snap_eph


def test_grasp_rejection_tracker_metrics():
    """Verify GraspRejectionTracker records structured counts per physical rejection category."""
    rej = GraspRejectionTracker()
    rej.record("jaw_width")
    rej.record("reach_envelope", 3)
    rej.record("neighbor_collision", 2)
    rej.record("support_collision", 0)
    assert rej.to_metrics() == {
        "rejected_jaw_width": 1,
        "rejected_reach_envelope": 3,
        "rejected_support_collision": 0,
        "rejected_neighbor_collision": 2,
        "rejected_approach_blocked": 0,
        "rejected_forbidden_part": 0,
    }


def test_check_arch_script_enforces_inter_intra_dag_and_sizes():
    """Verify tools/check_arch.py exits 0 with inter-package DAG, intra-package DAG, and size ceilings."""
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "tools" / "check_arch.py"), "--report-sizes"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"check_arch failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "strict inter+intra DAG, zero cycles" in proc.stdout


def test_spatial_runtime_facade_backwards_compat_reexports():
    """Verify evidencescene.spatial_runtime retains backwards-compatible façade re-exports (e.g. EntityMaskHint2D, Capsule3D)."""
    from evidencescene.spatial_runtime import (
        CalibratedRGBDFrame,
        CalibratedViewAdapter,
        Capsule3D,
        EntityMaskHint2D,
        EntityObservationHint,
        EvidenceSceneRuntime,
        OrientedBox3D,
        PlaneHint,
        RGBDFrameInput,
        SceneCursor,
        SceneStore,
        SweptCollisionVerdict,
        VolumetricClearanceField,
    )
    from evidencescene.volumetric import Capsule3D as VolCapsule3D
    from evidencescene.volumetric import EntityMaskHint2D as VolEntityMaskHint2D

    assert EntityMaskHint2D is VolEntityMaskHint2D
    assert Capsule3D is VolCapsule3D
    assert all(
        sym is not None
        for sym in (
            CalibratedRGBDFrame,
            CalibratedViewAdapter,
            EntityObservationHint,
            EvidenceSceneRuntime,
            OrientedBox3D,
            PlaneHint,
            RGBDFrameInput,
            SceneCursor,
            SceneStore,
            SweptCollisionVerdict,
            VolumetricClearanceField,
        )
    )
