"""ES v4.11.1 regression tests (physics-honest Option A):
- es-b6w: SAM3ConceptSegmenter shared-vision segment_concepts (default honest masks + geometric
  overlap/containment metadata; opt-in suppress_splits; ExternalBoxProposal box-prompt refinement)
- es-86v: Pure-3D physical-continuity guard during mask_assisted / hybrid ingestion
  (default anti_split_3d="annotate" surfacing seam_gap_m/seam_dz_m/overlap_iomin without silent
  size-class auto-merge; explicit opt-in "merge" pure-3D continuity; "off")
- es-isv: Robot-declared preferred_reach_range_m on ReachCapabilitySpec for 16-sector rim_pinch
  with zero hardcoded arm singularity cutoff when preferred_reach_range_m is None
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evidencescene import (
    CalibratedRGBDFrame,
    EvidenceSceneRuntime,
    PlaneHint,
    SceneClient,
    SceneService,
)
from evidencescene.volumetric import EntityMaskHint2D
from evidencescene.perception.sam3_segmenter import (
    ConceptDetection,
    ExternalBoxProposal,
    SAM3ConceptSegmenter,
    suppress_cross_concept_splits,
)
from evidencescene.protocol.requests import ReachCapabilitySpec


# ---------------------------------------------------------------------------
# Synthetic OpenCV RGB-D render helpers (zero-ML, deterministic)
# ---------------------------------------------------------------------------


def _look_at_opencv(cam_pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - c
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_w))) > 0.99:
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_w)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-9)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = c
    return T


def _render_boxes_and_bowls(
    camera_id: str,
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    boxes: list[dict[str, Any]] = (),
    elliptical_bowls: list[dict[str, Any]] = (),
    width: int = 160,
    height: int = 120,
    fov_deg: float = 55.0,
    table_z: float = 0.0,
    observation_ns: int = 1_000_000,
) -> tuple[CalibratedRGBDFrame, dict[str, np.ndarray]]:
    """Ray-cast tabletop, axis-aligned/yawed boxes, and hollow elliptical bowls with per-object 2D masks."""
    f = 0.5 * width / math.tan(math.radians(fov_deg) * 0.5)
    K = np.array([[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_wc = _look_at_opencv(cam_pos, target)
    R_wc = T_wc[:3, :3]
    o = T_wc[:3, 3]

    us, vs = np.meshgrid(np.arange(width, dtype=np.float64) + 0.5, np.arange(height, dtype=np.float64) + 0.5)
    d_cam = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)
    d_w = d_cam @ R_wc.T  # ray parameterization: p(t) = o + t * d_w, where t == optical z_cam!

    depth = np.full((height, width), np.inf, dtype=np.float64)
    rgb = np.full((height, width, 3), 210, dtype=np.uint8)
    label_id = np.full((height, width), -1, dtype=np.int32)

    # Intersect tabletop plane z = table_z
    dz = d_w[..., 2]
    hit_tbl = dz < -1e-6
    t_tbl = np.where(hit_tbl, (table_z - o[2]) / np.where(hit_tbl, dz, -1.0), np.inf)
    valid_tbl = hit_tbl & (t_tbl > 0.05) & (t_tbl < depth)
    depth[valid_tbl] = t_tbl[valid_tbl]
    rgb[valid_tbl] = (205, 200, 192)

    names: list[str] = []

    # Solid axis-aligned / yawed boxes
    for box in boxes:
        oid = len(names)
        names.append(str(box["name"]))
        cx, cy, cz = box["center"]
        sx, sy, sz = box["extents"]
        yaw = math.radians(float(box.get("yaw_deg", 0.0)))
        c_y, s_y = math.cos(-yaw), math.sin(-yaw)
        R_inv = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        o_loc = R_inv @ (o - np.array([cx, cy, cz], dtype=np.float64))
        d_loc = d_w @ R_inv.T
        half = np.array([0.5 * sx, 0.5 * sy, 0.5 * sz], dtype=np.float64)
        inv_d = np.where(np.abs(d_loc) > 1e-9, 1.0 / np.where(np.abs(d_loc) > 1e-9, d_loc, 1.0), 1e12)
        t0 = (-half - o_loc) * inv_d
        t1 = (half - o_loc) * inv_d
        t_enter = np.max(np.minimum(t0, t1), axis=-1)
        t_exit = np.min(np.maximum(t0, t1), axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter < depth)
        t_hit = np.where(t_enter > 0.05, t_enter, t_exit)
        hit &= (t_hit > 0.05) & (t_hit < depth)
        depth[hit] = t_hit[hit]
        rgb[hit] = tuple(int(v) for v in box.get("color", (160, 120, 90)))
        label_id[hit] = oid

    # Hollow elliptical bowls (outer wall + floor + inner cavity)
    for bowl in elliptical_bowls:
        oid = len(names)
        names.append(str(bowl["name"]))
        bx, by = float(bowl["cx"]), float(bowl["cy"])
        rx, ry = float(bowl["rx"]), float(bowl["ry"])
        wall_t = float(bowl["wall_t"])
        z0, z1 = float(bowl["z0"]), float(bowl["z1"])
        floor_z = z0 + min(0.012, 0.25 * (z1 - z0))
        color = tuple(int(v) for v in bowl.get("color", (210, 195, 175)))
        rx_in = max(0.01, rx - wall_t)
        ry_in = max(0.01, ry - wall_t)

        # Sample dense ray march near the bowl AABB for crisp rim + inner wall + floor geometry
        t_lo = max(0.05, float(np.linalg.norm(o - np.array([bx, by, 0.5 * (z0 + z1)]))) - max(rx, ry, z1 - z0) - 0.15)
        t_hi = float(np.linalg.norm(o - np.array([bx, by, 0.5 * (z0 + z1)]))) + max(rx, ry, z1 - z0) + 0.15
        # Intersect outer box first to restrict work
        o_b = o - np.array([bx, by, 0.5 * (z0 + z1)])
        half_b = np.array([rx + 0.005, ry + 0.005, 0.5 * (z1 - z0) + 0.005])
        inv_d = np.where(np.abs(d_w) > 1e-9, 1.0 / np.where(np.abs(d_w) > 1e-9, d_w, 1.0), 1e12)
        tb0 = (-half_b - o_b) * inv_d
        tb1 = (half_b - o_b) * inv_d
        te = np.maximum(np.max(np.minimum(tb0, tb1), axis=-1), t_lo)
        tx = np.minimum(np.min(np.maximum(tb0, tb1), axis=-1), t_hi)
        cand = tx > te
        ys_c, xs_c = np.nonzero(cand)
        if len(ys_c) > 0:
            n_steps = 96
            ts_grid = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)[None, :]
            te_c = te[ys_c, xs_c][:, None]
            tx_c = tx[ys_c, xs_c][:, None]
            t_s = te_c + ts_grid * (tx_c - te_c)
            dc = d_w[ys_c, xs_c]
            px = o[0] + t_s * dc[:, 0:1] - bx
            py = o[1] + t_s * dc[:, 1:2] - by
            pz = o[2] + t_s * dc[:, 2:3]
            in_outer = ((px / rx) ** 2 + (py / ry) ** 2 <= 1.0) & (pz >= z0) & (pz <= z1)
            in_cavity = ((px / rx_in) ** 2 + (py / ry_in) ** 2 < 1.0) & (pz > floor_z)
            solid = in_outer & (~in_cavity)
            any_hit = np.any(solid, axis=1)
            if np.any(any_hit):
                first_k = np.argmax(solid[any_hit], axis=1)
                t_best = t_s[any_hit, first_k]
                yy = ys_c[any_hit]
                xx = xs_c[any_hit]
                closer = t_best < depth[yy, xx]
                yy, xx, t_best = yy[closer], xx[closer], t_best[closer]
                depth[yy, xx] = t_best
                rgb[yy, xx] = color
                label_id[yy, xx] = oid

    depth_f32 = np.where(np.isfinite(depth), depth, np.nan).astype(np.float32)
    masks = {name: (label_id == idx) for idx, name in enumerate(names)}
    frame = CalibratedRGBDFrame(
        camera_id=camera_id,
        rgb_u8=rgb,
        depth_m=depth_f32,
        intrinsics_3x3=K,
        world_from_camera_4x4=T_wc,
        sensor_clock_id="sim",
        observation_ns=observation_ns,
    )
    return frame, masks


# ---------------------------------------------------------------------------
# es-b6w: SAM3ConceptSegmenter cross-concept suppression & box proposal fusion
# ---------------------------------------------------------------------------


def _rect_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.bool_)
    m[y0:y1, x0:x1] = True
    return m


def test_v4110_es_b6w_whole_vs_split_parts_promotion() -> None:
    """Two-tone utensil split ('carrot' 0.738 + 'spoon' 0.531) promotes whole 'spoon' (0.258)."""
    h, w = 100, 140
    m_handle = _rect_mask(h, w, 20, 42, 65, 58)  # 45x16 = 720 px
    m_bowl = _rect_mask(h, w, 66, 38, 102, 62)   # 36x24 = 864 px (1 px seam gap)
    m_whole = m_handle | m_bowl | _rect_mask(h, w, 64, 42, 67, 58)

    cands = [
        ConceptDetection(label="carrot", score=0.738, bbox_xyxy=(20, 42, 65, 58), mask_bool_hw=m_handle),
        ConceptDetection(label="spoon", score=0.531, bbox_xyxy=(66, 38, 102, 62), mask_bool_hw=m_bowl),
        ConceptDetection(label="spoon", score=0.258, bbox_xyxy=(20, 38, 102, 62), mask_bool_hw=m_whole),
    ]
    kept, suppressed = suppress_cross_concept_splits(cands, primary_threshold=0.35, min_whole_score=0.18)
    assert len(kept) == 1
    assert kept[0].label == "spoon"
    assert kept[0].source == "sam3_hybrid_promoted"
    assert kept[0].suppressed_part_count == 2
    assert kept[0].bbox_xyxy == (20, 38, 102, 62)
    comp_labels = {lbl for lbl, _ in kept[0].competing_labels}
    assert comp_labels == {"carrot", "spoon"}
    assert len(suppressed) == 2


def test_v4110_es_b6w_negative_controls_bowl_apple_and_tray() -> None:
    """Negative controls: apple inside bowl AND two separate bowls on a tray are NEVER merged."""
    h, w = 120, 160
    # 1. Apple (20% area) inside bowl (100% area) -> BOTH preserved
    m_bowl = _rect_mask(h, w, 20, 20, 100, 100)   # 6400 px
    m_apple = _rect_mask(h, w, 42, 42, 78, 78)    # 1296 px (~20.2%)
    kept_ba, supp_ba = suppress_cross_concept_splits(
        [
            ConceptDetection(label="bowl", score=0.82, bbox_xyxy=(20, 20, 100, 100), mask_bool_hw=m_bowl),
            ConceptDetection(label="apple", score=0.79, bbox_xyxy=(42, 42, 78, 78), mask_bool_hw=m_apple),
        ]
    )
    assert {d.label for d in kept_ba} == {"bowl", "apple"}
    assert len(supp_ba) == 0

    # 2. Two disconnected bowls (20 px gap) sitting inside a large tray -> ALL THREE preserved
    m_tray = _rect_mask(h, w, 10, 15, 150, 105)    # 12600 px
    m_b1 = _rect_mask(h, w, 15, 20, 70, 100)       # 4400 px
    m_b2 = _rect_mask(h, w, 90, 20, 145, 100)      # 4400 px (20 px gap -> 70% area combined, NOT contiguous!)
    kept_tb, supp_tb = suppress_cross_concept_splits(
        [
            ConceptDetection(label="tray", score=0.75, bbox_xyxy=(10, 15, 150, 105), mask_bool_hw=m_tray),
            ConceptDetection(label="bowl_left", score=0.71, bbox_xyxy=(15, 20, 70, 100), mask_bool_hw=m_b1),
            ConceptDetection(label="bowl_right", score=0.69, bbox_xyxy=(90, 20, 145, 100), mask_bool_hw=m_b2),
        ]
    )
    assert {d.label for d in kept_tb} == {"tray", "bowl_left", "bowl_right"}
    assert len(supp_tb) == 0

    # 3. Cross-concept same-region NMS keeps highest score and logs competing label
    m_mug = _rect_mask(h, w, 30, 30, 70, 70)
    m_cup = _rect_mask(h, w, 32, 31, 69, 69)
    kept_mc, supp_mc = suppress_cross_concept_splits(
        [
            ConceptDetection(label="mug", score=0.85, bbox_xyxy=(30, 30, 70, 70), mask_bool_hw=m_mug),
            ConceptDetection(label="cup", score=0.62, bbox_xyxy=(32, 31, 69, 69), mask_bool_hw=m_cup),
        ]
    )
    assert len(kept_mc) == 1
    assert kept_mc[0].label == "mug"
    assert kept_mc[0].competing_labels == (("cup", 0.62),)
    assert len(supp_mc) == 1 and supp_mc[0].label == "cup"


def test_v4110_es_b6w_segment_concepts_default_honest_and_box_refinement() -> None:
    """Default segment_concepts returns honest masks + overlap/containment metadata without silent drops."""
    h, w = 80, 120
    img = np.zeros((h, w, 3), dtype=np.uint8)
    m_target = _rect_mask(h, w, 15, 20, 45, 50)
    m_handle = _rect_mask(h, w, 15, 20, 30, 50)
    m_head = _rect_mask(h, w, 30, 20, 45, 50)
    m_leak_1 = _rect_mask(h, w, 70, 10, 100, 40)
    m_leak_2 = _rect_mask(h, w, 75, 45, 105, 75)

    class _MockProcessor:
        def __call__(self, *, images=None, text=None, input_boxes=None, input_boxes_labels=None, return_tensors="pt"):
            return {
                "text": text,
                "input_boxes": input_boxes,
                "original_sizes": [[h, w]],
            }

        def post_process_instance_segmentation(self, outputs, *, threshold, mask_threshold, target_sizes):
            masks = outputs["masks"]
            boxes = outputs["boxes"]
            scores = outputs["scores"]
            keep = [i for i, s in enumerate(scores) if s >= threshold]
            return [
                {
                    "masks": np.asarray([masks[i] for i in keep], dtype=bool) if keep else np.zeros((0, h, w), dtype=bool),
                    "boxes": np.asarray([boxes[i] for i in keep], dtype=np.float32) if keep else np.zeros((0, 4), dtype=np.float32),
                    "scores": np.asarray([scores[i] for i in keep], dtype=np.float32) if keep else np.zeros((0,), dtype=np.float32),
                }
            ]

    class _MockModel:
        def __call__(self, *, text=None, input_boxes=None, original_sizes=None):
            if input_boxes is None:
                if text == "carrot":
                    return {"masks": [m_handle], "boxes": [(15, 20, 30, 50)], "scores": [0.74]}
                if text == "spoon":
                    # Whole spoon (0.42) + head (0.53) + low-confidence noise (0.21 < threshold 0.35)
                    return {
                        "masks": [m_head, m_target, m_leak_1],
                        "boxes": [(30, 20, 45, 50), (15, 20, 45, 50), (70, 10, 100, 40)],
                        "scores": [0.53, 0.42, 0.21],
                    }
                # Low-res text prompts return empty
                return {"masks": [], "boxes": [], "scores": []}
            box = input_boxes[0][0]
            # Box prompt near (15, 20, 45, 50) returns the true mask PLUS 2 image-wide exemplar leaks!
            if abs(box[0] - 15.0) < 5.0:
                return {
                    "masks": [m_leak_1, m_target, m_leak_2],
                    "boxes": [(70, 10, 100, 40), (16, 21, 44, 49), (75, 45, 105, 75)],
                    "scores": [0.92, 0.31, 0.88],
                }
            return {"masks": [], "boxes": [], "scores": []}

    seg = SAM3ConceptSegmenter(_model=_MockModel(), _processor=_MockProcessor())

    # 1. Default suppress_splits=False: honest detections strictly >= threshold=0.35, zero silent drops,
    #    pure geometric containment metadata populated (whole spoon contains carrot + spoon head!)
    res_honest = seg.segment_concepts(img, prompts=["carrot", "spoon"], threshold=0.35)
    assert len(res_honest.suppressed_detections) == 0
    assert len(res_honest.detections) == 3  # 0.21 leak NOT fished out; all 3 >=0.35 kept honestly!
    whole_det = [d for d in res_honest.detections if d.bbox_xyxy == (15.0, 20.0, 45.0, 50.0)][0]
    assert set(whole_det.contained_labels) == {"carrot", "spoon"}
    handle_det = [d for d in res_honest.detections if d.label == "carrot"][0]
    assert handle_det.contained_in_labels == ("spoon",)

    # 2. Explicit opt-in suppress_splits=True suppresses the two split parts cleanly
    res_supp = seg.segment_concepts(img, prompts=["carrot", "spoon"], threshold=0.35, suppress_splits=True)
    assert len(res_supp.detections) == 1
    assert res_supp.detections[0].label == "spoon"
    assert res_supp.detections[0].suppressed_part_count == 2

    # 3. ExternalBoxProposal refinement filters Sam3Model visual-exemplar leaks strictly by box IoU
    ext = [
        ExternalBoxProposal(label="red cube", bbox_xyxy=(15, 20, 45, 50), score=0.46, source="gdino"),
        ExternalBoxProposal(label="missed block", bbox_xyxy=(80, 40, 110, 70), score=0.52, source="gdino"),
    ]
    res_ext = seg.segment_concepts(
        img,
        prompts=["red cube", "missed block"],
        threshold=0.35,
        external_proposals=ext,
        allow_box_mask_fallback=True,
    )
    assert len(res_ext.detections) == 2
    by_lbl = {d.label: d for d in res_ext.detections}
    assert by_lbl["red cube"].source == "sam3_box_prompt"
    assert by_lbl["red cube"].bbox_xyxy == (16.0, 21.0, 44.0, 49.0)
    assert by_lbl["red cube"].score == pytest.approx(0.46)
    assert by_lbl["missed block"].source == "external_box_fallback"

    hints = res_ext.to_mask_hints("cam0")
    assert len(hints) == 2
    assert all(isinstance(hm, EntityMaskHint2D) and hm.camera_id == "cam0" for hm in hints)

    res_strict = seg.segment_concepts(
        img,
        prompts=["red cube", "missed block"],
        external_proposals=ext,
        allow_box_mask_fallback=False,
    )
    assert [d.label for d in res_strict.detections] == ["red cube"]


def test_v4110_es_b6w_live_gpu_sam3_segment_concepts() -> None:
    """Live RTX 4090 D smoke test for SAM3ConceptSegmenter.segment_concepts (auto-skipped without GPU/weights)."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if not torch.cuda.is_available() or not hasattr(transformers, "Sam3Model"):
        pytest.skip("CUDA + transformers Sam3Model required for live GPU test")

    # Prefer cached YCBInEOAT bleach0 frame if present on host, else a synthetic textured tabletop frame
    ycb_img_path = Path("/home/hugh/tc/evidencescene/data/ycbineoat/bleach0/rgb/000000.png")
    if ycb_img_path.exists():
        from PIL import Image

        rgb_u8 = np.asarray(Image.open(ycb_img_path).convert("RGB"), dtype=np.uint8)
        prompts = ["bleach bottle", "white bottle", "bottle cap"]
        ext = [ExternalBoxProposal(label="bleach bottle", bbox_xyxy=(240, 170, 390, 400), score=0.50)]
    else:
        f, _ = _render_boxes_and_bowls(
            "cam0",
            (0.0, -0.45, 0.55),
            (0.0, 0.0, 0.04),
            boxes=[
                {"name": "red_box", "center": (0.0, 0.0, 0.04), "extents": (0.08, 0.08, 0.08), "color": (210, 40, 35)},
            ],
            width=320,
            height=240,
        )
        rgb_u8 = f.rgb_u8
        prompts = ["red box", "red block"]
        ext = []

    try:
        seg = SAM3ConceptSegmenter(local_files_only=True)
        res = seg.segment_concepts(rgb_u8, prompts=prompts, threshold=0.30, external_proposals=ext)
    except Exception as exc:
        if "local_files_only" in str(exc) or "cannot find the requested files" in str(exc).lower():
            pytest.skip(f"facebook/sam3 weights not cached locally: {exc}")
        raise

    assert res.image_width == rgb_u8.shape[1]
    assert res.image_height == rgb_u8.shape[0]
    assert res.latency_ms > 0.0
    if ycb_img_path.exists():
        assert len(res.detections) >= 1
        assert any(int(np.count_nonzero(d.mask_bool_hw)) >= 500 for d in res.detections)


# ---------------------------------------------------------------------------
# es-86v: Pure-3D physical-continuity anti-split guard during ingestion
# ---------------------------------------------------------------------------


def test_v4110_es_86v_two_tone_utensil_anti_split_annotate_merge_off() -> None:
    """Default anti_split_3d='annotate' surfaces honest 3D continuity evidence; explicit 'merge' merges."""
    # Wooden handle (-0.075..0.000) + silver bowl head (0.000..0.065), 1.8 cm tall, zero gap at x=0
    utensil_parts = [
        {"name": "handle", "center": (-0.0375, 0.0, 0.009), "extents": (0.075, 0.018, 0.018), "color": (210, 125, 45)},
        {"name": "bowl_head", "center": (0.0325, 0.0, 0.010), "extents": (0.065, 0.032, 0.020), "color": (195, 200, 210)},
    ]
    f0, m0 = _render_boxes_and_bowls(
        "cam0",
        (0.0, -0.22, 0.42),
        (0.0, 0.0, 0.01),
        boxes=utensil_parts,
        width=200,
        height=150,
    )
    hints = [
        EntityMaskHint2D("cam0", mask_bool_hw=m0["handle"], entity_id_hint="carrot", source_id="sam3", confidence=0.738),
        EntityMaskHint2D("cam0", mask_bool_hw=m0["bowl_head"], entity_id_hint="spoon", source_id="sam3", confidence=0.531),
    ]

    client = SceneClient.in_process(SceneService())
    try:
        # 1. Default anti_split_3d="annotate": never silently merges; surfaces honest 3D seam evidence!
        sc_def = client.open_scene("es_86v_default_annotate")
        res_def = sc_def.writer.ingest_frames(
            [f0],
            plane_hint=PlaneHint.horizontal(0.0),
            stride=1,
            mask_hints=hints,
            entity_graph_mode="hybrid",
        )
        assert res_def["volumetric_graph"]["anti_split_3d"] == "annotate"
        assert res_def["volumetric_graph"]["anti_split_merges"] == 0
        assert res_def["volumetric_graph"]["label_ambiguity_entities"] == 2
        ents_def = sc_def.queries.snapshot()["entity_states_3d"]
        assert set(ents_def.keys()) == {"carrot", "spoon"}
        for eid, peer in (("carrot", "spoon"), ("spoon", "carrot")):
            em = ents_def[eid]["metrics"]
            assert em["label_ambiguity"] is True
            assert em["anti_split_merged"] is False
            assert peer in em["physical_continuity_peers"]
            assert 0.0 <= em["seam_gap_m"] <= 0.010
            assert 0.0 <= em["seam_dz_m"] <= 0.010
            assert "overlap_iomin" in em

        # 2. Explicit opt-in anti_split_3d="merge": fuses pure-3D-continuous body into ONE entity!
        sc_m = client.open_scene("es_86v_merge")
        res_m = sc_m.writer.ingest_frames(
            [f0],
            plane_hint=PlaneHint.horizontal(0.0),
            stride=1,
            mask_hints=hints,
            entity_graph_mode="hybrid",
            anti_split_3d="merge",
        )
        assert res_m["volumetric_graph"]["anti_split_3d"] == "merge"
        assert res_m["volumetric_graph"]["anti_split_merges"] == 1
        assert res_m["volumetric_graph"]["label_ambiguity_entities"] == 1
        ents_m = sc_m.queries.snapshot()["entity_states_3d"]
        assert len(ents_m) == 1, ents_m.keys()
        only_ent = next(iter(ents_m.values()))
        assert max(only_ent["obb"]["extents_xyz_m"]) >= 0.115
        assert only_ent["metrics"]["label_ambiguity"] is True
        assert only_ent["metrics"]["anti_split_merged"] is True
        assert set(only_ent["metrics"]["merged_entity_id_hints"]) == {"carrot", "spoon"}
        assert "overlap_iomin" in only_ent["metrics"]
        assert "anti_split_3d_merged" in only_ent["provenance_sources"]

        # 3. anti_split_3d="off": keeps 2 entities without label_ambiguity
        sc_off = client.open_scene("es_86v_off")
        sc_off.writer.ingest_frames(
            [f0],
            plane_hint=PlaneHint.horizontal(0.0),
            stride=1,
            mask_hints=hints,
            anti_split_3d="off",
        )
        ents_off = sc_off.queries.snapshot()["entity_states_3d"]
        assert set(ents_off.keys()) == {"carrot", "spoon"}
        assert not ents_off["carrot"]["metrics"].get("label_ambiguity", False)
    finally:
        client.close()


def test_v4110_es_86v_bulky_separated_stacked_and_contained_guards() -> None:
    """Default annotate keeps touching blocks separate with seam metrics; merge never fuses gapped/stacked/contained."""
    # 1. Bulky zero-gap touching blocks: default "annotate" preserves both + seam metrics; explicit "merge" fuses
    bulky = [
        {"name": "block_a", "center": (-0.04, 0.0, 0.035), "extents": (0.08, 0.06, 0.07), "color": (210, 60, 50)},
        {"name": "block_b", "center": (0.04, 0.0, 0.035), "extents": (0.08, 0.045, 0.07), "color": (45, 190, 75)},
    ]
    fb, mb = _render_boxes_and_bowls("c0", (-0.05, -0.32, 0.58), (0.0, 0.0, 0.035), boxes=bulky)
    bhints = [
        EntityMaskHint2D("c0", mask_bool_hw=mb["block_a"], entity_id_hint="block_a"),
        EntityMaskHint2D("c0", mask_bool_hw=mb["block_b"], entity_id_hint="block_b"),
    ]
    rt_ann = EvidenceSceneRuntime("world")
    rt_ann.ingest_frames([fb], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=bhints)
    st_ann = rt_ann.snapshot().entity_states_3d
    assert set(st_ann.keys()) == {"block_a", "block_b"}
    assert st_ann["block_a"].metrics.get("label_ambiguity") is True
    assert "block_b" in st_ann["block_a"].metrics.get("physical_continuity_peers", [])
    assert st_ann["block_a"].metrics.get("seam_gap_m", 1.0) <= 0.010

    rt_merge = EvidenceSceneRuntime("world")
    rt_merge.ingest_frames([fb], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=bhints, anti_split_3d="merge")
    st_merge = rt_merge.snapshot().entity_states_3d
    assert len(st_merge) == 1
    only_m = next(iter(st_merge.values()))
    assert only_m.metrics.get("anti_split_merged") is True
    assert set(only_m.metrics.get("merged_entity_id_hints", ())) == {"block_a", "block_b"}

    # 2. Genuinely separated utensils (2.5 cm air gap): NEVER merged even under "merge"
    sep_spoons = [
        {"name": "s1", "center": (-0.05, 0.0, 0.009), "extents": (0.075, 0.020, 0.018), "color": (210, 125, 45)},
        {"name": "s2", "center": (0.05, 0.0, 0.009), "extents": (0.075, 0.020, 0.018), "color": (195, 200, 210)},
    ]
    fs, ms = _render_boxes_and_bowls("c0", (0.0, -0.22, 0.42), (0.0, 0.0, 0.01), boxes=sep_spoons)
    shints = [
        EntityMaskHint2D("c0", mask_bool_hw=ms["s1"], entity_id_hint="s1"),
        EntityMaskHint2D("c0", mask_bool_hw=ms["s2"], entity_id_hint="s2"),
    ]
    rt_sep = EvidenceSceneRuntime("world")
    rt_sep.ingest_frames([fs], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=shints, anti_split_3d="merge")
    st_sep = rt_sep.snapshot().entity_states_3d
    assert set(st_sep.keys()) == {"s1", "s2"}
    assert not st_sep["s1"].metrics.get("label_ambiguity", False)

    # 3. Vertically stacked blocks: NEVER merged even under "merge"
    stacked = [
        {"name": "base", "center": (0.0, 0.0, 0.025), "extents": (0.08, 0.08, 0.05), "color": (180, 90, 60)},
        {"name": "top_blk", "center": (0.0, 0.0, 0.070), "extents": (0.04, 0.04, 0.04), "color": (50, 160, 210)},
    ]
    fst, mst = _render_boxes_and_bowls("c0", (0.0, -0.30, 0.45), (0.0, 0.0, 0.04), boxes=stacked)
    st_hints = [
        EntityMaskHint2D("c0", mask_bool_hw=mst["base"], entity_id_hint="base"),
        EntityMaskHint2D("c0", mask_bool_hw=mst["top_blk"], entity_id_hint="top_blk"),
    ]
    rt_st = EvidenceSceneRuntime("world")
    rt_st.ingest_frames([fst], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=st_hints, anti_split_3d="merge")
    assert set(rt_st.snapshot().entity_states_3d.keys()) == {"base", "top_blk"}

    # 4. Cube inside hollow bowl: NEVER merged even under "merge"
    bowl_spec = {"name": "bowl", "cx": 0.0, "cy": 0.0, "rx": 0.09, "ry": 0.09, "wall_t": 0.012, "z0": 0.0, "z1": 0.065}
    cube_in = {"name": "cube", "center": (0.0, 0.0, 0.028), "extents": (0.036, 0.036, 0.032), "color": (210, 50, 45)}
    fc, mc = _render_boxes_and_bowls("c0", (0.0, -0.18, 0.55), (0.0, 0.0, 0.03), boxes=[cube_in], elliptical_bowls=[bowl_spec])
    chints = [
        EntityMaskHint2D("c0", mask_bool_hw=mc["bowl"], entity_id_hint="bowl"),
        EntityMaskHint2D("c0", mask_bool_hw=mc["cube"], entity_id_hint="cube"),
    ]
    rt_c = EvidenceSceneRuntime("world")
    rt_c.ingest_frames([fc], plane_hint=PlaneHint.horizontal(0.0), stride=1, mask_hints=chints, anti_split_3d="merge")
    assert set(rt_c.snapshot().entity_states_3d.keys()) == {"bowl", "cube"}


# ---------------------------------------------------------------------------
# es-isv: Workspace-comfort radial reach preference & singularity guard in rim_pinch
# ---------------------------------------------------------------------------


def test_v4110_es_isv_reach_spec_validation_and_rim_pinch_comfort() -> None:
    """Close hollow bowl escapes <0.21 m inner base singularity and honors preferred_reach_range_m."""
    # 1. ReachCapabilitySpec round-trip & validation
    spec = ReachCapabilitySpec(base_xy_m=(0.0, 0.0), r_vertical_max_m=0.50, preferred_reach_range_m=(0.26, 0.40))
    payload = spec.to_payload()
    assert payload["preferred_reach_range_m"] == [0.26, 0.40]
    assert ReachCapabilitySpec.from_payload(payload) == spec
    with pytest.raises(ValueError):
        ReachCapabilitySpec.from_payload({"preferred_reach_range_m": [0.40, 0.25]})
    with pytest.raises(ValueError):
        ReachCapabilitySpec.from_payload({"preferred_reach_range_m": [-0.05, 0.30]})

    # 2. Close bowl at r = 0.28 m (rim_radius = 0.10 m -> inner rim at r = 0.18 m < 0.21 m singularity!)
    bowl_close = {"name": "pot", "cx": 0.28, "cy": 0.0, "rx": 0.105, "ry": 0.100, "wall_t": 0.010, "z0": 0.0, "z1": 0.125}
    f1, _ = _render_boxes_and_bowls(
        "cam_top",
        cam_pos=(0.28, -0.18, 0.68),
        target=(0.28, 0.0, 0.06),
        elliptical_bowls=[bowl_close],
        observation_ns=1_000_000,
    )
    f2, _ = _render_boxes_and_bowls(
        "cam_side",
        cam_pos=(0.02, -0.26, 0.52),
        target=(0.28, 0.0, 0.06),
        elliptical_bowls=[bowl_close],
        observation_ns=1_000_000,
    )

    # 3. Very close bowl at r = 0.20 m (inner rim at 0.10 m, outer rim at 0.30 m)
    bowl_vclose = {"name": "vclose_pot", "cx": 0.20, "cy": 0.0, "rx": 0.105, "ry": 0.100, "wall_t": 0.010, "z0": 0.0, "z1": 0.125}
    fv1, _ = _render_boxes_and_bowls(
        "cam_top",
        cam_pos=(0.20, -0.18, 0.68),
        target=(0.20, 0.0, 0.06),
        elliptical_bowls=[bowl_vclose],
        observation_ns=2_000_000,
    )
    fv2, _ = _render_boxes_and_bowls(
        "cam_side",
        cam_pos=(-0.05, -0.26, 0.52),
        target=(0.20, 0.0, 0.06),
        elliptical_bowls=[bowl_vclose],
        observation_ns=2_000_000,
    )

    client = SceneClient.in_process(SceneService())
    try:
        sc = client.open_scene("es_isv_close_bowl")
        sc.writer.ingest_frames([f1, f2], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)

        # 1. Without preferred_reach_range_m: zero hardcoded 0.22 m cutoff so compact desktop arms
        #    (e.g. SO-101) can legitimately pick near-side arcs inside 0.14-0.22 m!
        aff_none = sc.queries.entity_affordances(
            "pot",
            prior_label_or_spec_id="bowl",
            seed_world_xyz_m=(0.28, 0.0, 0.06),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.095,
            open_jaw_span_m=0.095,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.50,
        )
        assert aff_none["decision"] == "ready", aff_none
        best_none = aff_none["proposals"][0]
        assert best_none["grasp_mode"] == "rim_pinch", best_none
        r_none = math.hypot(best_none["grasp_xyz_m"][0], best_none["grasp_xyz_m"][1])
        assert r_none <= 0.23, f"Without preferred_reach_range_m, near-side rim should remain selectable, got r={r_none:.4f} m"

        # 2. Explicit Franka/UR-style preferred_reach_range_m=(0.26, 0.42) steers rim_pinch cleanly out of <0.22 m!
        aff_pref = sc.queries.entity_affordances(
            "pot",
            prior_label_or_spec_id="bowl",
            seed_world_xyz_m=(0.28, 0.0, 0.06),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.095,
            open_jaw_span_m=0.095,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.50,
            preferred_reach_range_m=(0.26, 0.42),
        )
        assert aff_pref["decision"] == "ready", aff_pref
        assert aff_pref["metrics"]["preferred_reach_range_m"] == [0.26, 0.42]
        best_pref = aff_pref["proposals"][0]
        assert best_pref["grasp_mode"] == "rim_pinch"
        r_pref = math.hypot(best_pref["grasp_xyz_m"][0], best_pref["grasp_xyz_m"][1])
        assert 0.25 <= r_pref <= 0.42, f"Expected rim_pinch inside [0.26, 0.42] m, got r={r_pref:.4f} m"

        # 3. Very close bowl (center r=0.20 m, inner rim 0.10 m, outer rim 0.30 m):
        #    robot declaring preferred_reach_range_m=(0.24, 0.40) escapes to outer arc >= 0.24 m,
        #    while a desktop arm declaring preferred_reach_range_m=(0.14, 0.22) selects the compact near-mid arc!
        sc_vc = client.open_scene("es_isv_very_close_bowl")
        sc_vc.writer.ingest_frames([fv1, fv2], plane_hint=PlaneHint.horizontal(0.0), stride=1, enable_entity_graph=True)
        aff_large = sc_vc.queries.entity_affordances(
            "vclose_pot",
            prior_label_or_spec_id="bowl",
            seed_world_xyz_m=(0.20, 0.0, 0.06),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.095,
            open_jaw_span_m=0.095,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.50,
            preferred_reach_range_m=(0.24, 0.40),
        )
        assert aff_large["decision"] == "ready", aff_large
        r_large = math.hypot(aff_large["proposals"][0]["grasp_xyz_m"][0], aff_large["proposals"][0]["grasp_xyz_m"][1])
        assert r_large >= 0.24, f"Expected preferred_reach_range_m=(0.24,0.40) to pick outer arc >=0.24 m, got r={r_large:.4f} m"

        aff_desktop = sc_vc.queries.entity_affordances(
            "vclose_pot",
            prior_label_or_spec_id="bowl",
            seed_world_xyz_m=(0.20, 0.0, 0.06),
            support_plane_z_m=0.0,
            max_jaw_width_m=0.095,
            open_jaw_span_m=0.095,
            base_xy_m=(0.0, 0.0),
            r_vertical_max_m=0.32,
            preferred_reach_range_m=(0.14, 0.22),
        )
        assert aff_desktop["decision"] == "ready", aff_desktop
        r_desk = math.hypot(aff_desktop["proposals"][0]["grasp_xyz_m"][0], aff_desktop["proposals"][0]["grasp_xyz_m"][1])
        assert 0.13 <= r_desk <= 0.23, f"Expected desktop arm preferred range [0.14,0.22] m, got r={r_desk:.4f} m"
    finally:
        client.close()
