"""Calibrated cross-view identity evidence for same-label continuity peers (es-u0z).

Preserves ``anti_split_3d="annotate"`` and fail-closed ``label_ambiguity=True``:
this module NEVER silently merges continuity peers. Instead, it attaches structured,
calibrated multi-view depth and direct-vs-derived semantic corroboration evidence
(plus actionable viewpoint hints) to ``ObjectState3D.metrics["identity_evidence"]``
so downstream consumers can distinguish:

  - ``"confirmed_single_entity_independent_view"``: at least one independent calibrated,
    synchronized viewpoint (baseline >= 2 cm from conflicting camera(s)) directly
    detected exactly ONE unprompted same-label instance mask (``observed_instance_mask=True``,
    ``mask_derivation is None``) whose depth-consistent 3D reprojection covers BOTH
    subject and peer surfaces, with zero independent contradicting cameras.
  - ``"contradicted_distinct_peers"``: peers carry distinct known concept labels, OR
    independent calibrated views directly detect >= 2 distinct same-label masks, OR an
    independent calibrated view observes the peer surface at matching depth strictly
    outside its single direct same-label mask.
  - ``"unknown_uncorroborated"``: all remaining cases — including other cameras that
    observe the 3D surface at matching depth with 0 direct masks, cameras with ONLY
    derived masks (``spatial_prompt`` / ``projected_text_crop`` / ``reconciled_instances``),
    colocated (< 2 cm) or unsynchronized/uncalibrated cameras, occluded views, or OOF views.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from evidencescene.volumetric.clearance_primitives import _box_sdf_points, summarize_camera_repositioning
from evidencescene.volumetric.geometry_ops import (
    _backproject_view_points,
    _evaluate_obb_ray_visibility,
    _is_anonymous_entity_id,
)
from evidencescene.volumetric.graph_types import (
    CalibratedViewAdapter,
    EntityMaskHint2D,
    ObjectState3D,
    _fast_lab_signature,
    _lab_similarity,
)

IDENTITY_EVIDENCE_STATUSES = frozenset(
    {
        "confirmed_single_entity_independent_view",
        "contradicted_distinct_peers",
        "unknown_uncorroborated",
    }
)

_ANON_ID_RE = re.compile(r"^(?:obj|res|proposal)_\d+$")
_INSTANCE_SUFFIX_RE = re.compile(r"_\d+$")

MIN_INDEPENDENT_BASELINE_M = 0.02
MAX_SYNC_SKEW_NS = 100_000_000  # 100 ms
DEPTH_CONSISTENCY_TOL_M = 0.012
MIN_DEPTH_CONSISTENT_SAMPLES = 16
MIN_DEPTH_CONSISTENT_FRAC = 0.15
MIN_SINGLE_MASK_COVERAGE = 0.85
MAX_CONTRADICTING_PEER_COVERAGE = 0.15


def _normalize_label(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s or _ANON_ID_RE.match(s):
        return None
    s = _INSTANCE_SUFFIX_RE.sub("", s).strip()
    return s or None


def _hint_concept_label(hint: EntityMaskHint2D) -> str | None:
    lbl = _normalize_label(hint.concept_label)
    if lbl is not None:
        return lbl
    return _normalize_label(hint.entity_id_hint)


def _is_direct_unprompted_mask(hint: EntityMaskHint2D) -> bool:
    """Return True iff ``hint`` is a direct, unprompted pixel instance mask (never derived/bbox-only)."""
    return bool(
        hint.observed_instance_mask
        and hint.mask_derivation is None
        and hint.mask_bool_hw is not None
    )


def _is_derived_mask(hint: EntityMaskHint2D) -> bool:
    """Return True iff ``hint`` is derived (e.g. spatial_prompt / projected_text_crop) or non-direct."""
    return bool(hint.mask_derivation is not None or not hint.observed_instance_mask)


def _candidate_concept_label(
    eid: str,
    cand: Mapping[str, Any],
    mask_hints: Sequence[EntityMaskHint2D],
) -> str | None:
    labels: set[str] = set()
    for i in cand.get("hint_indices", ()):
        if 0 <= int(i) < len(mask_hints):
            lbl = _hint_concept_label(mask_hints[int(i)])
            if lbl is not None:
                labels.add(lbl)
    if len(labels) > 1:
        return None
    if len(labels) == 1:
        return next(iter(labels))
    lbl = _normalize_label(cand.get("entity_id_hint"))
    return lbl if lbl is not None else _normalize_label(eid)


def _subsample_points(pts_w: np.ndarray, max_points: int = 2048) -> np.ndarray:
    pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
    if len(pts) <= max_points:
        return pts
    pick = np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
    return pts[pick]


def _points_excluding_camera(
    cand: Mapping[str, Any],
    exclude_cam_id: str,
    mask_hints: Sequence[EntityMaskHint2D],
    views_by_id: Mapping[str, CalibratedViewAdapter],
    support_plane_z_m: float | None,
) -> np.ndarray:
    """Return candidate 3D points contributed by cameras other than ``exclude_cam_id`` when available."""
    hint_indices = cand.get("hint_indices", ())
    other_chunks: list[np.ndarray] = []
    has_cam = False
    for hi in hint_indices:
        if not (0 <= int(hi) < len(mask_hints)):
            continue
        h = mask_hints[int(hi)]
        if h.camera_id == exclude_cam_id:
            has_cam = True
            continue
        v = views_by_id.get(h.camera_id)
        if v is None or h.mask_bool_hw is None:
            continue
        m = np.asarray(h.mask_bool_hw, dtype=np.bool_)
        if m.shape != (v.height, v.width):
            continue
        st = 1 if int(np.count_nonzero(m)) <= 4000 else 2
        pts_h, _ = _backproject_view_points(v, stride=st, pixel_mask=m)
        if len(pts_h) > 0:
            if support_plane_z_m is not None:
                fg = pts_h[:, 2] >= (float(support_plane_z_m) + 0.006)
                if int(np.count_nonzero(fg)) >= 12:
                    pts_h = pts_h[fg]
            other_chunks.append(pts_h)
    if has_cam and other_chunks:
        return _subsample_points(np.vstack(other_chunks))
    return _subsample_points(cand["pts_w"])


def _project_points_depth_support(
    pts_w: np.ndarray,
    view: CalibratedViewAdapter,
    *,
    depth_tol_m: float = DEPTH_CONSISTENCY_TOL_M,
) -> dict[str, Any]:
    """Project 3D surface points into ``view`` and partition into depth-consistent/occluded/farther/OOF."""
    pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
    total = int(len(pts))
    if total == 0:
        return {
            "total": 0,
            "in_fov": 0,
            "depth_consistent": 0,
            "closer_occluded": 0,
            "farther": 0,
            "dropout": 0,
            "dc_vi": np.empty((0,), dtype=np.int32),
            "dc_ui": np.empty((0,), dtype=np.int32),
        }

    u, v, z_exp = view.project_world_points(pts)
    h, w = int(view.height), int(view.width)
    in_fov = (
        (z_exp >= float(view.min_depth_m))
        & (z_exp <= float(view.max_depth_m))
        & (u >= 0.0)
        & (u < float(w))
        & (v >= 0.0)
        & (v < float(h))
    )
    n_in_fov = int(np.count_nonzero(in_fov))
    if n_in_fov == 0:
        return {
            "total": total,
            "in_fov": 0,
            "depth_consistent": 0,
            "closer_occluded": 0,
            "farther": 0,
            "dropout": 0,
            "dc_vi": np.empty((0,), dtype=np.int32),
            "dc_ui": np.empty((0,), dtype=np.int32),
        }

    ui = np.clip(np.rint(u[in_fov]).astype(np.int32), 0, w - 1)
    vi = np.clip(np.rint(v[in_fov]).astype(np.int32), 0, h - 1)
    z_e = z_exp[in_fov]
    val_eff, z_meas = view.effective_valid_at(vi, ui)
    em = view.exclude_mask
    excl_s = np.asarray(em[vi, ui], dtype=np.bool_) if em is not None else np.zeros((len(ui),), dtype=bool)

    tol = float(depth_tol_m)
    dc_mask = val_eff & (np.abs(z_meas - z_e) <= tol)
    closer_mask = (val_eff & (z_meas < (z_e - tol))) | excl_s
    farther_mask = val_eff & (z_meas > (z_e + tol))
    dropout_mask = (~val_eff) & (~excl_s)

    return {
        "total": total,
        "in_fov": n_in_fov,
        "depth_consistent": int(np.count_nonzero(dc_mask)),
        "closer_occluded": int(np.count_nonzero(closer_mask)),
        "farther": int(np.count_nonzero(farther_mask)),
        "dropout": int(np.count_nonzero(dropout_mask)),
        "dc_vi": vi[dc_mask],
        "dc_ui": ui[dc_mask],
    }


def _views_synchronized_and_calibrated(
    view_a: CalibratedViewAdapter,
    view_b: CalibratedViewAdapter,
    *,
    max_skew_ns: int = MAX_SYNC_SKEW_NS,
) -> bool:
    if str(view_a.pose_source) != "calibrated_known" or str(view_b.pose_source) != "calibrated_known":
        return False
    clk_a = str(view_a.sensor_clock_id or "").strip()
    clk_b = str(view_b.sensor_clock_id or "").strip()
    ts_a = view_a.observation_ns
    ts_b = view_b.observation_ns
    if clk_a or clk_b:
        if not clk_a or not clk_b or clk_a != clk_b:
            return False
    if ts_a is not None or ts_b is not None:
        if ts_a is None or ts_b is None:
            return False
        if abs(int(ts_a) - int(ts_b)) > int(max_skew_ns):
            return False
    return True


def _camera_baseline_m(view_a: CalibratedViewAdapter, view_b: CalibratedViewAdapter) -> float:
    pa = np.asarray(view_a.world_from_camera_4x4[:3, 3], dtype=np.float64)
    pb = np.asarray(view_b.world_from_camera_4x4[:3, 3], dtype=np.float64)
    return float(np.linalg.norm(pa - pb))


def _hint_mask_hw(hint: EntityMaskHint2D, view: CalibratedViewAdapter) -> np.ndarray | None:
    if hint.mask_bool_hw is not None:
        m = np.asarray(hint.mask_bool_hw, dtype=np.bool_)
        return m if m.shape == (view.height, view.width) else None
    if hint.bbox_xyxy is not None:
        h, w = int(view.height), int(view.width)
        x0, y0, x1, y1 = hint.bbox_xyxy
        u0 = max(0, min(w, int(math.floor(x0))))
        u1 = max(0, min(w, int(math.ceil(x1))))
        v0 = max(0, min(h, int(math.floor(y0))))
        v1 = max(0, min(h, int(math.ceil(y1))))
        m = np.zeros((h, w), dtype=np.bool_)
        m[v0:v1, u0:u1] = True
        return m
    return None


def _mask_overlap_stats(
    mask_hw: np.ndarray,
    dc_vi: np.ndarray,
    dc_ui: np.ndarray,
) -> tuple[int, float]:
    n = len(dc_vi)
    if n == 0:
        return 0, 0.0
    hits = int(np.count_nonzero(mask_hw[dc_vi, dc_ui]))
    return hits, hits / float(n)


def evaluate_continuity_peer_identity_evidence(
    eid: str,
    cand: Mapping[str, Any],
    peer_eids: Sequence[str],
    visible_meta_by_id: Mapping[str, Mapping[str, Any]],
    mask_hints: Sequence[EntityMaskHint2D],
    views_by_id: Mapping[str, CalibratedViewAdapter],
    *,
    anti_split_mode: str = "annotate",
    support_plane_z_m: float | None = None,
) -> dict[str, Any]:
    """Compute calibrated cross-view identity corroboration evidence for continuity peers."""
    subj_label = _candidate_concept_label(eid, cand, mask_hints)
    resolved_peers = [str(p) for p in peer_eids if str(p) in visible_meta_by_id and str(p) != eid]
    all_views = list(views_by_id.values())

    hints_by_cam: dict[str, list[tuple[int, EntityMaskHint2D]]] = {}
    for hi, h in enumerate(mask_hints):
        if h.camera_id in views_by_id:
            hints_by_cam.setdefault(h.camera_id, []).append((hi, h))

    per_peer_out: dict[str, dict[str, Any]] = {}
    all_conflicting_cams: set[str] = set()
    all_corrob_cams: set[str] = set()
    all_contra_cams: set[str] = set()
    all_derived_cams: set[str] = set()
    derived_excluded = False

    # Aggregate camera-level support across all peers (exact values when 1 peer, conservative union when >1)
    cam_support_agg: dict[str, dict[str, Any]] = {}
    shared_label_all: str | None = subj_label
    any_same_label = False
    any_distinct_label = False

    for peer_eid in resolved_peers:
        peer_cand = visible_meta_by_id[peer_eid]
        peer_label = _candidate_concept_label(peer_eid, peer_cand, mask_hints)
        same_label = bool(subj_label is not None and peer_label is not None and subj_label == peer_label)
        if same_label:
            any_same_label = True
        elif subj_label is not None and peer_label is not None and subj_label != peer_label:
            any_distinct_label = True
            shared_label_all = None

        # Precompute depth-consistent projection of subject & peer into every calibrated view
        proj_subj_by_cam: dict[str, dict[str, Any]] = {}
        proj_peer_by_cam: dict[str, dict[str, Any]] = {}
        direct_masks_by_cam: dict[str, list[tuple[int, EntityMaskHint2D, np.ndarray, float, float]]] = {}
        derived_masks_by_cam: dict[str, list[int]] = {}

        for cid, view in views_by_id.items():
            pts_s = _points_excluding_camera(cand, cid, mask_hints, views_by_id, support_plane_z_m)
            pts_p = _points_excluding_camera(peer_cand, cid, mask_hints, views_by_id, support_plane_z_m)
            ps = _project_points_depth_support(pts_s, view)
            pp = _project_points_depth_support(pts_p, view)
            proj_subj_by_cam[cid] = ps
            proj_peer_by_cam[cid] = pp

            direct_hits: list[tuple[int, EntityMaskHint2D, np.ndarray, float, float]] = []
            derived_hits: list[int] = []
            for hi, h in hints_by_cam.get(cid, ()):
                m_hw = _hint_mask_hw(h, view)
                if m_hw is None:
                    continue
                hs_cnt, hs_cov = _mask_overlap_stats(m_hw, ps["dc_vi"], ps["dc_ui"])
                hp_cnt, hp_cov = _mask_overlap_stats(m_hw, pp["dc_vi"], pp["dc_ui"])
                overlaps_pair = (
                    (hs_cnt >= 8 and hs_cov >= 0.10)
                    or (hp_cnt >= 8 and hp_cov >= 0.10)
                    or (hi in cand.get("hint_indices", ()))
                    or (hi in peer_cand.get("hint_indices", ()))
                )
                if not overlaps_pair:
                    continue
                if _is_derived_mask(h):
                    derived_hits.append(hi)
                    derived_excluded = True
                    all_derived_cams.add(cid)
                    continue
                if not _is_direct_unprompted_mask(h):
                    continue
                h_lbl = _hint_concept_label(h)
                if same_label and h_lbl != subj_label:
                    continue
                direct_hits.append((hi, h, m_hw, hs_cov, hp_cov))
            direct_masks_by_cam[cid] = direct_hits
            derived_masks_by_cam[cid] = derived_hits

        multi_mask_cams = sorted(cid for cid, dm in direct_masks_by_cam.items() if len(dm) >= 2)
        if multi_mask_cams:
            conflicting_cams = list(multi_mask_cams)
        else:
            src_cams: set[str] = set()
            for hi in (*cand.get("hint_indices", ()), *peer_cand.get("hint_indices", ())):
                if 0 <= int(hi) < len(mask_hints):
                    hc = mask_hints[int(hi)]
                    if hc.camera_id in views_by_id and _is_direct_unprompted_mask(hc):
                        src_cams.add(hc.camera_id)
            conflicting_cams = sorted(src_cams) if src_cams else sorted(
                {c for c in (*cand.get("camera_ids", ()), *peer_cand.get("camera_ids", ())) if c in views_by_id}
            )
        all_conflicting_cams.update(conflicting_cams)

        # Check if multiple independent calibrated/synchronized cameras BOTH emitted >= 2 direct masks
        peer_corrob: list[str] = []
        peer_contra: list[str] = []
        if len(multi_mask_cams) >= 2:
            for idx_a in range(len(multi_mask_cams)):
                ca = multi_mask_cams[idx_a]
                va = views_by_id[ca]
                for idx_b in range(idx_a + 1, len(multi_mask_cams)):
                    cb = multi_mask_cams[idx_b]
                    vb = views_by_id[cb]
                    if (
                        _camera_baseline_m(va, vb) >= MIN_INDEPENDENT_BASELINE_M
                        and _views_synchronized_and_calibrated(va, vb)
                    ):
                        if ca not in peer_contra:
                            peer_contra.append(ca)
                        if cb not in peer_contra:
                            peer_contra.append(cb)

        for cid, view in sorted(views_by_id.items()):
            ps = proj_subj_by_cam[cid]
            pp = proj_peer_by_cam[cid]
            dm = direct_masks_by_cam[cid]
            dv = derived_masks_by_cam[cid]
            is_conflict = cid in conflicting_cams

            if is_conflict:
                min_base: float | None = 0.0
                indep_base = False
                synced = str(view.pose_source) == "calibrated_known"
            elif conflicting_cams:
                baselines = [_camera_baseline_m(view, views_by_id[cc]) for cc in conflicting_cams if cc in views_by_id]
                min_base = min(baselines) if baselines else None
                indep_base = bool(min_base is not None and min_base >= MIN_INDEPENDENT_BASELINE_M)
                synced = all(
                    _views_synchronized_and_calibrated(view, views_by_id[cc])
                    for cc in conflicting_cams
                    if cc in views_by_id
                )
            else:
                min_base = None
                indep_base = False
                synced = str(view.pose_source) == "calibrated_known"

            subj_dc_req = max(MIN_DEPTH_CONSISTENT_SAMPLES, int(math.ceil(MIN_DEPTH_CONSISTENT_FRAC * max(1, ps["total"]))))
            peer_dc_req = max(MIN_DEPTH_CONSISTENT_SAMPLES, int(math.ceil(MIN_DEPTH_CONSISTENT_FRAC * max(1, pp["total"]))))
            subj_ok_depth = ps["depth_consistent"] >= subj_dc_req
            peer_ok_depth = pp["depth_consistent"] >= peer_dc_req
            tot_in_fov = ps["in_fov"] + pp["in_fov"]
            tot_dc = ps["depth_consistent"] + pp["depth_consistent"]
            tot_occ = ps["closer_occluded"] + pp["closer_occluded"]
            tot_drop = ps["dropout"] + pp["dropout"]

            if tot_in_fov == 0:
                view_vis = "out_of_fov"
            elif tot_dc >= max(8, int(0.15 * tot_in_fov)) and tot_dc >= tot_occ:
                view_vis = "unoccluded_depth_consistent"
            elif tot_occ > 0 and tot_occ >= tot_drop:
                view_vis = "occluded"
            else:
                view_vis = "depth_dropout"

            single_subj_cov: float | None = None
            single_peer_cov: float | None = None
            if len(dm) == 1:
                single_subj_cov = round(float(dm[0][3]), 4)
                single_peer_cov = round(float(dm[0][4]), 4)

            if is_conflict:
                verdict = "contradicts_distinct_peers" if cid in peer_contra else "source_conflict_camera"
            elif not (indep_base and synced):
                verdict = "uncorroborated_colocated_or_unsynced"
            elif not same_label:
                verdict = "contradicts_distinct_peers" if (subj_label is not None and peer_label is not None) else "uncorroborated_no_direct_mask"
            elif len(dm) >= 2:
                verdict = "contradicts_distinct_peers"
                if cid not in peer_contra:
                    peer_contra.append(cid)
            elif len(dm) == 1:
                if (
                    subj_ok_depth
                    and peer_ok_depth
                    and single_subj_cov is not None
                    and single_peer_cov is not None
                    and single_subj_cov >= MIN_SINGLE_MASK_COVERAGE
                    and single_peer_cov >= MIN_SINGLE_MASK_COVERAGE
                ):
                    verdict = "supports_single_entity"
                    peer_corrob.append(cid)
                elif (
                    subj_ok_depth
                    and peer_ok_depth
                    and single_subj_cov is not None
                    and single_peer_cov is not None
                    and (
                        (single_subj_cov >= 0.70 and single_peer_cov <= MAX_CONTRADICTING_PEER_COVERAGE)
                        or (single_peer_cov >= 0.70 and single_subj_cov <= MAX_CONTRADICTING_PEER_COVERAGE)
                    )
                ):
                    verdict = "contradicts_distinct_peers"
                    if cid not in peer_contra:
                        peer_contra.append(cid)
                else:
                    verdict = "uncorroborated_occluded_or_oof" if view_vis != "unoccluded_depth_consistent" else "uncorroborated_no_direct_mask"
            elif len(dv) > 0:
                verdict = "uncorroborated_derived_only"
            elif view_vis != "unoccluded_depth_consistent":
                verdict = "uncorroborated_occluded_or_oof"
            else:
                verdict = "uncorroborated_no_direct_mask"

            cam_entry = {
                "camera_role": str(view.camera_role),
                "is_conflicting_camera": is_conflict,
                "min_baseline_to_conflicting_m": round(float(min_base), 5) if min_base is not None else None,
                "independent_baseline": indep_base,
                "synchronized_with_conflicting": synced,
                "subject_points_total": ps["total"],
                "subject_in_fov_samples": ps["in_fov"],
                "subject_depth_consistent_samples": ps["depth_consistent"],
                "subject_closer_occluded_samples": ps["closer_occluded"],
                "subject_farther_samples": ps["farther"],
                "peer_points_total": pp["total"],
                "peer_depth_consistent_samples": pp["depth_consistent"],
                "peer_closer_occluded_samples": pp["closer_occluded"],
                "view_visibility": view_vis,
                "direct_same_label_mask_count": len(dm),
                "derived_mask_count": len(dv),
                "single_mask_subject_coverage": single_subj_cov,
                "single_mask_peer_coverage": single_peer_cov,
                "corroboration_verdict": verdict,
            }
            prev_c = cam_support_agg.get(cid)
            if prev_c is None or verdict == "contradicts_distinct_peers":
                cam_support_agg[cid] = cam_entry

        if not same_label and subj_label is not None and peer_label is not None:
            peer_status = "contradicted_distinct_peers"
        elif peer_contra and not peer_corrob:
            peer_status = "contradicted_distinct_peers"
        elif peer_corrob and not peer_contra:
            peer_status = "confirmed_single_entity_independent_view"
        else:
            # Either zero corroborators or conflicting independent views -> fail closed!
            peer_status = "unknown_uncorroborated"

        all_corrob_cams.update(peer_corrob)
        all_contra_cams.update(peer_contra)
        per_peer_out[peer_eid] = {
            "peer_concept_label": peer_label,
            "same_concept_label": same_label,
            "status": peer_status,
            "independent_corroborating_cameras": sorted(peer_corrob),
            "independent_contradicting_cameras": sorted(peer_contra),
        }

    # Aggregate status across all continuity peers (fail-closed: requires EVERY peer confirmed)
    if not per_peer_out:
        overall_status = "unknown_uncorroborated"
    elif all(v["status"] == "confirmed_single_entity_independent_view" for v in per_peer_out.values()):
        overall_status = "confirmed_single_entity_independent_view"
    elif any(v["status"] == "contradicted_distinct_peers" for v in per_peer_out.values()) and not any(
        v["status"] == "confirmed_single_entity_independent_view" for v in per_peer_out.values()
    ):
        overall_status = "contradicted_distinct_peers"
    else:
        overall_status = "unknown_uncorroborated"

    actionable_hint: dict[str, Any] | None = None
    if overall_status != "confirmed_single_entity_independent_view":
        unocc_no_det = sorted(
            cid
            for cid, info in cam_support_agg.items()
            if (not info["is_conflicting_camera"])
            and info["view_visibility"] == "unoccluded_depth_consistent"
            and info["direct_same_label_mask_count"] == 0
        )
        occ_cams = sorted(
            cid
            for cid, info in cam_support_agg.items()
            if (not info["is_conflicting_camera"]) and info["view_visibility"] == "occluded"
        )
        oof_cams = sorted(
            cid
            for cid, info in cam_support_agg.items()
            if (not info["is_conflicting_camera"]) and info["view_visibility"] == "out_of_fov"
        )
        can_reposition, rec_role, rec_cam_id = summarize_camera_repositioning(all_views)
        mid_pts = [np.asarray(cand["obb"].center_xyz_m, dtype=np.float64)]
        for peid in resolved_peers:
            mid_pts.append(np.asarray(visible_meta_by_id[peid]["obb"].center_xyz_m, dtype=np.float64))
        mid = np.mean(np.vstack(mid_pts), axis=0)
        if overall_status == "contradicted_distinct_peers":
            hint_reason = (
                "Independent calibrated view evidence contradicts single-entity identity for continuity peers; "
                "treat peers as distinct physical objects or capture closer inspection."
            )
        elif can_reposition:
            hint_reason = (
                "Continuity peers lack independent calibrated direct-mask confirmation "
                f"(unoccluded_non_detecting={unocc_no_det}, derived_only_excluded={derived_excluded}); "
                "reposition movable camera for an unoccluded viewpoint and run direct instance detection."
            )
        else:
            hint_reason = (
                "Continuity peers lack independent calibrated direct-mask confirmation "
                f"(unoccluded_non_detecting={unocc_no_det}, derived_only_excluded={derived_excluded}); "
                "all active cameras are fixed-mount so active camera repositioning is unavailable."
            )
        actionable_hint = {
            "missing_evidence": ["independent_calibrated_view_direct_mask_confirmation"],
            "unoccluded_non_detecting_cameras": unocc_no_det,
            "occluded_cameras": occ_cams,
            "out_of_fov_cameras": oof_cams,
            "camera_repositioning_supported": bool(can_reposition),
            "recommended_camera_role": rec_role if can_reposition else None,
            "recommended_camera_id": rec_cam_id if can_reposition else None,
            "recommended_viewpoint_xyz_m": (
                [round(float(mid[0]), 4), round(float(mid[1]), 4), round(float(mid[2] + 0.35), 4)]
                if can_reposition
                else None
            ),
            "reason": hint_reason,
        }

    return {
        "status": overall_status,
        "anti_split_mode": str(anti_split_mode),
        "same_concept_label": bool(any_same_label and not any_distinct_label),
        "concept_label": shared_label_all if (any_same_label and not any_distinct_label) else None,
        "subject_id": str(eid),
        "peer_ids": resolved_peers,
        "conflicting_cameras": sorted(all_conflicting_cams),
        "independent_corroborating_cameras": sorted(all_corrob_cams),
        "independent_contradicting_cameras": sorted(all_contra_cams),
        "derived_masks_excluded_from_identity": bool(derived_excluded),
        "derived_mask_cameras": sorted(all_derived_cams),
        "cross_view_depth_support": cam_support_agg,
        "per_peer": per_peer_out,
        "actionable_viewpoint_hint": actionable_hint,
    }


def reclaim_stationary_verified_entities(
    *,
    prev_states: Mapping[str, ObjectState3D],
    fg_all_pts: np.ndarray,
    fg_all_rgb: np.ndarray,
    fg_all_cam: np.ndarray,
    views: Sequence[CalibratedViewAdapter],
    cam_id_list: Sequence[str],
    present_hint_ids: set[str],
    claimed_chunks: Sequence[np.ndarray],
    voxel_size_m: float,
    min_cluster_points: int,
    strict_mask_free: bool = False,
) -> list[dict[str, Any]]:
    """Reclaim live measured points strictly inside stationary verified named prior OBBs.

    Sorted by ascending OBB volume so smaller entities tucked inside/beside appliances claim their
    own interior first. Excludes points claimed by live masks on this tick plus genuinely disjoint
    prior entities, while refusing to let overlapping prior aliases starve each other. Never
    fabricates removed or moved entities (requires live rays + live depth + centroid stability +
    span retention + CIELAB similarity).
    """
    if len(fg_all_pts) < min(int(min_cluster_points), 10):
        return []
    other_excl_r = max(0.010, float(voxel_size_m))
    reclaimed: list[dict[str, Any]] = []
    mask_claimed_tree = (
        cKDTree(np.vstack(list(claimed_chunks)), balanced_tree=False, compact_nodes=False, leafsize=24)
        if claimed_chunks
        else None
    )
    prior_reclaimed_meta: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    ordered_prev = sorted(
        prev_states.items(),
        key=lambda kv: float(np.prod(np.maximum(kv[1].obb.extents_array(), 0.005))),
    )
    for peid, prev_st in ordered_prev:
        if peid in present_hint_ids or _is_anonymous_entity_id(str(peid)):
            continue
        if prev_st.visibility != "verified" or bool(prev_st.metrics.get("is_concave_container", False)):
            continue
        p_ext = prev_st.obb.extents_array()
        p_max_ext = float(np.max(p_ext))
        if p_max_ext > 0.45 or p_max_ext < 0.02:
            continue
        ray_vis, _ = _evaluate_obb_ray_visibility(prev_st.obb, views)
        if ray_vis in ("observed_free", "out_of_fov"):
            continue
        p_c, p_R, p_h = prev_st.obb.center_array(), prev_st.obb.rotation_matrix(), 0.5 * p_ext
        hw_aabb = np.abs(p_R) @ p_h
        in_aabb = np.all(
            (fg_all_pts >= (p_c - hw_aabb)[None, :]) & (fg_all_pts <= (p_c + hw_aabb)[None, :]),
            axis=1,
        )
        if not np.any(in_aabb):
            continue
        cand_idx = np.nonzero(in_aabb)[0]
        cand_idx = cand_idx[_box_sdf_points(fg_all_pts[cand_idx], p_c, p_R, p_h) <= 1e-6]
        if len(cand_idx) < max(int(min_cluster_points), 20):
            continue
        if mask_claimed_tree is not None:
            d_cl, _ = mask_claimed_tree.query(fg_all_pts[cand_idx], k=1, distance_upper_bound=other_excl_r)
            cand_idx = cand_idx[~np.isfinite(d_cl)]
        # Exclude only genuinely distinct (non-co-located) previously reclaimed smaller entities
        disjoint_chunks: list[np.ndarray] = []
        for oc, oR, oh, opts in prior_reclaimed_meta:
            o_vol = float(np.prod(np.maximum(2.0 * oh, 0.005)))
            p_vol = float(np.prod(np.maximum(p_ext, 0.005)))
            same_obj_alias = float(np.linalg.norm(oc - p_c)) <= 0.045 and 0.50 <= (o_vol / max(p_vol, 1e-9)) <= 2.0
            if not same_obj_alias:
                disjoint_chunks.append(opts)
        if disjoint_chunks and len(cand_idx) > 0:
            dj_tree = cKDTree(np.vstack(disjoint_chunks), balanced_tree=False, compact_nodes=False, leafsize=24)
            d_dj, _ = dj_tree.query(fg_all_pts[cand_idx], k=1, distance_upper_bound=other_excl_r)
            cand_idx = cand_idx[~np.isfinite(d_dj)]
        prev_pts_n = int(prev_st.metrics.get("point_count") or 0)
        min_live_n = max(int(min_cluster_points), 20, min(int(0.25 * prev_pts_n), 300))
        if len(cand_idx) < min_live_n:
            continue
        live_pts, live_rgb = fg_all_pts[cand_idx], fg_all_rgb[cand_idx]
        max_ctr_d = min(0.025, 0.25 * p_max_ext) if strict_mask_free else max(0.040, 0.35 * p_max_ext)
        min_span_r = 0.50 if strict_mask_free else 0.40
        min_lab_s = 0.50 if strict_mask_free else 0.45
        if float(np.linalg.norm(live_pts.mean(axis=0) - p_c)) > max_ctr_d:
            continue
        if float(np.max(live_pts.max(axis=0) - live_pts.min(axis=0))) < min_span_r * p_max_ext:
            continue
        c_mean_lab, c_lab_hist = _fast_lab_signature(live_rgb)
        if _lab_similarity(c_mean_lab, c_lab_hist, prev_st.mean_lab, prev_st.lab_hist) < min_lab_s:
            continue
        if len(cand_idx) > 2500:
            sel = np.linspace(0, len(cand_idx) - 1, 2500, dtype=np.intp)
            cand_idx = cand_idx[sel]
            live_pts, live_rgb = fg_all_pts[cand_idx], fg_all_rgb[cand_idx]
        live_cams = tuple(dict.fromkeys(cam_id_list[int(c)] for c in np.unique(fg_all_cam[cand_idx])))
        reclaimed.append(
            {
                "pts_w": live_pts,
                "rgb_u8": live_rgb,
                "camera_ids": live_cams,
                "entity_id_hint": str(peid),
                "concept_labels": (prev_st.concept_label,) if prev_st.concept_label else (),
                "hint_indices": (),
                "provenance": ("prior_obb_live_depth_continuity",),
                "cavity": {},
            }
        )
        present_hint_ids.add(str(peid))
        prior_reclaimed_meta.append((p_c, p_R, p_h, live_pts))
    return reclaimed


def reclaim_prior_surface_for_masked_clusters(
    raw_clusters: Sequence[dict[str, Any]],
    *,
    prev_states: Mapping[str, ObjectState3D],
    prev_entity_surface_points: Mapping[str, np.ndarray] | None,
    fg_all_pts: np.ndarray,
    fg_all_rgb: np.ndarray,
    fg_all_cam: np.ndarray,
    cam_id_list: Sequence[str],
    voxel_size_m: float,
) -> set[str]:
    """Reclaim live unmasked surface points of stationary named entities under close-up / robot occlusion.

    When exact ``prev_entity_surface_points`` are available from the prior snapshot, reclaims ONLY
    live foreground points within ``max(0.012, 1.5 * voxel_size_m)`` of that entity's exact prior
    measured surface (zero OBB carving — works on concave vessels and protruding handles without
    ever swallowing a newly placed foreign obstacle inside the entity's OBB interior). Falls back
    to strict zero-pad prior-OBB reclaim for non-concave entities when prior surface clouds are absent.
    """
    present_hint_ids: set[str] = set()
    if not raw_clusters or not prev_states or len(fg_all_pts) < 4:
        return present_hint_ids

    p_stat_pad = max(0.014, float(voxel_size_m) + 0.006)
    other_excl_r = max(0.010, float(voxel_size_m))
    surf_tol = max(0.012, 1.5 * float(voxel_size_m))

    for rc_idx, rc in enumerate(raw_clusters):
        cur_pts = rc["pts_w"]
        if len(cur_pts) < 4:
            continue
        hint_id = rc.get("entity_id_hint")
        prev_key: str | None = None
        if hint_id and not _is_anonymous_entity_id(str(hint_id)):
            hk = str(hint_id).strip()
            present_hint_ids.add(hk)
            if hk in prev_states:
                prev_key = hk
        if prev_key is None:
            # Match stationary named prior state by spatial consistency + optional concept label
            rc_lbl = _normalize_label(rc.get("concept_label"))
            c_ctr = cur_pts.mean(axis=0)
            best_matches: list[str] = []
            for peid, pst in prev_states.items():
                if _is_anonymous_entity_id(str(peid)) or pst.visibility not in ("verified", "partial"):
                    continue
                if rc_lbl is not None and pst.concept_label is not None and _normalize_label(pst.concept_label) != rc_lbl:
                    continue
                p_ext_m = pst.obb.extents_array()
                if float(np.max(p_ext_m)) > 0.45:
                    continue
                p_c_m, p_R_m, p_h_m = pst.obb.center_array(), pst.obb.rotation_matrix(), 0.5 * p_ext_m
                if float(np.linalg.norm(c_ctr[:2] - p_c_m[:2])) > min(0.035, 0.30 * float(np.max(p_ext_m))):
                    continue
                if float(np.mean(_box_sdf_points(cur_pts, p_c_m, p_R_m, p_h_m + p_stat_pad) <= 1e-6)) >= 0.72:
                    best_matches.append(str(peid))
            if len(best_matches) == 1:
                prev_key = best_matches[0]
                present_hint_ids.add(prev_key)
        if prev_key is None:
            continue

        prev_st = prev_states.get(prev_key)
        if prev_st is None or prev_st.visibility not in ("verified", "partial"):
            continue
        p_ext = prev_st.obb.extents_array()
        p_max_ext = float(np.max(p_ext))
        if p_max_ext > 0.45 or p_max_ext < 0.02:
            continue
        p_c = prev_st.obb.center_array()
        p_R = prev_st.obb.rotation_matrix()
        p_h = 0.5 * p_ext

        # Stationarity gate (allows mild single-axis noise/growth while blocking moved objects)
        in_3d_frac = float(np.mean(_box_sdf_points(cur_pts, p_c, p_R, p_h + p_stat_pad) <= 1e-6))
        loc_cur = (cur_pts - p_c) @ p_R
        in_xy_frac = float(
            np.mean((np.abs(loc_cur[:, 0]) <= (p_h[0] + p_stat_pad)) & (np.abs(loc_cur[:, 1]) <= (p_h[1] + p_stat_pad)))
        )
        xy_shift = float(math.hypot(float(cur_pts[:, 0].mean()) - float(p_c[0]), float(cur_pts[:, 1].mean()) - float(p_c[1])))
        stationary_ok = (in_3d_frac >= 0.72) or (in_xy_frac >= 0.85 and xy_shift <= min(0.025, 0.22 * p_max_ext))
        if not stationary_ok:
            continue

        prev_surf = None
        if prev_entity_surface_points is not None:
            raw_ps = prev_entity_surface_points.get(prev_key)
            if raw_ps is not None:
                arr_ps = np.asarray(raw_ps, dtype=np.float64).reshape(-1, 3)
                if len(arr_ps) >= 6:
                    prev_surf = arr_ps

        if prev_surf is not None:
            # Exact prior measured surface reclaim (zero OBB carving; safe even on concave containers!)
            ps_lo = prev_surf.min(axis=0) - surf_tol
            ps_hi = prev_surf.max(axis=0) + surf_tol
            in_aabb = np.all((fg_all_pts >= ps_lo[None, :]) & (fg_all_pts <= ps_hi[None, :]), axis=1)
            if not np.any(in_aabb):
                continue
            cand_idx = np.nonzero(in_aabb)[0]
            prev_tree = cKDTree(prev_surf, balanced_tree=False, compact_nodes=False, leafsize=24)
            d_prev, _ = prev_tree.query(fg_all_pts[cand_idx], k=1, distance_upper_bound=surf_tol)
            on_prev_surf = np.isfinite(d_prev)
            if int(np.sum(on_prev_surf)) < 4:
                continue
            cand_idx = cand_idx[on_prev_surf]
        else:
            # Legacy strict zero-pad OBB fallback for direct callers without prior surface clouds
            if bool(prev_st.metrics.get("is_concave_container", False)) or bool(
                rc.get("cavity", {}).get("is_concave_container", False)
            ):
                continue
            hw_aabb = np.abs(p_R) @ p_h
            in_aabb = np.all(
                (fg_all_pts >= (p_c - hw_aabb)[None, :]) & (fg_all_pts <= (p_c + hw_aabb)[None, :]),
                axis=1,
            )
            if not np.any(in_aabb):
                continue
            cand_idx = np.nonzero(in_aabb)[0]
            in_strict = _box_sdf_points(fg_all_pts[cand_idx], p_c, p_R, p_h) <= 1e-6
            if int(np.sum(in_strict)) < 4:
                continue
            cand_idx = cand_idx[in_strict]

        cand_pts = fg_all_pts[cand_idx]
        cur_tree = cKDTree(cur_pts, balanced_tree=False, compact_nodes=False, leafsize=24)
        d_self, _ = cur_tree.query(cand_pts, k=1, distance_upper_bound=0.005)
        novel = ~np.isfinite(d_self)
        if int(np.sum(novel)) < 4:
            continue
        cand_idx = cand_idx[novel]
        cand_pts = fg_all_pts[cand_idx]
        other_chunks = [
            raw_clusters[oi]["pts_w"]
            for oi in range(len(raw_clusters))
            if oi != rc_idx and len(raw_clusters[oi]["pts_w"]) >= 4
        ]
        if other_chunks:
            other_tree = cKDTree(np.vstack(other_chunks), balanced_tree=False, compact_nodes=False, leafsize=24)
            d_oth, _ = other_tree.query(cand_pts, k=1, distance_upper_bound=other_excl_r)
            cand_idx = cand_idx[~np.isfinite(d_oth)]
        if len(cand_idx) < 4:
            continue
        if len(cand_idx) > 1500:
            cand_idx = cand_idx[np.linspace(0, len(cand_idx) - 1, 1500, dtype=np.intp)]
        rc["pts_w"] = np.vstack([cur_pts, fg_all_pts[cand_idx]])
        rc["rgb_u8"] = np.vstack([rc["rgb_u8"], fg_all_rgb[cand_idx]])
        rc["camera_ids"] = tuple(
            dict.fromkeys([*rc["camera_ids"], *(cam_id_list[int(c)] for c in np.unique(fg_all_cam[cand_idx]))])
        )
        if "prior_obb_live_depth_reclaim" not in rc["provenance"]:
            rc["provenance"] = tuple(rc["provenance"]) + ("prior_obb_live_depth_reclaim",)
    return present_hint_ids


def maybe_preserve_robot_occluded_obb(
    cand: dict[str, Any],
    *,
    eid: str,
    prev_states: Mapping[str, ObjectState3D] | None,
    rcap_removed_pts: np.ndarray,
) -> bool:
    """Preserve a stationary verified entity's prior OBB when robot-capsule occlusion shrinks any axis.

    Evaluates per-axis directional shrinkage in ``prev_st.obb``'s local frame (not just total scalar
    volume), so robot occlusion shaving a handle on X while Z grows slightly still preserves the
    unoccluded extent without ratcheting inward or fabricating moved objects.
    """
    if (
        not prev_states
        or len(rcap_removed_pts) < 4
        or eid not in prev_states
        or _is_anonymous_entity_id(eid)
    ):
        return False
    prev_st = prev_states[eid]
    if prev_st.visibility != "verified":
        return False
    p_ext = prev_st.obb.extents_array()
    p_max_ext = float(np.max(p_ext))
    if not (0.02 <= p_max_ext <= 0.45):
        return False
    c_pts = cand["pts_w"]
    if len(c_pts) < 6:
        return False

    p_c = prev_st.obb.center_array()
    p_R = prev_st.obb.rotation_matrix()
    p_h = 0.5 * p_ext
    near_r_mask = _box_sdf_points(rcap_removed_pts, p_c, p_R, p_h + 0.010) <= 1e-6
    if int(np.count_nonzero(near_r_mask)) < 4:
        return False

    loc_c = (c_pts - p_c) @ p_R
    loc_r = (rcap_removed_pts[near_r_mask] - p_c) @ p_R

    # Stationarity check: body remains anchored in prev_st.obb (losing a protruding side handle shifts
    # visible point mean away from the occluded side while unoccluded faces stay pinned in prev_st.obb!)
    c_mean = c_pts.mean(axis=0)
    xy_shift = float(math.hypot(float(c_mean[0] - p_c[0]), float(c_mean[1] - p_c[1])))
    d3_shift = float(np.linalg.norm(c_mean - p_c))
    in_3d = float(np.mean(_box_sdf_points(c_pts, p_c, p_R, p_h + 0.014) <= 1e-6))
    in_xy = float(
        np.mean((np.abs(loc_c[:, 0]) <= (p_h[0] + 0.014)) & (np.abs(loc_c[:, 1]) <= (p_h[1] + 0.014)))
    )
    z_ok = float(np.min(loc_c[:, 2])) >= (-float(p_h[2]) - 0.018) and float(np.max(loc_c[:, 2])) <= (float(p_h[2]) + 0.045)
    if xy_shift > min(0.040, 0.30 * p_max_ext) or d3_shift > min(0.055, 0.35 * p_max_ext):
        return False
    if not (in_3d >= 0.78 or (in_xy >= 0.88 and z_ok)):
        return False

    # Directional per-axis shrinkage check (fixes cases where X shrinks under handle occlusion while Z grows)
    c_vol = float(np.prod(np.maximum(cand["obb"].extents_array(), 0.005)))
    p_vol = float(np.prod(np.maximum(p_ext, 0.005)))
    vol_shrank = c_vol < p_vol * 0.995
    axis_shrank = False
    for a in range(3):
        c_lo = float(np.min(loc_c[:, a]))
        c_hi = float(np.max(loc_c[:, a]))
        span_c = c_hi - c_lo
        span_p = 2.0 * float(p_h[a])
        if span_c < span_p - 0.004:
            lo_rec = (c_lo > -float(p_h[a]) + 0.004) and bool(np.any(loc_r[:, a] <= c_lo + 0.018))
            hi_rec = (c_hi < float(p_h[a]) - 0.004) and bool(np.any(loc_r[:, a] >= c_hi - 0.018))
            if lo_rec or hi_rec:
                axis_shrank = True
                break
    if not (axis_shrank or (vol_shrank and not bool(prev_st.metrics.get("is_concave_container", False)))):
        return False

    cand["obb"] = prev_st.obb
    if "robot_occlusion_obb_preserved" not in cand["provenance"]:
        cand["provenance"] = tuple(cand["provenance"]) + ("robot_occlusion_obb_preserved",)
    return True
