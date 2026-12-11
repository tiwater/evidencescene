"""Thin AffordanceAnalyzer façade composing catalog priors, articulation tracking, and 6-DoF grasp synthesis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import ndimage

from evidencescene.affordance.articulation import ArticulationMixin
from evidencescene.affordance.articulation_query import run_unified_articulation_query
from evidencescene.affordance.grasp_pipeline import run_entity_affordance_query
from evidencescene.affordance.parts import detect_hollow_rim_geometry
from evidencescene.affordance.specs import (
    ObjectAffordanceSpec,
    ObjectKnowledgeRegistry,
    check_prior_consistency,
)
from evidencescene.affordance.types import (
    PartContactSamples,
    AffordanceQueryVerdict,
    PriorConsistentCandidate3D,
)
from evidencescene.spatial_relations import (
    ActiveEntitiesProjection,
    CalibratedCameraObservation,
    RegionClearanceVerdict,
    ReobservationHint,
    SpatialRelationEvaluator,
    WorkspaceRegion3D,
    estimate_support_plane_z,
    reconstruct_entity_geometry_from_rgbd,
)
from evidencescene.spatial_state import SceneCursor


class AffordanceAnalyzer(ArticulationMixin):
    """Evidence-grounded 3D affordance, sub-region, and articulation query layer over SpatialRelationEvaluator."""

    def __init__(
        self,
        evaluator: SpatialRelationEvaluator,
        *,
        registry: ObjectKnowledgeRegistry | None = None,
        part_observer=None,
    ) -> None:
        self.part_observer = part_observer
        self.evaluator = evaluator
        self.registry = registry if registry is not None else ObjectKnowledgeRegistry()
        self._local_prismatic_baselines: dict[str, tuple[tuple[float, float, float], tuple[float, float], int, str]] = {}
        self._local_revolute_baselines: dict[
            str,
            tuple[
                tuple[float, float, float],  # hinge_xyz_m
                tuple[float, float, float],  # baseline_panel_xyz_m
                str,  # axis ("z" | "horizontal")
                int,  # epoch
                str,  # baseline_state ("closed" | "open")
                tuple[float, float] | None,  # outward door_front_xy (when disambiguated)
            ],
        ] = {}

    @property
    def _prismatic_baselines(self) -> Mapping[str, Any]:
        store = getattr(self.evaluator, "store", None)
        if store is not None and hasattr(store, "prismatic_baselines"):
            return store.prismatic_baselines
        return self._local_prismatic_baselines

    @property
    def _revolute_baselines(self) -> Mapping[str, Any]:
        store = getattr(self.evaluator, "store", None)
        if store is not None and hasattr(store, "revolute_baselines"):
            return store.revolute_baselines
        return self._local_revolute_baselines

    def query_articulation(
        self,
        fixture_id: str,
        *,
        kind: str = "auto",
        hinge_xyz_m: Sequence[float] | None = None,
        axis_xyz: Sequence[float] | None = None,
        before_cursor: SceneCursor | None = None,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        closed_threshold_rad: float = 0.14,
        open_threshold_rad: float = 0.45,
        max_opening_angle_rad: float = 2.4,
        closed_threshold_m: float = 0.025,
        open_threshold_m: float = 0.080,
        max_travel_m: float = 0.45,
        camera_ids: Sequence[str] | None = None,
        publish_anchors: bool = False,
        reanchor_hinge_xyz_m: Sequence[float] | None = None,
        reanchor_panel_xyz_m: Sequence[float] | None = None,
        reanchor_panel_pixel_uv: tuple[int, int] | None = None,
        reanchor_camera_id: str | None = None,
        reanchor_closed_panel_normal_xyz: Sequence[float] | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        """Unified read-only articulation query supporting both registered fixtures and stateless 3D measurement."""
        return run_unified_articulation_query(
            self,
            fixture_id,
            kind=kind,
            hinge_xyz_m=hinge_xyz_m,
            axis_xyz=axis_xyz,
            before_cursor=before_cursor,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            closed_threshold_rad=closed_threshold_rad,
            open_threshold_rad=open_threshold_rad,
            max_opening_angle_rad=max_opening_angle_rad,
            closed_threshold_m=closed_threshold_m,
            open_threshold_m=open_threshold_m,
            max_travel_m=max_travel_m,
            camera_ids=camera_ids,
            publish_anchors=publish_anchors,
            reanchor_hinge_xyz_m=reanchor_hinge_xyz_m,
            reanchor_panel_xyz_m=reanchor_panel_xyz_m,
            reanchor_panel_pixel_uv=reanchor_panel_pixel_uv,
            reanchor_camera_id=reanchor_camera_id,
            reanchor_closed_panel_normal_xyz=reanchor_closed_panel_normal_xyz,
            robot_link_capsules_world=robot_link_capsules_world,
        )

    def register_prior(self, spec: ObjectAffordanceSpec) -> None:
        """Register or override an ObjectAffordanceSpec at runtime."""
        self.registry.register(spec)

    def register_prior_from_dict(self, payload: Mapping[str, Any]) -> ObjectAffordanceSpec:
        """Register an open-vocabulary ObjectAffordanceSpec from a JSON/dict payload."""
        return self.registry.register_from_dict(payload)

    def resolve_directional_subregion(
        self,
        region_id: str,
        direction: str,
        *,
        observer_camera_id: str | None = None,
        cursor: SceneCursor | None = None,
        register: bool = True,
    ) -> WorkspaceRegion3D | None:
        """Partition a registered 3D region into a canonical directional sub-region.

        ``direction`` is one of ``"front" | "back" | "left" | "right" | "center"``
        defined in the horizontal plane relative to the observer camera looking toward
        the region center (``forward = normalize(region_xy - cam_xy)``, ``right = forward x +Z``).
        """
        if direction not in ("front", "back", "left", "right", "center"):
            raise ValueError("direction must be 'front', 'back', 'left', 'right', or 'center'")
        rec = self.evaluator._resolve_record(cursor)
        if rec is None:
            return None
        base = self.evaluator.region(region_id, snapshot=rec.snapshot)
        if base is None:
            return None
        in_x0, in_x1, in_y0, in_y1 = base.interior_bounds_xy_m
        cx, cy = base.center_xy_m
        if direction == "center":
            return base

        cam_id = observer_camera_id if (observer_camera_id and observer_camera_id in rec.views) else self.evaluator._select_primary_camera(rec)
        cam_pos = np.asarray(rec.views[cam_id].camera_position_m[:2], dtype=np.float64)
        fwd = np.asarray([cx, cy], dtype=np.float64) - cam_pos
        norm = float(np.linalg.norm(fwd))
        fwd = fwd / norm if norm > 1e-6 else np.array([-1.0, 0.0], dtype=np.float64)
        # In world XY with +Z up: right = (fwd_y, -fwd_x)
        right = np.array([fwd[1], -fwd[0]], dtype=np.float64)

        # Snap to dominant cardinal axis of the region's bounding box for clean rectangular sub-bounds
        vec = {"back": fwd, "front": -fwd, "right": right, "left": -right}[direction]
        sub_x0, sub_x1, sub_y0, sub_y1 = in_x0, in_x1, in_y0, in_y1
        if abs(vec[0]) >= abs(vec[1]):
            if vec[0] >= 0:
                sub_x0 = cx
            else:
                sub_x1 = cx
        else:
            if vec[1] >= 0:
                sub_y0 = cy
            else:
                sub_y1 = cy
        sub_cx, sub_cy = 0.5 * (sub_x0 + sub_x1), 0.5 * (sub_y0 + sub_y1)
        sub_id = f"{region_id}:{direction}"
        sub = WorkspaceRegion3D(
            region_id=sub_id,
            mode=base.mode,
            support_plane_z_m=base.support_plane_z_m,
            floor_z_m=base.floor_z_m,
            rim_z_m=base.rim_z_m,
            outer_bounds_xy_m=(sub_x0 - 0.015, sub_x1 + 0.015, sub_y0 - 0.015, sub_y1 + 0.015),
            interior_bounds_xy_m=(sub_x0, sub_x1, sub_y0, sub_y1),
            center_xy_m=(sub_cx, sub_cy),
            source_observation=base.source_observation,
        )
        if register:
            self.evaluator.register_region(sub, cursor=rec.cursor)
        return sub

    def find_free_space_in_subregion(
        self,
        region_id: str,
        direction: str,
        *,
        observer_camera_id: str | None = None,
        cursor: SceneCursor | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        min_clearance_m: float = 0.015,
        require_post_baseline: bool = False,
        register: bool = False,
    ) -> RegionClearanceVerdict:
        """Find certified free placement clearance inside a named directional sub-compartment."""
        sub = self.resolve_directional_subregion(
            region_id,
            direction,
            observer_camera_id=observer_camera_id,
            cursor=cursor,
            register=register,
        )
        if sub is None:
            cur = self.evaluator.store.snapshot().cursor
            return RegionClearanceVerdict(
                ok=False,
                decision="unavailable",
                region_id=f"{region_id}:{direction}",
                point_xyz_m=None,
                certifying_camera_id=None,
                pixel_uv=None,
                clearance_m=None,
                scene_cursor=cur,
                supporting_observations=(),
                decision_ns=decision_ns,
                decision_clock_id=decision_clock_id,
                freshness_status="unknown",
                reason="parent_region_not_initialized",
                missing_evidence=(f"region_geometry:{region_id}",),
            )
        return self.evaluator.find_free_space_in_region(
            sub.region_id,
            cursor=cursor,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            min_clearance_m=min_clearance_m,
            require_post_baseline=require_post_baseline,
            region_override=sub,
        )


    def query_entity_affordances(
        self,
        entity_id: str,
        *,
        contact_mode: str = "auto",
        max_tilt_rad: float | None = None,
        keep_upright: bool = False,
        prior_label_or_spec_id: str | None = None,
        prior_spec: ObjectAffordanceSpec | None = None,
        enforce_prior_consistency: bool = True,
        avoid_parts: Sequence[str] = (),
        part_regions_3d: Mapping[str, Any] | None = None,
        external_part_scores: Mapping[str, float] | None = None,
        cursor: SceneCursor | None = None,
        seed_world_xyz_m: tuple[float, float, float] | None = None,
        decision_ns: int | None = None,
        decision_clock_id: str | None = None,
        maximum_age_ns: int | None = None,
        max_jaw_width_m: float | None = None,
        finger_thickness_m: float = 0.015,
        min_grasp_depth_m: float = 0.012,
        min_support_clearance_m: float = 0.018,
        approach_height_m: float = 0.085,
        publish_anchors: bool = True,
        check_neighbor_clearance: bool = True,
        clearance_field: Any | None = None,
        clearance_field_version: int | None = None,
        robot_link_capsules_world: Sequence[Any] | None = None,
        entity_mask_by_camera: Mapping[str, np.ndarray] | None = None,
        entity_obb: Any | None = None,
        support_plane_z_m: float | None = None,
        use_merged_region_memory: bool = True,
        parallax_correction: bool = True,
        base_xy_m: Sequence[float] | None = None,
        r_vertical_max_m: float | None = None,
        preferred_reach_range_m: Sequence[float] | None = None,
        max_approach_tilt_rad: float = 0.0,
        open_jaw_span_m: float | None = None,
        finger_pad_length_m: float = 0.045,
        wrist_to_tcp_m: float = 0.125,
        push_target_xy_m: Sequence[float] | None = None,
        tool_capsules_local: Sequence[Any] | None = None,
        part_contact_samples: PartContactSamples | None = None,
        surface_owner: tuple[str, str] | None = None,
    ) -> AffordanceQueryVerdict:
        """Synthesize and safety-certify 3D affordance proposals for ``entity_id``."""
        return run_entity_affordance_query(
            self,
            entity_id,
            contact_mode=contact_mode,
            max_tilt_rad=max_tilt_rad,
            keep_upright=keep_upright,
            prior_label_or_spec_id=prior_label_or_spec_id,
            prior_spec=prior_spec,
            enforce_prior_consistency=enforce_prior_consistency,
            avoid_parts=avoid_parts,
            part_regions_3d=part_regions_3d,
            external_part_scores=external_part_scores,
            cursor=cursor,
            seed_world_xyz_m=seed_world_xyz_m,
            decision_ns=decision_ns,
            decision_clock_id=decision_clock_id,
            maximum_age_ns=maximum_age_ns,
            max_jaw_width_m=max_jaw_width_m,
            finger_thickness_m=finger_thickness_m,
            min_grasp_depth_m=min_grasp_depth_m,
            min_support_clearance_m=min_support_clearance_m,
            approach_height_m=approach_height_m,
            publish_anchors=publish_anchors,
            check_neighbor_clearance=check_neighbor_clearance,
            clearance_field=clearance_field,
            clearance_field_version=clearance_field_version,
            robot_link_capsules_world=robot_link_capsules_world,
            entity_mask_by_camera=entity_mask_by_camera,
            entity_obb=entity_obb,
            support_plane_z_m=support_plane_z_m,
            use_merged_region_memory=use_merged_region_memory,
            parallax_correction=parallax_correction,
            base_xy_m=base_xy_m,
            r_vertical_max_m=r_vertical_max_m,
            preferred_reach_range_m=preferred_reach_range_m,
            max_approach_tilt_rad=max_approach_tilt_rad,
            open_jaw_span_m=open_jaw_span_m,
            finger_pad_length_m=finger_pad_length_m,
            wrist_to_tcp_m=wrist_to_tcp_m,
            push_target_xy_m=push_target_xy_m,
            tool_capsules_local=tool_capsules_local,
            part_contact_samples=part_contact_samples,
            surface_owner=surface_owner,
        )

    def discover_prior_consistent_candidates(
        self,
        prior_label_or_spec_id: str | None = None,
        *,
        prior_spec: ObjectAffordanceSpec | None = None,
        exclude_xy_m: Sequence[tuple[float, float]] = (),
        exclude_radius_m: float = 0.065,
        exclude_registered_regions: bool = True,
        cursor: SceneCursor | None = None,
        pitch_m: float = 0.004,
        min_height_m: float = 0.020,
        max_candidates: int = 8,
        robot_link_capsules_world: Sequence[Any] | None = None,
    ) -> list[PriorConsistentCandidate3D]:
        """Segment tabletop 3D foreground clusters and return those physically consistent with a prior.

        Purely geometric and oracle-free: enables upstream orchestrators to
        run evidence-guided visual re-verification or closed-loop recovery when an initial
        VLM grounding triggers a ``prior_consistency.status == "conflict"``.
        """
        rec = self.evaluator._resolve_record(cursor)
        spec = prior_spec if prior_spec is not None else self.registry.resolve(prior_label_or_spec_id)
        if rec is None or spec is None or not rec.views:
            return []

        from evidencescene.affordance.articulation import _mask_points_in_capsules_local

        active_cams = list(rec.views.keys())
        self.evaluator._verify_registered_depths(rec, active_cams)
        primary_cam = self.evaluator._select_primary_camera(rec)
        primary_view = rec.views[primary_cam]
        eff_robot_caps = self.evaluator._resolve_effective_robot_capsules(robot_link_capsules_world)

        first_region = next(iter(rec.snapshot.regions.values()), None)
        if first_region is not None:
            support_z = float(first_region.support_plane_z_m)
        else:
            sup_chunks: list[np.ndarray] = []
            for vw in rec.views.values():
                val_s = vw.effective_valid_mask()
                if val_s.any():
                    pts_s = vw.depth_to_world()[val_s]
                    if eff_robot_caps and len(pts_s) > 0:
                        pts_s = pts_s[~_mask_points_in_capsules_local(pts_s, eff_robot_caps, pad_m=0.020)]
                    if len(pts_s) > 0:
                        sup_chunks.append(pts_s)
            if not sup_chunks:
                return []
            support_z = estimate_support_plane_z(
                np.vstack(sup_chunks),
                workspace_xy=self.evaluator._workspace_bounds_xy_m,
                open_backdrop=any(bool(getattr(vw, "far_plane_is_free_space", False)) for vw in rec.views.values()),
            )

        x0, x1, y0, y1 = self.evaluator._workspace_bounds_xy_m
        nx = max(16, int(np.ceil((x1 - x0) / pitch_m)))
        ny = max(16, int(np.ceil((y1 - y0) / pitch_m)))
        zmax = np.full((nx, ny), -np.inf, dtype=np.float64)
        obs = np.zeros((nx, ny), dtype=bool)
        for view in rec.views.values():
            pw = view.depth_to_world()
            val = view.effective_valid_mask()
            if not val.any():
                continue
            pts = pw[val]
            if eff_robot_caps and len(pts) > 0:
                pts = pts[~_mask_points_in_capsules_local(pts, eff_robot_caps, pad_m=0.020)]
                if len(pts) == 0:
                    continue
            in_ws = (
                (pts[:, 0] >= x0)
                & (pts[:, 0] < x1)
                & (pts[:, 1] >= y0)
                & (pts[:, 1] < y1)
                & (pts[:, 2] >= support_z - 0.02)
                & (pts[:, 2] <= support_z + 0.30)
            )
            pts = pts[in_ws]
            if len(pts) == 0:
                continue
            ix = np.clip(((pts[:, 0] - x0) / pitch_m).astype(np.int32), 0, nx - 1)
            iy = np.clip(((pts[:, 1] - y0) / pitch_m).astype(np.int32), 0, ny - 1)
            np.maximum.at(zmax, (ix, iy), pts[:, 2])
            obs[ix, iy] = True

        fg = obs & (zmax > support_z + min_height_m)
        if exclude_registered_regions:
            gx_grid = x0 + (np.arange(nx) + 0.5) * pitch_m
            gy_grid = y0 + (np.arange(ny) + 0.5) * pitch_m
            GX, GY = np.meshgrid(gx_grid, gy_grid, indexing="ij")
            for reg in rec.snapshot.regions.values():
                if ":" in reg.region_id:
                    continue
                rx0, rx1, ry0, ry1 = reg.outer_bounds_xy_m
                fg &= ~((GX >= rx0 - 0.015) & (GX <= rx1 + 0.015) & (GY >= ry0 - 0.015) & (GY <= ry1 + 0.015))

        if not fg.any():
            return []

        # Morphological closing slightly bridges sparse depth pixels without merging distinct objects
        grouped = ndimage.binary_dilation(fg, iterations=1)
        labels, n_comp = ndimage.label(grouped)
        candidates: list[PriorConsistentCandidate3D] = []
        mobile_cam = self.evaluator._select_mobile_camera_id(rec)

        for cid in range(1, n_comp + 1):
            comp_mask = (labels == cid) & fg
            if int(comp_mask.sum()) < 14:
                continue
            ixs, iys = np.where(comp_mask)
            cx = float(np.median(x0 + (ixs + 0.5) * pitch_m))
            cy = float(np.median(y0 + (iys + 0.5) * pitch_m))
            cz = float(np.percentile(zmax[ixs, iys], 85))
            if any(float(np.hypot(cx - ex, cy - ey)) < exclude_radius_m for ex, ey in exclude_xy_m):
                continue

            geom, (lzmax, _, lmask, lgx0, lgy0) = reconstruct_entity_geometry_from_rgbd(
                list(rec.views.values()),
                entity_id=f"cand_{cid}",
                seed_world_xyz_m=(cx, cy, cz),
                support_plane_z_m=support_z,
                search_radius_m=0.13,
                pitch_m=0.003,
            )
            if geom is None:
                continue
            hollow = detect_hollow_rim_geometry(
                lzmax, lmask, gx0=lgx0, gy0=lgy0, pitch_m=0.003, support_plane_z_m=support_z
            )
            p_verdict = check_prior_consistency(geom, spec, hollow_rim=hollow)
            if p_verdict.status != "consistent":
                continue

            # Score by closeness to the midpoint of the prior's expected height & footprint ranges
            err = 0.0
            if spec.height_range_m is not None:
                h_mid = 0.5 * (spec.height_range_m[0] + spec.height_range_m[1])
                h_half = max(0.015, 0.5 * (spec.height_range_m[1] - spec.height_range_m[0]))
                err += abs(geom.height_m - h_mid) / h_half
            if spec.minor_width_range_m is not None:
                w_mid = 0.5 * (spec.minor_width_range_m[0] + spec.minor_width_range_m[1])
                w_half = max(0.015, 0.5 * (spec.minor_width_range_m[1] - spec.minor_width_range_m[0]))
                err += abs(geom.minor_width_m - w_mid) / w_half
            if spec.major_length_range_m is not None:
                l_mid = 0.5 * (spec.major_length_range_m[0] + spec.major_length_range_m[1])
                l_half = max(0.015, 0.5 * (spec.major_length_range_m[1] - spec.major_length_range_m[0]))
                err += abs(geom.major_length_m - l_mid) / l_half
            score = float(1.0 / (1.0 + err))

            # Pick an actual observed foreground pixel on the candidate's surface in primary_view
            # (avoids 1px oblique top-rim overshoot onto background behind the object!)
            p_pw = primary_view.depth_to_world()
            p_val = primary_view.effective_valid_mask()
            on_obj = (
                p_val
                & (np.hypot(p_pw[..., 0] - geom.centroid_xyz_m[0], p_pw[..., 1] - geom.centroid_xyz_m[1]) <= max(0.035, 0.5 * geom.major_length_m))
                & (p_pw[..., 2] >= support_z + 0.015)
            )
            if on_obj.any():
                ov, ou = np.where(on_obj)
                target_pt = np.asarray(geom.top_centroid_xyz_m, dtype=np.float64)
                d_surf = np.linalg.norm(p_pw[ov, ou] - target_pt, axis=1)
                best_idx = int(np.argmin(d_surf))
                uv = (
                    int(np.clip(int(ou[best_idx]), self.evaluator.patch_radius, primary_view.image_width - self.evaluator.patch_radius - 1)),
                    int(np.clip(int(ov[best_idx]), self.evaluator.patch_radius, primary_view.image_height - self.evaluator.patch_radius - 1)),
                )
            else:
                proj_top = primary_view.project_world_to_pixel(geom.top_centroid_xyz_m)
                if proj_top is None:
                    continue
                u, v, _ = proj_top
                uv = (
                    int(np.clip(round(u), self.evaluator.patch_radius, primary_view.image_width - self.evaluator.patch_radius - 1)),
                    int(np.clip(round(v), self.evaluator.patch_radius, primary_view.image_height - self.evaluator.patch_radius - 1)),
                )
            hint = ReobservationHint(
                missing_evidence=(f"visual_identity_reverification:{spec.spec_id}",),
                target_entity_id=f"cand_{cid}",
                region_id=None,
                recommended_camera_role="mobile",
                recommended_camera_id=mobile_cam,
                recommended_viewpoint_xyz_m=(
                    geom.top_centroid_xyz_m[0],
                    geom.top_centroid_xyz_m[1],
                    geom.top_z_m + 0.18,
                ),
                reason=f"Physically consistent 3D tabletop candidate for {spec.spec_id}; inspect close-up to confirm identity.",
            )
            candidates.append(
                PriorConsistentCandidate3D(
                    candidate_id=f"cand_{cid}",
                    camera_id=primary_cam,
                    pixel_uv=uv,
                    world_xyz_m=geom.top_centroid_xyz_m,
                    entity_geometry=geom,
                    hollow_rim=hollow,
                    prior_consistency=p_verdict,
                    reobservation_hint=hint,
                    score=score,
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:max_candidates]

    def project_active_entities(
        self,
        camera_obs: CalibratedCameraObservation,
        *,
        include_affordances: bool = True,
        query_points_xyz_m: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
        cursor: SceneCursor | None = None,
        surface_tol_m: float = 0.025,
        free_margin_m: float = 0.025,
        occluder_margin_m: float = 0.020,
        patch_radius_px: int = 1,
    ) -> ActiveEntitiesProjection:
        """Delegate pure-geometry 2D projection to the underlying ``SpatialRelationEvaluator``."""
        return self.evaluator.project_active_entities(
            camera_obs,
            include_affordances=include_affordances,
            query_points_xyz_m=query_points_xyz_m,
            cursor=cursor,
            surface_tol_m=surface_tol_m,
            free_margin_m=free_margin_m,
            occluder_margin_m=occluder_margin_m,
            patch_radius_px=patch_radius_px,
        )

