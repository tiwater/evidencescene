"""Read-only part segmentation grounded against a pinned parent's directly observed mask."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .sam3_segmenter import (
    MultiConceptSegmentationResult,
    fuse_multiview_concept_mask_hints,
    _reobserve_single_view_labels,
)
from evidencescene.volumetric.geometry_ops import depth_consistent_mask_projection
from evidencescene.volumetric.graph_types import CalibratedViewAdapter


def _connected_membership(view, parent, child, projected):
    """Measure common depth-connected support on both sides of a part boundary."""
    footprint = parent & view.effective_valid_mask()
    smooth = footprint.copy()
    for axis in (0, 1):
        previous = np.roll(footprint, 1, axis)
        jump = (
            footprint
            & previous
            & (np.abs(view.depth_m - np.roll(view.depth_m, 1, axis)) > 0.012)
        )
        smooth &= ~(jump | np.roll(jump, -1, axis))
    labels, count = ndimage.label(smooth)
    if not count:
        return np.zeros_like(child)
    candidates = np.bincount(labels[child], minlength=count + 1)[1:]
    index = 1 + int(np.argmax(candidates))
    for y, x in projected:
        if len(x) < 24 or np.mean(parent[y, x]) < 0.85:
            continue
        on_body = (labels[y, x] == index) & ~child[y, x]
        if len(np.unique(y[on_body] * parent.shape[1] + x[on_body])) >= 16:
            return child & (labels == index)
    return np.zeros_like(child)


class ObservedPartResolver:
    """Find a visible part in the original RGB-D revision; no learned instance IDs are inferred."""

    def __init__(self, segmenter):
        self.segmenter = segmenter

    def __call__(self, record, entity_id, part_name):
        return self.resolve(record, entity_id, part_name)

    def resolve(self, record, entity_id, part_name, *, parent_surface_masks=None):

        state = record.snapshot.entity_states_3d.get(entity_id)
        label = getattr(state, "concept_label", None)
        if (
            not label
            or sum(
                s.concept_label == label
                for s in record.snapshot.entity_states_3d.values()
            )
            != 1
        ):
            return {}, {"part_observation_status": "parent_identity_unverified"}
        parent_masks = {
            cid: v.observed_entity_masks[entity_id]
            for cid, v in record.views.items()
            if v.observed_entity_masks and entity_id in v.observed_entity_masks
        }
        if not parent_masks:
            return {}, {"part_observation_status": "direct_parent_mask_unavailable"}
        frames = {
            cid: v.to_calibrated_frame() for cid, v in record.views.items() if v.has_rgb
        }
        query = label + " " + part_name
        results = {}
        for cid, f in frames.items():
            result = self.segmenter.segment_text(f.rgb_u8, query)
            h, w = f.depth_m.shape
            results[cid] = MultiConceptSegmentationResult(
                (query,), w, h, tuple(result.detections), (), 0.0, "part_observation"
            )
        hints = fuse_multiview_concept_mask_hints(
            list(frames.values()), results, segment_text=self.segmenter.segment_text
        )
        direct = [h for h in hints if h.observed_instance_mask]
        if (
            not direct
            or len(hints) < 2
            or len({h.camera_id for h in hints}) != len(hints)
        ):
            return {}, {
                "part_observation_status": "part_identity_unverified",
                "part_observations": [
                    (h.camera_id, h.observed_instance_mask) for h in hints
                ],
            }
        if len(direct) > 1:
            missing = {
                cid: f
                for cid, f in frames.items()
                if cid not in {h.camera_id for h in hints}
            }
            anchor = direct[0]
            hints.extend(
                _reobserve_single_view_labels(
                    {anchor.camera_id: frames[anchor.camera_id], **missing},
                    [anchor],
                    self.segmenter.segment_text,
                    0.35,
                )
            )
        views = {
            cid: CalibratedViewAdapter.from_calibrated_frame(f)
            for cid, f in frames.items()
        }
        anchor = direct[0]
        for peer in direct[1:]:
            a, b = views[anchor.camera_id], views[peer.camera_id]
            if (
                not frames[a.camera_id].sensor_clock_id
                or frames[a.camera_id].observation_ns is None
                or frames[a.camera_id].sensor_clock_id
                != frames[b.camera_id].sensor_clock_id
                or frames[a.camera_id].observation_ns
                != frames[b.camera_id].observation_ns
                or np.linalg.norm(
                    a.world_from_camera_4x4[:3, 3] - b.world_from_camera_4x4[:3, 3]
                )
                < 0.02
            ):
                return {}, {
                    "part_observation_status": "part_views_unsynchronized_or_colocated"
                }
            for src, dst, sm, dm in (
                (a, b, anchor.mask_bool_hw, peer.mask_bool_hw),
                (b, a, peer.mask_bool_hw, anchor.mask_bool_hw),
            ):
                y, x, total = depth_consistent_mask_projection(src, sm, dst)
                if len(x) < max(24, 0.15 * total) or np.mean(dm[y, x]) < 0.85:
                    return {}, {
                        "part_observation_status": "contradictory_part_instances"
                    }
        masks = {}
        coverage = {}
        shared_surfaces = {}
        for hint in hints:
            cid = hint.camera_id
            child = hint.mask_bool_hw
            target = views[cid]
            y, x = np.nonzero(child)
            projected = [
                depth_consistent_mask_projection(views[src], m, target)[:2]
                for src, m in parent_masks.items()
                if src in views
                and frames[src].observation_ns == frames[cid].observation_ns
                and frames[src].sensor_clock_id == frames[cid].sensor_clock_id
            ]
            extent = max(np.ptp(y), np.ptp(x))
            for factor in (4.0, 1.5):
                side = int(min(*child.shape, max(48, factor * extent)))
                x0 = int(
                    np.clip((x.min() + x.max() - side) // 2, 0, child.shape[1] - side)
                )
                y0 = int(
                    np.clip((y.min() + y.max() - side) // 2, 0, child.shape[0] - side)
                )
                whole = self.segmenter.segment_text(
                    target.rgb_u8[y0 : y0 + side, x0 : x0 + side], label
                )
                accepted = []
                for item in whole.detections:
                    parent = np.zeros_like(child)
                    parent[y0 : y0 + side, x0 : x0 + side] = item.mask_bool_hw
                    shared = _connected_membership(target, parent, child, projected)
                    if shared.sum() >= 24:
                        accepted.append(shared)
                if len(accepted) > 1:
                    # This frame cannot distinguish the parent; independent views still can.
                    masks.pop(cid, None)
                    coverage.pop(cid, None)
                    shared_surfaces.pop(cid, None)
                    break
                if accepted:
                    masks[cid] = child
                    fraction = float(accepted[0].sum() / child.sum())
                    if fraction > coverage.get(cid, 0.0):
                        shared_surfaces[cid] = accepted[0]
                        coverage[cid] = fraction
                    if fraction >= 0.80:
                        break
        # An object may hide part of its own grip from one camera. Demand that two
        # views independently see the *same* connected body/part surface returns.
        agreed = set()
        for a in masks:
            for b in masks:
                if (
                    a == b
                    or np.linalg.norm(
                        views[a].world_from_camera_4x4[:3, 3]
                        - views[b].world_from_camera_4x4[:3, 3]
                    )
                    < 0.02
                ):
                    continue
                if coverage[a] < 0.80:
                    continue
                if coverage[b] > 0.50:
                    agreed.update((a, b))
                    continue
                y, x, _ = depth_consistent_mask_projection(
                    views[b], shared_surfaces[b], views[a]
                )
                if (
                    len(x) >= 24
                    and np.mean(shared_surfaces[a][y, x]) >= 0.80
                    and len(np.unique(y * views[a].width + x)) >= 16
                ):
                    agreed.update((a, b))
        masks = {cid: masks[cid] for cid in sorted(agreed)}
        if len(masks) < 2:
            return {}, {
                "part_observation_status": "shared_parent_surface_unverified",
                "part_parent_coverage_by_camera": coverage,
            }
        if parent_surface_masks is not None:
            parent_surface_masks.update({cid: shared_surfaces[cid] for cid in masks})
        return masks, {
            "part_parent_coverage_by_camera": coverage,
            "part_parent_id": entity_id,
            "part_observation_cursor": record.cursor.to_dict(),
        }
