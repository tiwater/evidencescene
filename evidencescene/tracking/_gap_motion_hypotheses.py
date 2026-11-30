"""Maintain bounded alternative rigid motions while a primary object map is unavailable."""

import numpy as np
from scipy.spatial.transform import Rotation
from ._observed_surface_comparison import direction
from ._oriented_surface_pairs import PairModel, propose


def angle(a, b):
    return Rotation.from_matrix(a @ b.T).magnitude()


def surface_energy(a, b, P):
    f = direction(a.surface, b.surface, P, True)
    g = direction(b.surface, a.surface, np.linalg.inv(P), True)
    seen, free, co, col = np.moveaxis(np.stack((f, g), axis=1), -1, 0)
    return (free / np.maximum(seen, 0.1) - 0.65 * co - 1.2 * col).sum(1)


class GapMotionHypotheses:
    def __init__(self, weights):
        self.weights = weights
        self.flow_model = None
        self.previous_frame = None
        self.previous_model = None
        self.anchors = []
        self.anchor_frames = {}
        self.pending = None
        self.hypotheses = []

    def update(self, frame, pose, index):
        previous, last = self.previous_frame, self.previous_model
        self.previous_frame, self.previous_model = frame, None
        if pose is not None:
            self.hypotheses = [(0.0, pose.copy())]
            self.pending = None
            if not self.anchors or index % 8 == 0:
                current = PairModel(frame)
                self.previous_model = current
                if current.ok:
                    self.anchors = (
                        self.anchors[:1]
                        + self.anchors[1:][-2:]
                        + [(current, pose.copy())]
                    )
                    self.anchor_frames[current.source_hash] = frame
                    self.anchor_frames = {
                        anchor.source_hash: self.anchor_frames[anchor.source_hash]
                        for anchor, _ in self.anchors
                    }
            return pose, None
        if previous is None or not self.anchors:
            return pose, None
        from ._context_rgbd_flow import WEIGHTS_SHA256, link, load_model

        if self.flow_model is None:
            self.flow_model = load_model(self.weights)
        if not self.hypotheses:
            return self._reacquire(frame, previous)
        relative = link(previous, frame, self.flow_model)
        current = PairModel(frame)
        self.previous_model = current
        if last is None:
            last = PairModel(previous)
        beam = self.hypotheses
        sources = self.anchors
        cands = []
        prev = [state for _, state in beam]
        if relative is not None:
            cands.extend(relative @ q for q in prev)
        local = None
        if current.ok:
            for anchor, ap in sources:
                pack = propose(anchor, current)
                if pack is not None:
                    for P in pack[:10]:
                        cands.append(P @ ap)
            if last.ok:
                local = propose(last, current)
                if local is not None:
                    for q in prev[:3]:
                        for P in local[:5]:
                            cands.append(P @ q)
        if not cands:
            self.hypotheses = []
            return None, None
        C = np.array(cands)
        obj_center = np.linalg.inv(sources[0][1])[:3] @ np.r_[sources[0][0].center, 1]
        piv = C[:, :3, :3] @ obj_center + C[:, :3, 3]
        costs = []
        for old_cost, old in beam:
            pred = relative @ old if relative is not None else old
            center = pred[:3, :3] @ obj_center + pred[:3, 3]
            rot = np.arccos(
                np.clip(
                    (np.einsum("nij,ij->n", C[:, :3, :3], pred[:3, :3]) - 1) * 0.5,
                    -1,
                    1,
                )
            )
            costs.append(
                0.75 * old_cost
                + np.minimum(rot, 2) * 0.65
                + np.minimum(np.linalg.norm(piv - center, axis=1) / 0.035, 4) * 0.50
            )
        total = np.min(costs, axis=0)
        if current.ok:
            evidence = np.array(
                [
                    surface_energy(anchor, current, C @ np.linalg.inv(ref))
                    for anchor, ref in sources
                ]
            )
            total += np.min(evidence, axis=0)
        rank = np.argsort(total)
        order = []
        for idx in rank:
            if any(
                np.linalg.norm(piv[idx] - piv[j]) < 0.01
                and angle(C[idx, :3, :3], C[j, :3, :3]) < 0.20
                for j in order
            ):
                continue
            order.append(idx)
            if len(order) == 8:
                break
        chosen = C[order[0]]
        last_pose = beam[0][1]
        step = chosen @ np.linalg.inv(last_pose)
        center = last_pose[:3, :3] @ obj_center + last_pose[:3, 3]
        travel = np.linalg.norm(step[:3, :3] @ center + step[:3, 3] - center)
        large = angle(chosen[:3, :3], last_pose[:3, :3]) > np.pi / 4 or travel > 0.07
        if large:

            def agrees(T):
                return (
                    angle(T[:3, :3], step[:3, :3]) < np.deg2rad(15)
                    and np.linalg.norm(
                        (T[:3, :3] - step[:3, :3]) @ center + T[:3, 3] - step[:3, 3]
                    )
                    < 0.015
                )

            if (
                relative is None
                or not agrees(relative)
                or local is None
                or not any(agrees(M) for M in local[:3])
            ):
                self.hypotheses = []
                return None, None
        self.hypotheses = [
            (float(total[idx] - total[order[0]]), C[idx]) for idx in order
        ]
        return chosen, dict(
            method="rigid_motion_hypotheses_from_measured_surfaces",
            source_hash=previous.evidence_hash,
            target_hash=frame.evidence_hash,
            raw_anchor_hashes=[model.source_hash for model, _ in sources],
            hypotheses_considered=len(C),
            retained=len(self.hypotheses),
            score_margin=None
            if len(order) < 2
            else float(total[order[1]] - total[order[0]]),
            optical_flow_weights_sha256=WEIGHTS_SHA256,
        )

    def _reacquire(self, frame, previous):
        """Require two agreeing absolute views and a separate temporal measurement."""
        from ._context_rgbd_flow import WEIGHTS_SHA256, link

        prior = self.pending
        self.pending = None
        if len(self.anchors) < 2 or not np.any((frame.mask > 0) & (frame.depth_mm > 0)):
            return None, None
        center = np.linalg.solve(self.anchors[0][1], np.r_[self.anchors[0][0].center, 1.])

        def agrees(a, b):
            return (angle(a[:3, :3], b[:3, :3]) < np.deg2rad(12)
                    and np.linalg.norm((a - b)[:3] @ center) < 0.012)

        estimates = []
        for model, gauge in reversed(self.anchors):
            anchor_frame = self.anchor_frames[model.source_hash]
            motion = link(anchor_frame, frame, self.flow_model, certify=True)
            if motion is not None:
                estimates.append((motion @ gauge, model.source_hash))
        if len(estimates) < 2:
            return None, None
        # Different visible anchors that support incompatible rotations make
        # the absolute orientation ambiguous. Wait for a clearer observation.
        best = estimates[0][0]
        if not all(agrees(best, pose) for pose, _ in estimates[1:]):
            return None, None
        self.pending = best
        if prior is None:
            return None, None
        temporal = link(previous, frame, self.flow_model, certify=True)
        if temporal is None or not agrees(temporal @ prior, best):
            return None, None
        self.hypotheses = [(0., best)]
        return best, dict(
            method="measured_multiview_grasp_reacquisition",
            source_hash=previous.evidence_hash,
            target_hash=frame.evidence_hash,
            raw_anchor_hashes=[source for _, source in estimates],
            optical_flow_weights_sha256=WEIGHTS_SHA256,
        )
