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
        self.hypotheses = []

    def get_flow_model(self):
        if self.flow_model is None:
            from ._context_rgbd_flow import load_model

            self.flow_model = load_model(self.weights)
        return self.flow_model

    def update(self, frame, pose, index):
        previous, last = self.previous_frame, self.previous_model
        self.previous_frame, self.previous_model = frame, None
        if pose is not None:
            self.hypotheses = [(0.0, pose.copy())]
            if not self.anchors or index % 8 == 0:
                current = PairModel(frame)
                self.previous_model = current
                if current.ok:
                    self.anchors = (
                        self.anchors[:1]
                        + self.anchors[1:][-2:]
                        + [(current, pose.copy())]
                    )
            return pose, None
        if previous is None or not self.hypotheses or not self.anchors:
            return pose, None
        from ._context_rgbd_flow import WEIGHTS_SHA256, link

        relative = link(previous, frame, self.get_flow_model())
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
