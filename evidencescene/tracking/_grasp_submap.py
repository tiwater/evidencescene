"""Track newly exposed object surfaces in the original, observed grasp gauge."""
import numpy as np

from ._grasp_support import rotation_error


class GraspSubmap:
    def __init__(self, directory):
        from .multiview_rgbd import MultiviewRgbdBackend

        self.tracker = MultiviewRgbdBackend(device="cuda", metric_depth_model=directory)
        # The secondary tracks object observations independently of the hand.
        self.tracker._grasp_support = None
        self.tracker._motion_hypotheses = None
        self.gauge = None
        self.first_index = None
        self.confirmation = None
        self.seed_evidence = None

    @property
    def closed(self):
        return self.tracker is None

    def close(self):
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None

    def update(self, frame, index, seed):
        row = self.tracker.track_registered(frame)
        local = row["camera_from_object"]
        if local is None or self.tracker._awaits_measured_link:
            self.close()
            return None
        if self.gauge is None:
            if seed is None:
                self.close()
                return None
            self.first_index = index
            self.seed_evidence = dict(frame_hash=frame.evidence_hash, **seed[2])
            self.gauge = np.linalg.solve(local, seed[0])
            return None
        estimate = np.asarray(local) @ self.gauge
        if seed is not None:
            hand, visible_center, evidence = seed
            relative = estimate @ np.linalg.inv(hand)
            displacement = np.linalg.norm(((relative - np.eye(4)) @ np.r_[visible_center, 1.])[:3])
            degrees = rotation_error(estimate[:3, :3], hand[:3, :3])
            if self.confirmation is not None and (degrees > 35 or displacement > .065):
                self.close()
                return None
            if index - self.first_index >= 2 and degrees <= 15 and displacement <= .03:
                self.confirmation = dict(frame_hash=frame.evidence_hash, disagreement_m=float(displacement),
                                         disagreement_deg=float(degrees), **evidence)
        if self.confirmation is None:
            if index - self.first_index >= 8:
                self.close()
            return None
        return estimate, dict(method="measured_object_submap_after_confirmed_grasp",
                              seed=self.seed_evidence, confirmation=self.confirmation,
                              target_hash=frame.evidence_hash)
