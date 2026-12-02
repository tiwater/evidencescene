"""Shadow trial of fixed RGB-D feature support for frame-to-model ICP publication."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SOURCE_HASH = "7571e9353219597e6fa7d2f8440739217e757a1cdd0ac0cec6e3a0c170bc92d4"


def features(frame, detector):
    gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
    mask = cv2.erode(frame.mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return np.empty((0, 2)), None
    keys, desc = detector.detectAndCompute(gray[y:y+h, x:x+w], mask[y:y+h, x:x+w])
    pixels = np.array([k.pt for k in keys], dtype=float).reshape(-1, 2) + [x, y]
    return pixels, desc


def backproject(frame, uv):
    xy = np.rint(uv).astype(int)
    z = frame.depth_mm[xy[:, 1], xy[:, 0]].astype(float) * 0.001
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(frame.intrinsics).T
    return rays * z[:, None]


def proposal(anchor, frame, detected):
    pts, descriptors = anchor
    uv, desc = detected
    if descriptors is None or desc is None or min(len(descriptors), len(desc)) < 8:
        return None
    pairs = cv2.BFMatcher().knnMatch(descriptors, desc, k=2)
    matches = sorted((m for m, n in pairs if m.distance < .78 * n.distance), key=lambda m: m.distance)
    best = {}
    for m in matches:
        if m.trainIdx not in best and pts[m.queryIdx, 2] > 0:
            best[m.trainIdx] = m.queryIdx
    if len(best) < 8:
        return None
    obj, image = pts[list(best.values())], uv[list(best)]
    return fit(frame, obj, image)


def fit(frame, obj, image):
    success, r, t, inliers = cv2.solvePnPRansac(obj, image, frame.intrinsics, None,
        iterationsCount=200, reprojectionError=2.5, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not success or inliers is None or len(inliers) < 8 or len(inliers) < len(obj)*.5:
        return None
    idx = inliers.ravel()
    if np.min(np.ptp(image[idx],axis=0)) < 10:
        return None
    r, t = cv2.solvePnPRefineLM(obj[idx], image[idx], frame.intrinsics, None, r, t)
    pose = np.eye(4)
    pose[:3,:3] = cv2.Rodrigues(r)[0]
    pose[:3,3] = t.ravel()
    observed = backproject(frame, image[idx])
    valid = observed[:,2] > 0
    if valid.sum() < 6:
        return None
    return pose, obj[idx][valid], observed[valid]


def flow_anchor(frame, pose):
    gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
    mask = cv2.erode((frame.mask > 0).astype(np.uint8), np.ones((3,3), np.uint8))
    uv = cv2.goodFeaturesToTrack(gray, 150, .005, 3, mask=mask)
    if uv is None:
        return None
    camera = backproject(frame, uv.reshape(-1, 2))
    ok = camera[:, 2] > 0
    return gray, uv[ok], (camera[ok] - pose[:3, 3]) @ pose[:3, :3]


def flow_proposal(previous, frame):
    if previous is None:
        return None
    ref, uv, xyz = previous
    if len(uv) < 8:
        return None
    gray = cv2.cvtColor(frame.color_rgb, cv2.COLOR_RGB2GRAY)
    current, ok, _ = cv2.calcOpticalFlowPyrLK(ref, gray, uv, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, ref, current, None)
    current = current.reshape(-1, 2)
    keep = (ok.ravel()!=0) & (reverse.ravel()!=0) & (np.linalg.norm((back-uv).reshape(-1,2),axis=1)<1)
    ix, iy = np.rint(current).astype(int).T
    h, w = frame.mask.shape
    inside = (ix>=0) & (ix<w) & (iy>=0) & (iy<h)
    keep &= inside & (frame.mask[iy.clip(0,h-1), ix.clip(0,w-1)]>0)
    if keep.sum()<8:
        return None
    return fit(frame,xyz[keep],current[keep])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "dataset", "model", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--temporal", action="store_true", help="Also match the last accepted RGB-D observation")
    parser.add_argument("--flow", action="store_true", help="Backstop descriptor matching with bidirectional optical flow")
    args = parser.parse_args()
    tracker_path = args.source / "evidencescene/tracking/frame_to_model_icp.py"
    if hashlib.sha256(tracker_path.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("Candidate source changed")
    sys.path.insert(0, str(args.source / "benchmarks/replacements/2026-11-27-frame-to-model-icp"))
    import eval_sequence as ev
    cv2.setNumThreads(1)
    cv2.setRNGSeed(7)
    detector = cv2.SIFT_create(nfeatures=300, contrastThreshold=.015)
    tracker = ev.FrameToModelIcpTracker(ev.IcpTrackerConfig())
    poses, records = [], []
    for i, frame in enumerate(ev.FolderRgbdSequenceReader(args.dataset)):
        start = perf_counter()
        pose, fused, reason = None, False, "missing_anchor_support"
        detected = features(frame, detector)
        if i == 0:
            initial = tracker.track_registered(frame)
            if not initial.tracked:
                raise ValueError("Initialization failed")
            pose = initial.pose
            uv, desc = detected
            anchor = (backproject(frame, uv), desc)
            fused, reason = True, "initialize"
        else:
            def proposals():
                yield proposal(anchor, frame, detected)
                if args.temporal:
                    yield proposal(last_anchor, frame, detected)
                if args.flow:
                    yield flow_proposal(previous, frame)

            for seed in proposals():
                if seed is None:
                    continue
                pred, xyz, observed = seed

                def discrepancy(p):
                    transformed = xyz @ p[:3, :3].T + p[:3, 3]
                    return float(np.median(np.linalg.norm(transformed - observed, axis=1)))

                if discrepancy(pred) > .015:
                    reason = "depth_disagreement"
                    continue
                mask = frame.mask.astype(bool)
                depth = np.where(mask, frame.depth_mm * .001, 0.)
                aligned, stats = tracker._align(depth, mask, frame.intrinsics, pred)
                turn = Rotation.from_matrix(aligned[:3,:3].T @ pred[:3,:3]).magnitude()
                if (np.degrees(turn) <= 10 and discrepancy(aligned) <= .015 and
                        stats["inlier_ratio"] >= tracker.config.minimum_inlier_ratio and
                        stats["correspondences"] >= tracker.config.minimum_inliers and
                        stats["rmse_m"] <= tracker.config.maximum_rmse_m):
                    pose, reason = aligned, "supported_icp"
                    if (stats["inlier_ratio"] >= tracker.config.integrate_minimum_inlier_ratio and
                            stats["rmse_m"] <= tracker.config.integrate_maximum_rmse_m and
                            (i+1) % tracker.config.integrate_every_n_frames == 0 and
                            ((i+1) <= 5 or tracker._view_changed(aligned))):
                        tracker._integrate(depth, mask, frame.intrinsics, aligned)
                        fused = True
                else:
                    pose, reason = pred, "rgbd_only"
                break
        if pose is not None and args.temporal:
            uv, desc = detected
            camera_points = backproject(frame, uv)
            object_points = (camera_points - pose[:3, 3]) @ pose[:3, :3]
            object_points[camera_points[:, 2] <= 0] = 0
            last_anchor = (object_points, desc)
        if pose is not None and args.flow:
            previous = flow_anchor(frame, pose)
        poses.append(pose)
        records.append(dict(frame=i, decision=reason, integrated=fused, ms=(perf_counter()-start)*1000,
                            pose=None if pose is None else pose.tolist()))
    truth = ev._load_reference_poses(args.dataset/'annotated_poses', len(poses))
    model = np.loadtxt(args.model)
    metrics = ev._score(poses,truth,model,True)
    for row, est, gt in zip(records, poses, truth, strict=True):
        if est is not None:
            row['rotation_deg'] = float(np.degrees(Rotation.from_matrix(gt[:3,:3].T @ est[:3,:3] @ truth[0][:3,:3]).magnitude()))
    window = [r for r in records[161:201] if r['pose'] is not None]
    summary = dict(flow=args.flow, temporal=args.temporal, sequence=args.dataset.name, frames=len(poses), score=metrics,
                   median_ms=float(np.median([r['ms'] for r in records[1:]])),
                   window_publications=len(window), window_over_90=sum(r['rotation_deg']>90 for r in window),
                   frame_165=records[165], tracker_sha256=SOURCE_HASH)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with gzip.open(args.output/'frames.jsonl.gz','wt') as f:
        for r in records: print(json.dumps(r),file=f)
    print(args.dataset.name, len(poses),len(window),summary['window_over_90'],metrics['mean_add_m'],flush=True)


if __name__ == "__main__":
    main()
