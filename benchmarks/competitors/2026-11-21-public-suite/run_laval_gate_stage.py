"""Track one gate into durable eight-frame batches, then score it on a separate host."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from run_laval_unified_2x2 import (
    CapturedJacobians, EXPECTED_P2P_COMMIT, _run_action_with_gate, score_frame_directory,
)
from suite_common import default_paths, open_laval_frames_and_gt, sample_mesh_surface_points, write_json


def publish_batch(frames, count, destination):
    start = ((count - 1) // 8) * 8
    rows = [json.loads((frames / f"{i:06d}.json").read_bytes()) for i in range(start, count)]
    if [row["frame"] for row in rows] != list(range(start, count)):
        raise ValueError("Frame indices disagree with the batch")
    path = destination / f"frames-{start:06d}-{count - 1:06d}.json"
    payload = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    temp = path.with_suffix(".tmp")
    temp.write_bytes(payload)
    temp.replace(path)
    return hashlib.sha256(payload).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("track", "score", "probe"))
    parser.add_argument("action", choices=("cookiejar", "clock-hard", "clock-full"))
    parser.add_argument("gate", choices=("gate_off", "gate_on"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    paths = default_paths()
    if args.stage == "probe":
        out.mkdir(parents=True, exist_ok=False)
        with TemporaryDirectory() as directory:
            for i in range(8):
                write_json(Path(directory) / f"{i:06d}.json", {"frame": i, "pose": None})
            print(publish_batch(Path(directory), 8, out))
        return
    if args.stage == "track":
        head = subprocess.check_output(["git", "-C", paths["point2pose_root"], "rev-parse", "HEAD"], text=True).strip()
        if head != EXPECTED_P2P_COMMIT:
            raise ValueError("Unexpected Point2Pose checkout")
        out.mkdir(parents=True, exist_ok=False)
        paths["run_cache"].mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=paths["run_cache"]) as tmp:
            tmp = Path(tmp)
            for name in ("frames", "keyframes", "jacobians"):
                (tmp / name).mkdir()
            def save(frames, count):
                publish_batch(frames, count, out)
            tracking = _run_action_with_gate(
                action=args.action, enable_gate=args.gate == "gate_on", device="cpu",
                paths=paths, captured_jacobians=CapturedJacobians(tmp/"jacobians"),
                keyframe_directory=tmp/"keyframes", pose_directory=tmp/"frames",
                defer_scoring=True, flush_batch=save,
            )
        temp = out / "tracking.tmp"
        write_json(temp, dict(point2pose_commit=head, tracking=tracking))
        temp.replace(out / "tracking.json")
        return

    metadata = json.loads((out / "tracking.json").read_bytes())
    tracking = metadata["tracking"]
    if (tracking["action"] != args.action or tracking["enable_gate"] != (args.gate == "gate_on")
            or metadata["point2pose_commit"] != EXPECTED_P2P_COMMIT):
        raise ValueError("Gate metadata mismatch")
    _, _, truth, model = open_laval_frames_and_gt(paths["laval_root"] / args.action)
    points = sample_mesh_surface_points(model, num_samples=100_000, seed=17)
    with TemporaryDirectory() as directory:
        seen = 0
        for path in sorted(out.glob("frames-*.json")):
            for row in json.loads(path.read_bytes()):
                if row["frame"] != seen:
                    raise ValueError(f"Discontinuous frame at {seen}")
                write_json(Path(directory) / f"{seen:06d}.json", row)
                seen += 1
        if seen != len(truth):
            raise ValueError(f"Expected {len(truth)} frames, found {seen}")
        metrics = score_frame_directory(Path(directory), truth, points)
    poses = [None if pose is None else pose.tolist() for pose in metrics.pop("committed_poses")]
    write_json(out / "scored.json", dict(**metadata, **metrics, poses=poses))


if __name__ == "__main__":
    main()
