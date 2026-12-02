"""Capture hand attachments and submap roots in an otherwise unmodified streaming SDK replay."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from weakref import WeakKeyDictionary
from unittest.mock import patch

import numpy as np

from evidencescene.tracking._grasp_submap import GraspSubmap
from evidencescene.tracking._grasp_support import GraspSupport
from audit_metric_panel import bits
from cache_dex_s0 import digest


def monitor(packet, target, raw_output, record_path):
    harness = Path.cwd() / "benchmarks/replacements/dense-rgbd-odometry"
    sys.path.insert(0, str(harness))
    from replay_dex_observations import run
    if Path(sys.modules[run.__module__].__file__).resolve().parent != harness.resolve():
        raise ValueError("imported a different replay harness")
    attach, measure = GraspSupport._observe, GraspSupport._infer
    update, submap = GraspSupport.update, GraspSubmap.update
    rows = []
    active = {}
    actors = WeakKeyDictionary()
    next_actor = 0

    def observe(self, hand, side, pose, points, source):
        value = attach(self, hand, side, pose, points, source)
        slot = active[id(self)]
        slot["qualified"] = self.anchor is not None and self.anchor[4] == source
        slot["pose_at_attachment"] = pose.tolist()
        if slot["qualified"]:
            slot["prior_attachment_hash"] = self.anchor[5]
        return value

    def infer(self, frame):
        value = measure(self, frame)
        if value is not None:
            hand, side = value
            active[id(self)].update(hand=hand.tolist(), side=side)
        return value

    def step(self, frame, index, pose):
        nonlocal next_actor
        if self not in actors:
            actors[self] = next_actor
            next_actor += 1
        slot = dict(frame=index, hash=frame.evidence_hash, actor=actors[self], previous_contact=self.last_contact)
        active[id(self)] = slot
        try:
            value = update(self, frame, index, pose)
            if self.map_seed is not None:
                transform, center, evidence = self.map_seed
                slot.update(hand_seed=transform.tolist(), visible_center=center.tolist(), seed_evidence=evidence)
            if self.anchor is not None:
                slot["active_anchor_hash"] = self.anchor[4]
            rows.append(slot)
            return value
        finally:
            active.pop(id(self))

    def step_submap(self, frame, index, seed):
        was_new = self.gauge is None
        result = submap(self, frame, index, seed)
        if not rows or rows[-1]["hash"] != frame.evidence_hash:
            raise ValueError("submap did not follow captured public hand step")
        event = dict(seed_frame=self.first_index)
        if was_new and self.gauge is not None:
            event["root_pose"] = seed[0].tolist()
        if result is not None:
            event["pose"] = result[0].tolist()
        rows[-1]["submap"] = event
        return result

    with ExitStack() as stack:
        for cls, attr, replacement in ((GraspSupport, "_observe", observe), (GraspSupport, "_infer", infer),
                                       (GraspSupport, "update", step), (GraspSubmap, "update", step_submap)):
            stack.enter_context(patch.object(cls, attr, replacement))
        run(packet, "sdk-cuda", target, raw_output)
    record_path.write_bytes(gzip.compress(json.dumps(rows, allow_nan=False).encode(), mtime=0))


def capture(cache, work):
    from score_metric_challenges import HERE, catalog_inputs
    validated = HERE.parents[2] / "reciprocal-fresh/reachable-sdk"
    records = {r["stream"]: r for r in json.loads((validated / "verified.json").read_bytes())["rows"] if r["group"] == "opened"}
    catalog = catalog_inputs()
    repo = Path("/home/hugh/tc/evidencescene-reachable-sources")
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if not revision.startswith("74e877a") or subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "evidencescene"]).returncode:
        raise ValueError("SDK differs")
    manifest = []
    with tarfile.open(validated / "trajectories.tar.gz") as archive:
        def logged(name):
            raw = json.loads(gzip.decompress(archive.extractfile("trial/opened/" + name).read()))
            return sum((e.get("temporal") or {}).get("method") == "measured_object_submap_after_confirmed_grasp" for e in raw.get("pose_checks", []))
        for name in sorted(records, key=lambda name: -logged(name)):
            blob = archive.extractfile("trial/opened/" + name).read()
            if hashlib.sha256(blob).hexdigest() != records[name]["sha256"]:
                raise ValueError("different published comparison")
            raw = json.loads(gzip.decompress(blob))
            subject, session, camera, file = name.split("/")
            target = int(file.split(".")[0])
            folder, _ = catalog[subject, session, camera, target]
            packet = next((cache / folder / "inputs").glob("*" + raw["archive_sha256"] + ".zip"))
            mode = "normal" if folder == "dex-planar-grasp-transfer" else "diagnostic"
            staged = cache / "reachable-source-sdk" / repo.name / mode
            harness = staged / "benchmarks/replacements/dense-rgbd-odometry"
            if digest(harness / "replay_dex_observations.py") != raw["implementation"]["python_sources"]["replay_dex_observations.py"]:
                raise ValueError("worker source mismatch")
            pose_file, log_file = [work / tag / name for tag in ("poses", "attachments")]
            for p in (pose_file, log_file):
                p.parent.mkdir(parents=True, exist_ok=True)
            if not log_file.exists():
                import time
                while True:
                    available = int(next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")).split()[1])
                    gpu = int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).splitlines()[0])
                    if available >= 5767168 and gpu >= 4096:
                        break
                    time.sleep(10)
                env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(staged), str(harness), os.environ["PYTHONPATH"]]))
                tmp = log_file.with_suffix(".pending")
                subprocess.run([sys.executable, __file__, "worker", str(packet), str(target), str(pose_file), str(tmp)], cwd=staged, env=env, check=True)
                tmp.replace(log_file)
            observed = json.loads(gzip.decompress(pose_file.read_bytes()))
            for key in ("gpu", "host_boot_sha256", "archive_sha256", "decoded_inputs_sha256", "target", "frames", "implementation"):
                if observed[key] != raw[key]:
                    raise ValueError(f"different replay {name}: {key}")
            if any(bits(a) != bits(b) for a, b in zip(observed["poses"], raw["poses"], strict=True)):
                raise ValueError(f"instrumentation changed published trajectory for {name}")
            rows = json.loads(gzip.decompress(log_file.read_bytes()))
            manifest.append(dict(stream=name, public_source_sha256=records[name]["sha256"], observed_sha256=digest(pose_file),
                                 hash=digest(log_file), observations=raw["frames"],
                                 submap_updates=sum("pose" in r.get("submap", {}) for r in rows)))
            print("verified", len(manifest), name, manifest[-1]["submap_updates"], flush=True)
            temp = work / "index.pending"
            temp.write_text(json.dumps(manifest, indent=2))
            temp.replace(work / "index.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    p = actions.add_parser("capture")
    for k in ("cache", "work"):
        p.add_argument(k, type=Path)
    p = actions.add_parser("worker")
    p.add_argument("packet", type=Path)
    p.add_argument("target", type=int)
    p.add_argument("raw_output", type=Path)
    p.add_argument("record_path", type=Path)
    opts = vars(parser.parse_args())
    mode = opts.pop("action")
    (monitor if mode == "worker" else capture)(**opts)
