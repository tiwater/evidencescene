"""Measure how often a visible hand can explain the object motion during SDK gaps."""

from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
from evidencescene.tracking._grasp_support import (
    measured_hand,
    target_points,
    PALM,
    DISTAL,
    MODEL_SHA256,
)
from evidencescene.tracking._multiview_registration import rigid
from first_view_descriptors import apply, rotation_distance
import evaluate_descriptor_gaps as ev

ROOT = ev.PC / "contact-motion-observability"
ARMS = ("contact-only", "verified-attachment")


def motion(old, new):
    p = rigid(old[PALM], new[PALM])
    q = rigid(old[DISTAL], new[DISTAL])
    error = np.linalg.norm(apply(p, old) - new, axis=1)
    return p, dict(
        p80_mm=float(1000 * np.percentile(error, 80)),
        finger_disagreement_deg=rotation_distance(p, q),
    )


def trace(z, target, poses, hands, prior):
    k = np.asarray(json.loads(z.read("camera.json"))["intrinsics"], float)
    anchors = []
    events = {a: [] for a in ARMS}
    for i, (p, obs) in enumerate(zip(poses, hands, strict=True)):
        xyz = surface = None
        if obs is not None:
            f = SimpleNamespace(
                intrinsics=k,
                mask=ev.decode(z, f"seg/{i:06d}.png", -1) == target,
                depth_mm=ev.decode(z, f"depth/{i:06d}.png", -1),
            )
            if f.mask.any():
                xyz = measured_hand(
                    f,
                    np.array(obs["pixels"]),
                    np.array(obs["world"]),
                    use_surface_consensus=True,
                )
                if xyz is not None:
                    surface = target_points(f)
        if p is not None:
            if xyz is not None and surface is not None:
                anchors.append((i, xyz, surface, np.asarray(p), obs["side"]))
                anchors = anchors[-24:]
            continue
        row = dict(
            frame=i,
            result="abstain",
            visible_hand=obs is not None,
            measured_hand=xyz is not None,
            surface_points=len(surface) if surface is not None else 0,
        )
        basic, verified = dict(row), dict(row)
        events["contact-only"].append(basic)
        events["verified-attachment"].append(verified)
        if prior[i]["result"] == "supplement":
            for v in (basic, verified):
                v.update(result="supplement", prior_flow=True, pose=prior[i]["pose"])
            continue
        if xyz is None:
            continue
        previous = [
            a for a in reversed(anchors) if i - a[0] <= 60 and a[-1] == obs["side"]
        ]
        if not previous:
            continue
        j, old, cloud, base, side = previous[0]
        rel, fit = motion(old, xyz)
        proposed = rel @ base
        basic.update(result="supplement", source=j, pose=proposed.tolist(), **fit)
        verified.update(source=j, **fit)
        if fit["p80_mm"] > 15 or fit["finger_disagreement_deg"] > 15 or surface is None:
            continue
        # Agreement in a moving interval establishes the hand-object attachment
        # before using it to explain an observation with no primary pose.
        center = cloud.mean(axis=0)
        compatible = []
        for jj, h, cl, pose, _ in previous[1:]:
            if j - jj < 3:
                continue
            r, stats = motion(h, old)
            expected = base @ np.linalg.inv(pose)
            displacement = np.linalg.norm(
                apply(expected, cl.mean(axis=0)) - cl.mean(axis=0)
            )
            if (
                displacement >= 0.012
                and stats["p80_mm"] <= 15
                and stats["finger_disagreement_deg"] <= 15
                and rotation_distance(r, expected) <= 8
                and np.linalg.norm(
                    apply(r, cl.mean(axis=0)) - apply(expected, cl.mean(axis=0))
                )
                <= 0.01
            ):
                compatible.append(jj)
        verified["attachment_anchors"] = compatible
        if len(compatible) < 2 or max(compatible) - min(compatible) < 2:
            continue
        moved = apply(rel, cloud)
        current_dist = cKDTree(moved).query(surface)[0]
        source_dist = cKDTree(surface).query(moved)[0]
        support = [float(np.mean(d < 0.012)) for d in (current_dist, source_dist)]
        verified["surface_support"] = support
        if min(support) >= 0.55:
            verified.update(
                result="supplement",
                pose=proposed.tolist(),
                center=apply(rel, center).tolist(),
            )
    return events


def collect(cache):
    old = ev.PC / "flow-gap-depth/measured/transfer-decisions.json.gz"
    prev = {
        r["stream"]: r for r in json.loads(gzip.decompress(old.read_bytes()))["tracks"]
    }
    out = {a: [] for a in ARMS}
    inputs = {}
    with ExitStack() as stack:
        for n, folder, file, d, _, _, sha in ev.enrollment(cache, "transfer", stack):
            packet = cache / folder / "inputs" / file
            path = cache / "plane-hand-development" / (packet.stem + ".json.gz")
            h = json.loads(gzip.decompress(path.read_bytes()))
            if (
                h["source_sha256"] != d["archive_sha256"]
                or ev.digest(packet) != d["archive_sha256"]
                or h["model_sha256"] != MODEL_SHA256
                or prev[n]["baseline"] != sha
            ):
                raise ValueError("different input or source")
            inputs[packet.stem] = ev.digest(path)
            with ZipFile(packet) as z:
                rows = (
                    trace(
                        z,
                        int(n.split("/")[-1].split(".")[0]),
                        d["poses"],
                        h["hands"],
                        {e["frame"]: e for e in prev[n]["events"]},
                    )
                    if None in d["poses"]
                    else {a: [] for a in ARMS}
                )
            for a in ARMS:
                out[a].append(
                    dict(
                        stream=n,
                        baseline=sha,
                        archive_sha256=d["archive_sha256"],
                        events=rows[a],
                    )
                )
    for a in ARMS:
        path = ROOT / a
        path.mkdir(exist_ok=True, parents=True)
        doc = dict(
            tracks=out[a],
            hand_observations=inputs,
            model_sha256=MODEL_SHA256,
            prior_sha256=ev.digest(old),
            source_sha256=ev.digest(Path(__file__)),
        )
        (path / "transfer-decisions.json.gz").write_bytes(
            gzip.compress(json.dumps(doc, allow_nan=False).encode(), mtime=0)
        )


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(Path(sys.argv[2]))
    elif sys.argv[1] == "score":
        for a in ARMS:
            ev.OUT = ROOT / a
            ev.score(Path(sys.argv[2]), "transfer")
    else:
        raise ValueError("unknown stage")
