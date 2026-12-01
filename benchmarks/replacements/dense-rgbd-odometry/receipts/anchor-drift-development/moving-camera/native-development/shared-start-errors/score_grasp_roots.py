"""Attribute global drift to an initial grasp seed and test measured hand consensus separately."""
import argparse
import gzip
import json
from pathlib import Path
import tarfile

import numpy as np

from evidencescene.tracking._grasp_support import PALM, DISTAL, rigid, rotation_error
from evidencescene.tracking._reciprocal_foreground_pose import disagreement
from audit_metric_panel import bits
from cache_dex_s0 import digest
from changed_dex_errors import scoring_data, polar_so3, dex_frames
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score


def propose(history, at_seed):
    hand, side = np.asarray(at_seed["hand"]), at_seed["side"]
    current_center = np.r_[at_seed["visible_center"], 1.]
    proposals = []
    for prior in history:
        if prior["side"] != side:
            continue
        old = np.asarray(prior["hand"])
        palm, distal = rigid(old[PALM], hand[PALM]), rigid(old[DISTAL], hand[DISTAL])
        difference = rotation_error(palm[:3, :3], distal[:3, :3])
        if difference <= 15:
            pose = rigid(old, hand) @ np.asarray(prior["pose_at_attachment"])
            proposals.append((difference, prior, pose))
    proposals.sort(key=lambda e: (e[0], -e[1]["frame"]))
    for j, (_, first, pose) in enumerate(proposals):
        center = np.linalg.solve(pose, current_center)[:3]
        for _, second, other in proposals[j+1:]:
            witnesses = {x[k] for x in (first, second) for k in ("hash", "prior_attachment_hash")}
            if len(witnesses) != 4 or abs(first["frame"] - second["frame"]) < 4:
                continue
            degrees, distance = disagreement(pose, other, center)
            if degrees <= 5 and distance <= .010:
                return pose, dict(sources=[first["frame"], second["frame"]], angle_deg=degrees, center_m=distance)
    return None, None


def public_roots(rows, issued):
    histories, roots, outputs = {}, {}, {}
    for r in rows:
        actor = r["actor"]
        history = histories.setdefault(actor, [])
        i = r["frame"]
        if r["previous_contact"] is not None and i - r["previous_contact"] > 4:
            history.clear()
        event = r.get("submap", {})
        key = (actor, event.get("seed_frame"))
        if "root_pose" in event:
            if key in roots or key[1] != i or bits(event["root_pose"]) != bits(r["hand_seed"]):
                raise ValueError("ambiguous or unmatched submap seed")
            candidate, agreement = propose(history, r)
            roots[key] = dict(frame=i, pose=event["root_pose"], alternative=candidate, agreement=agreement,
                              qualified_history=[p["frame"] for p in history], actor=actor)
        if "pose" in event and bits(event["pose"]) == bits(issued[i]):
            if key not in roots or i in outputs:
                raise ValueError("missing origin or conflicting submap outputs")
            outputs[i] = key
        if r.get("qualified"):
            history.append(r)
            del history[:-8]
    return roots, outputs


def evaluate(cache, work, out, limit):
    roster = json.loads((work / "index.json").read_bytes())
    if len(roster) < limit:
        raise ValueError("incomplete frozen roster")
    catalog = catalog_inputs()
    meta = {r["stream"]: r for r in json.loads((HERE.parents[2] / "reciprocal-fresh/reachable-sdk/verified.json").read_bytes())["rows"] if r["group"] == "opened"}
    scores, meshes = [], {}
    for spec in roster[:limit]:
        name = spec["stream"]
        packet = work / "poses" / name
        log = work / "attachments" / name
        if digest(packet) != spec["observed_sha256"] or digest(log) != spec["hash"] or meta[name]["sha256"] != spec["public_source_sha256"]:
            raise ValueError("different raw capture")
        raw = json.loads(gzip.decompress(packet.read_bytes()))
        obs = json.loads(gzip.decompress(log.read_bytes()))
        roots, used = public_roots(obs, raw["poses"])
        witness_indices = [e["frame"] for e in raw.get("pose_checks", []) if (e.get("temporal") or {}).get("method") == "measured_object_submap_after_confirmed_grasp"]
        if not set(witness_indices).issubset(used):
            raise ValueError("cannot reconstruct logged submap publication")
        subject, session, camera, file = name.split("/")
        key = subject, session, camera, int(file.split(".")[0])
        folder, config = catalog[key]
        gt, mesh = scoring_data(cache, folder, *key, raw["frames"], config, meshes)
        base = full_score(raw["poses"], gt, mesh)
        if base != meta[name]["trial"]:
            raise ValueError("base metric changed")
        arms = {k: list(raw["poses"]) for k in ("actual", "true_seed", "hand_consensus")}
        for idx, key in used.items():
            root = roots[key]
            # Express the true root in the SDK's frame-zero coordinate system.
            truth_seed = gt[root["frame"]] @ np.linalg.inv(gt[0]) @ raw["poses"][0] if gt[root["frame"]] is not None else None
            for arm, seed in (("true_seed", truth_seed), ("hand_consensus", root["alternative"])):
                if seed is not None:
                    arms[arm][idx] = (np.asarray(raw["poses"][idx]) @ np.linalg.solve(root["pose"], seed)).tolist()
        metrics = {k: full_score(v, gt, mesh) for k, v in arms.items()}
        errors = {k: dex_frames([polar_so3(p) for p in v], gt, mesh, metrics[k]) for k, v in arms.items()} if used else {}
        records = []
        for (_, frame), root in roots.items():
            record = {k: v for k, v in root.items() if k != "alternative"}
            if root["alternative"] is not None:
                record["alternative"] = root["alternative"].tolist()
            if gt[frame] is not None:
                poses = list(raw["poses"])
                poses[frame] = root["pose"]
                score = full_score(poses, gt, mesh)
                record["error"] = dex_frames([polar_so3(p) for p in poses], gt, mesh, score).get(frame)
            records.append(record)
        scores.append(dict(stream=name, metrics=metrics, roots=records, capture=spec,
                           published=[dict(frame=i, actor=k[0], root_frame=k[1], **{a: errs.get(i) for a, errs in errors.items()})
                                      for i,k in used.items()]))
    out.mkdir(exist_ok=True, parents=True)
    with tarfile.open(out / "sensor-captures.tar.gz", "w:gz") as a:
        for spec in roster[:limit]:
            a.add(work / "attachments" / spec["stream"], arcname=spec["stream"])
    (out / "scores.json").write_text(json.dumps(dict(tracks=scores), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "work", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--limit", type=int, default=48)
    evaluate(**vars(parser.parse_args()))
