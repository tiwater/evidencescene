"""Verify that the two causal range interventions touched only the nominated target rays; score all poses."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from changed_dex_errors import dex_frames, polar_so3, scoring_data
from exterior_depth_audit import sha
from replay_dex_observations import decode
from score_metric_challenges import HERE, catalog_inputs
from score_transfer import full_score


def sequence_identity(path, target, selections):
    with ZipFile(path) as packet:
        info = json.loads(packet.read("camera.json"))
        ids = [hashlib.sha256(np.asarray(info["intrinsics"], dtype=np.float64).tobytes()) for _ in range(2)]
        for i, row in enumerate(selections):
            stem = f"{i:06d}"
            rgb = cv2.cvtColor(decode(packet, f"rgb/{stem}.jpg", 1), cv2.COLOR_BGR2RGB)
            depth = decode(packet, f"depth/{stem}.png", -1)
            mask = decode(packet, f"seg/{stem}.png", -1) == target
            for digest, selected in zip(ids, ([], row["coincident_indices"]), strict=True):
                depth.flat[selected] = 0
                frame = hashlib.sha256(stem.encode())
                for grid in (rgb, depth, mask):
                    frame.update(grid)
                digest.update(frame.digest())
    return [d.hexdigest() for d in ids]


def score(cache):
    catalog = catalog_inputs()
    panel = json.loads((HERE/"reciprocal-guarded-grasped/grasped.json").read_bytes())
    by_hash = {r["sha256"]:r for r in panel["rows"]}
    scores = {}
    for root in sorted((HERE/"zero-credit-diagnostics").glob("2020*")):
        base, trial, selection = [json.loads(gzip.decompress((root/name).read_bytes())) for name in
                                  ("issued.json.gz", "exterior-replay.json.gz", "exterior.json.gz")]
        for key in ("implementation", "target", "gpu", "host_boot_sha256", "frames"):
            if base[key] != trial[key]:
                raise ValueError(f"unmatched {key}")
        row = by_hash[sha(root/"issued.json.gz")]
        subject, session, camera, target = (row[key] for key in ("subject","recording","camera","target"))
        folder, spec = catalog[subject,session,camera,target]
        packet = next((cache/folder/"inputs").glob(f"*{base['archive_sha256']}.zip"))
        if sha(packet) != selection["archive_sha256"] or selection["target"] != target:
            raise ValueError("unmatched selection")
        if sequence_identity(packet, target, selection["frames"]) != [s["decoded_inputs_sha256"] for s in (base,trial)]:
            raise ValueError("unexpected changes in replayed sensor grids")
        truth, mesh = scoring_data(cache,folder,subject,session,camera,target,base["frames"],spec,{})
        by_arm = {}
        details = {}
        for label, raw in (("baseline",base),("intervention",trial)):
            by_arm[label] = full_score(raw["poses"],truth,mesh)
            details[label] = dex_frames([polar_so3(p) for p in raw["poses"]],truth,mesh,by_arm[label])
        originals = details["baseline"]
        severe = [i for i,r in originals.items() if r.get("add_mm",0) >= 100]
        changed = [i for i, pair in enumerate(zip(base["poses"],trial["poses"],strict=True)) if pair[0] != pair[1]]
        scores[root.name] = dict(**by_arm, native_t4_original_input=row["native_t4"], original_outliers=severe,
                                 changed_observations=changed, per_frame=details,
                                 selection_sha256=sha(root/"exterior.json.gz"), trial_sha256=sha(root/"exterior-replay.json.gz"))
    if len(scores) != 2:
        raise ValueError("incomplete panel")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    print(json.dumps(score(parser.parse_args().cache),allow_nan=False))
