"""Verify that the streaming SDK reproduced the prototype matrices and their actual observed sources."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from replay_dex_observations import RegisteredBundleTrackInput, decode


def verify(packet, sdk, prior, prototype):
    raw, parent, offline = [json.loads(gzip.decompress(p.read_bytes())) for p in (sdk, prior, prototype)]
    digest = hashlib.sha256(packet.read_bytes()).hexdigest()
    if any(raw[key]!=parent[key] for key in ("archive_sha256","decoded_inputs_sha256","target","gpu","host_boot_sha256")):
        raise ValueError("SDK and prior ran on different inputs or hardware")
    if digest != raw["archive_sha256"] or offline["prior_sha256"] != hashlib.sha256(prior.read_bytes()).hexdigest():
        raise ValueError("score source changed")
    def bits(m):
        return None if m is None else np.array(m, dtype="<f8").tobytes()
    for i,(online, expected) in enumerate(zip(raw["poses"], offline["poses"], strict=True)):
        if bits(online) != bits(expected):
            raise ValueError(f"streaming output differs at {i}")
    edges = {(e["source"],e["target"]):e for e in offline["edges"]}
    changes = {i for i,(a,b) in enumerate(zip(raw["poses"],parent["poses"],strict=True)) if bits(a)!=bits(b)}
    items = {c["frame"]:c["temporal"] for c in raw["pose_checks"] if
             (c["temporal"] or {}).get("method")=="reciprocal_foreground_depth_pose"}
    if changes != items.keys() or any(parent["poses"][i] is not None for i in changes):
        raise ValueError("different changes or unexpected primary replacement")
    ids = {}
    with ZipFile(packet) as inputs:
        k = np.array(json.loads(inputs.read("camera.json"))["intrinsics"], dtype=float)
        for i in sorted(changes | {w["source_frame"] for e in items.values() for w in e["witnesses"]}):
            stem=f"{i:06d}"
            rgb=cv2.cvtColor(decode(inputs,f"rgb/{stem}.jpg",1),cv2.COLOR_BGR2RGB)
            z=decode(inputs,f"depth/{stem}.png",-1)
            mask=decode(inputs,f"seg/{stem}.png",-1)==raw["target"]
            h=hashlib.sha256(stem.encode())
            for grid in (rgb,z,mask):
                h.update(grid)
            ts=1_000_000_000+i*33_333_333
            ids[i]=RegisteredBundleTrackInput(("dexycb",digest,"cam","epoch","color","rgbd",raw["target"]),
                                              ts,ts,rgb,z,mask,k,h.hexdigest()).evidence_hash
    for i,event in items.items():
        if event["target_hash"]!=ids[i] or len(event["witnesses"])!=2:
            raise ValueError("incorrect target or witness count")
        for w in event["witnesses"]:
            j=w["source_frame"]
            edge=edges[j,i]
            if (w["source_hash"]!=ids[j] or bits(w["source_pose"])!=bits(parent["poses"][j])
                    or bits(w["current_from_source"])!=bits(edge["motion"])
                    or min(w["held_inlier_fractions"])!=edge["support"]):
                raise ValueError("witness failed independent reproduction")
        w=event["witnesses"][0]
        if bits(np.array(w["current_from_source"])@np.array(w["source_pose"]))!=bits(raw["poses"][i]):
            raise ValueError("issued matrix not reconstructed")
    return dict(sdk_trajectory_sha256=hashlib.sha256(sdk.read_bytes()).hexdigest(),
                prototype_sha256=hashlib.sha256(prototype.read_bytes()).hexdigest(), stream=digest,
                identical_positions=len(raw["poses"]), added=sorted(changes), reconstructed_witnesses=2*len(changes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("packet","sdk","prior","prototype"):
        p.add_argument(name,type=Path)
    print(json.dumps(verify(**vars(p.parse_args())),indent=2,allow_nan=False))
