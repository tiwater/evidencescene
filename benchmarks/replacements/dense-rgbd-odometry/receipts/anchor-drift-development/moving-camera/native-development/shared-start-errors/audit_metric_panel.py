"""Account for all pose changes on the complete opened grasped stratum and reconstruct each witness."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np


def index(folder):
    rows = json.loads((folder/"grasped.json").read_bytes())["rows"]
    members = {"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r):r for r in rows}
    if len(rows)!=48 or len(members)!=48:
        raise ValueError("expected 48 unique opened targets")
    return members


def bits(matrix):
    return None if matrix is None else np.array(matrix,dtype="<f8").tobytes()


def verify_stream(parent, trial):
    for key in ("gpu","host_boot_sha256","archive_sha256","decoded_inputs_sha256","target","frames"):
        if parent[key]!=trial[key]:
            raise ValueError(f"mismatched {key}")
    events = {e["frame"]:e["temporal"] for e in trial.get("pose_checks",()) if
              (e.get("temporal") or {}).get("method")=="reciprocal_foreground_depth_pose"}
    changed = []
    for i,(old,new) in enumerate(zip(parent["poses"],trial["poses"],strict=True)):
        if bits(old)==bits(new):
            continue
        changed.append(i)
        if old is not None or new is None or i not in events:
            raise ValueError(f"unattributed changed primary at frame {i}")
        e=events[i]
        witnesses=e["witnesses"]
        if len(witnesses)!=2 or abs(witnesses[0]["source_frame"]-witnesses[1]["source_frame"])<4:
            raise ValueError("insufficient source separation")
        candidates=[]
        for w in witnesses:
            j=w["source_frame"]
            fractions=w["held_inlier_fractions"]
            if (j<0 or i-j not in (1,2,4,8,16) or bits(w["source_pose"])!=bits(parent["poses"][j])
                or len(fractions)!=4 or not all(.8<=f<=1 for f in fractions) or w["matched_pixels"]<12):
                raise ValueError("unqualified metric witness")
            candidates.append(np.asarray(w["current_from_source"]) @ np.asarray(w["source_pose"]))
        cosine=(np.trace(candidates[0][:3,:3].T @ candidates[1][:3,:3])-1)/2
        angle=float(np.degrees(np.arccos(np.clip(cosine,-1,1))))
        if (bits(candidates[0])!=bits(new) or abs(angle-e["angle_deg"])>1e-7
            or not 0<=angle<=5 or not 0<=e["center_distance_m"]<=.010):
            raise ValueError("returned pose or reported agreement not reproducible")
    if set(changed)!=set(events):
        raise ValueError("unaccounted recovery event")
    return changed


def run(parent, trial):
    a,b=index(parent),index(trial)
    if a.keys()!=b.keys():
        raise ValueError("different roster")
    out=[]
    with tarfile.open(parent/"grasped-trajectories.tar.gz") as prior, tarfile.open(trial/"grasped-trajectories.tar.gz") as candidate:
        for name in sorted(a):
            packets=[]
            for archive,meta in ((prior,a),(candidate,b)):
                data=archive.extractfile(name).read()
                if hashlib.sha256(data).hexdigest()!=meta[name]["sha256"]:
                    raise ValueError("different scored trajectory")
                packets.append(json.loads(gzip.decompress(data)))
            out.append(dict(stream=name,added=verify_stream(*packets)))
    return dict(tracks=len(out),changed_tracks=sum(bool(x["added"]) for x in out),
                added=sum(len(x["added"]) for x in out),rows=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parent","trial"):
        p.add_argument(name,type=Path)
    print(json.dumps(run(**vars(p.parse_args())),indent=2,allow_nan=False))
