"""Diagnose inherited source error separately from measured short-term motion, after inference."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from changed_dex_errors import COHORTS, DEV, polar_so3, scoring_data


def errors(pose, reference, mesh):
    delta = pose[:3] - reference[:3]
    offsets = mesh @ delta[:,:3].T + delta[:,3]
    angle = np.degrees(np.arccos(np.clip((np.trace(pose[:3,:3].T @ reference[:3,:3])-1)/2,-1,1)))
    return dict(add_mm=float(1000*np.mean(np.linalg.norm(offsets,axis=1))),angle_deg=float(angle))


def attribute(cache, scores, packet_archive):
    report=json.loads(scores.read_bytes())
    meta={}
    for suffix,folder in COHORTS.items():
        parent=DEV/"dex-development"
        lock=json.loads((parent/("local-dex-pairs-e88bf9c"+suffix)/"archived-native-accuracy.json").read_bytes())
        rows=json.loads((parent/lock["native_receipt"]/"rows.json").read_bytes())
        for r in rows:
            key="{subject}/{session}/{camera}/{target}.json.gz".format_map(r)
            meta[key]=folder,r
    result=[]
    with tarfile.open(packet_archive) as packets:
        meshes={}
        for slot in report["rows"]:
            stream="{subject}/{recording}/{camera}/{target}.json.gz".format_map(slot)
            blob=packets.extractfile(stream).read()
            if hashlib.sha256(blob).hexdigest()!=slot["sha256"]:
                raise ValueError("different scored trajectory")
            x=json.loads(gzip.decompress(blob))
            events=[c for c in x.get("pose_checks",[]) if (c.get("temporal") or {}).get("method")
                    =="primary_challenged_by_two_measured_surfaces"]
            if not events:continue
            folder,r=meta[stream]
            if x["decoded_inputs_sha256"]!=r["observation_sha256"]:
                raise ValueError("different observation stream")
            truth,mesh=scoring_data(cache,folder,r["subject"],r["session"],r["camera"],r["target"],x["frames"],r,meshes)
            poses=[polar_so3(p) for p in x["poses"]]
            gauge=np.linalg.solve(poses[0],truth[0])
            for c in events:
                i=c["frame"]
                w=c["temporal"]["witnesses"]
                j=w[0]["source_frame_index"]
                rows=dict(stream=stream,frame=i,source=j,other=w[1]["source_frame_index"],
                          prior_abstentions=sum(p is None for p in poses[:j]),
                          witness_angle_deg=c["temporal"]["witness_angle_deg"],
                          witness_center_distance_m=c["temporal"]["witness_center_distance_m"])
                if truth[i] is not None and truth[j] is not None:
                    motion=poses[i] @ np.linalg.inv(poses[j])
                    rows.update(published=errors(poses[i]@gauge,truth[i],mesh),
                                inherited_source=errors(poses[j]@gauge,truth[j],mesh),
                                motion_from_true_source=errors(motion@truth[j],truth[i],mesh),
                                stationary_from_true_source=errors(truth[j],truth[i],mesh))
                    alt=w[1]["source_frame_index"]
                    if truth[alt] is not None:
                        rows["other_source"]=errors(poses[alt]@gauge,truth[alt],mesh)
                result.append(rows)
    return dict(grasped_tracks=len(report["rows"]),traceable_changes=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","scores","packet_archive"):
        p.add_argument(key,type=Path)
    print(json.dumps(attribute(**vars(p.parse_args())),indent=2,allow_nan=False))
