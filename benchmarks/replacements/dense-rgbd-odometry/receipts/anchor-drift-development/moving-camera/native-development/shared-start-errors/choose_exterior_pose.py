"""Choose between two independently replayed range hypotheses using the same earlier issued gauge."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from check_ray_segments import pixel_residual
from exterior_depth_audit import sha


def compare(root, packet):
    files = [root/name for name in ("issued.json.gz", "exterior-replay.json.gz", "matches.json.gz")]
    primary, alternative, matches = [json.loads(gzip.decompress(p.read_bytes())) for p in files]
    if sha(packet) != matches["archive_sha256"] or sha(packet) != primary["archive_sha256"]:
        raise ValueError("incorrect original observation")
    for key in ("implementation", "target", "frames", "gpu", "host_boot_sha256"):
        if primary[key] != alternative[key]:
            raise ValueError(f"unmatched {key}")
    if primary["target"] != matches["target"] or primary["poses"][0] != alternative["poses"][0]:
        raise ValueError("unmatched target or initial gauge")
    with ZipFile(packet) as source:
        k = np.asarray(json.loads(source.read("camera.json"))["intrinsics"])
    groups = defaultdict(list)
    for edge in matches["edges"]:
        if not 0 <= edge["source"] < edge["target"] < primary["frames"]:
            raise ValueError("noncausal source")
        groups[edge["target"]].append(edge)
    poses, diagnostics, decisions = [], [], []
    for i, (first, second) in enumerate(zip(primary["poses"], alternative["poses"], strict=True)):
        votes = [[], []]
        if first is not None and second is not None and first != second:
            for edge in groups[i]:
                j = edge["source"]
                if poses[j] is None:
                    continue
                uv = np.asarray(edge["pixels"]).reshape(-1, 4)
                a, b = uv[:,:2], uv[:,2:]
                x, y = np.rint(a).astype(int).T
                fold = (x//7 + 2*(y//7)) % 4 == 0
                if min(fold.sum(), (~fold).sum()) < 6:
                    continue
                fractions = []
                for pose in (first, second):
                    motion = np.asarray(pose) @ np.linalg.inv(poses[j])
                    errors = [pixel_residual(motion,k,a,b), pixel_residual(np.linalg.inv(motion),k,b,a)]
                    fractions.append([float((err[side] > 2.5).mean()) for err in errors for side in (fold,~fold)])
                for arm in (0, 1):
                    if max(fractions[arm]) <= .2 and min(fractions[1-arm]) >= .8:
                        votes[arm].append(j)
                diagnostics.append(dict(frame=i, source=j, incompatible=fractions))
        if votes[1] and not votes[0]:
            poses.append(second)
            decisions.append(dict(frame=i, sources=votes[1]))
        else:
            poses.append(first)
    return dict(poses=poses, decisions=decisions, diagnostics=diagnostics, source_sha256={p.name:sha(p) for p in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("packet",type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.root,args.packet),allow_nan=False))
