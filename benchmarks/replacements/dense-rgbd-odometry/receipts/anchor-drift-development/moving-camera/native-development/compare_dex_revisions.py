"""Pair a whole opened DexYCB panel with the clean SDK and count exact pose changes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from publication_comparison import publication_comparison


def compare(scores, trajectories, parent_scores=None, parent_trajectories=None, grasped_only=False):
    parent = HERE.parent / "first-metric-link/dex-transfer"
    if (parent_scores is None) != (parent_trajectories is None):
        raise ValueError("specify both original scores and trajectories")
    parent_scores = parent_scores or parent/"scores.json"
    parent_trajectories = parent_trajectories or parent/"trajectories.tar.gz"
    reports = [json.loads(f.read_bytes()) for f in (parent_scores, scores)]
    def index(report):
        return {"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r): r for r in report["rows"]}
    before, after = map(index, reports)
    roster = {name for name,r in before.items() if not grasped_only or r["grasped"]}
    canonical = index(json.loads((parent/"scores.json").read_bytes()))
    admitted = {n for n,r in canonical.items() if not grasped_only or r["grasped"]}
    if (set(before) not in (set(canonical), admitted) or roster != admitted
        or len(roster) != (48 if grasped_only else 202) or roster != after.keys()):
        raise ValueError("incomplete opened roster")
    rows = []
    with tarfile.open(parent_trajectories) as old, tarfile.open(trajectories) as new:
        if set(old.getnames()) != before.keys() or set(new.getnames()) != roster:
            raise ValueError("missing or unexpected archived tracks")
        for name in sorted(roster):
            packets = []
            for arm, archive in ((before, old), (after, new)):
                blob = archive.extractfile(name).read()
                if hashlib.sha256(blob).hexdigest() != arm[name]["sha256"]:
                    raise ValueError("trajectory digest differs from independently scored one")
                packets.append(json.loads(gzip.decompress(blob)))
            p, q = packets
            if any(p[k] != q[k] for k in ("gpu", "host_boot_sha256", "decoded_inputs_sha256",
                                          "archive_sha256", "target", "frames")):
                raise ValueError("different development observations or hardware")
            if before[name]["native_t4"] != after[name]["native_t4"]:
                raise ValueError("different native comparator")
            kinds = dict(added=[], lost=[], altered=[], same_pose=0, same_missing=0)
            for i,(a,b) in enumerate(zip(p["poses"], q["poses"], strict=True)):
                if a is None and b is None:
                    kinds["same_missing"] += 1
                elif b is None:
                    kinds["lost"].append(i)
                elif a is None:
                    kinds["added"].append(i)
                elif np.asarray(a,dtype="<f8").tobytes() == np.asarray(b,dtype="<f8").tobytes():
                    kinds["same_pose"] += 1
                else:
                    kinds["altered"].append(i)
            rows.append(dict(stream=name, **kinds))
    def comparison(names):
        pairs = [(after[n]["subject"], after[n]["recording"], before[n]["candidate"], after[n]["candidate"])
                 for n in names]
        report = publication_comparison(pairs, {(s, r) for s, r, _, _ in pairs})
        report["frame_counts_and_rates"]["parent"] = report["frame_counts_and_rates"].pop("native")
        report.pop("passes_accuracy_and_reliability_gates",None)
        return report
    return dict(parent=reports[0]["candidate"], candidate=reports[1]["candidate"],
                **({} if grasped_only else dict(all=comparison(after))), grasped=comparison([n for n in after if after[n]["grasped"]]),
                frame_totals={k:sum(len(r[k]) if isinstance(r[k],list) else r[k] for r in rows)
                              for k in ("added","lost","altered","same_pose","same_missing")}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("trajectories", type=Path)
    parser.add_argument("--parent-scores", type=Path)
    parser.add_argument("--parent-trajectories", type=Path)
    parser.add_argument("--grasped-only", action="store_true")
    print(json.dumps(compare(**vars(parser.parse_args())),indent=2,allow_nan=False))
