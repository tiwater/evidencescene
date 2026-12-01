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


def compare(scores, trajectories):
    parent = HERE.parent / "first-metric-link/dex-transfer"
    reports = [json.loads(f.read_bytes()) for f in (parent/"scores.json", scores)]
    def index(report):
        return {"{subject}/{recording}/{camera}/{target}.json.gz".format_map(r): r for r in report["rows"]}
    before, after = map(index, reports)
    if len(before) != 202 or before.keys() != after.keys():
        raise ValueError("incomplete opened roster")
    rows = []
    with tarfile.open(parent/"trajectories.tar.gz") as old, tarfile.open(trajectories) as new:
        if any(set(a.getnames()) != before.keys() for a in (old, new)):
            raise ValueError("missing or unexpected archived tracks")
        for name in sorted(before):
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
                all=comparison(after), grasped=comparison([n for n in after if after[n]["grasped"]]),
                frame_totals={k:sum(len(r[k]) if isinstance(r[k],list) else r[k] for r in rows)
                              for k in ("added","lost","altered","same_pose","same_missing")}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("trajectories", type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())),indent=2,allow_nan=False))
