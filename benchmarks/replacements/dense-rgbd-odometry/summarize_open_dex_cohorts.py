"""Combine disjoint opened development recordings using the registered publication statistic."""
import argparse
import json
from pathlib import Path

from cache_dex_s0 import digest
from publication_comparison import publication_comparison


def combine(receipts):
    recordings = set()
    all_pairs, grasped = [], []
    sources = []
    revisions = set()
    registered = 0
    for receipt in receipts:
        report_path = receipt / "archived-native-accuracy.json"
        report = json.loads(report_path.read_bytes())
        revisions.add(report["sdk_revision"])
        local_path = receipt / "summary.json"
        native_path = receipt.parent / report["native_receipt"] / "rows.json"
        sdk = json.loads(local_path.read_bytes())["rows"]
        def key(r):
            return tuple(r[n] for n in ("subject", "session", "camera", "target"))
        native = {key(r):r for r in json.loads(native_path.read_bytes())}
        cohort, pairs = set(), []
        for row in sdk:
            subject, session, camera, obj = key(row)
            if subject.split("-")[-1] not in {"01", "02"}:
                raise ValueError("only opened development subjects are permitted")
            cohort.add((subject, session))
            other = native.pop((subject, session, camera, obj))
            if row["grasped"] != other["grasp_target"]:
                raise ValueError("grasp metadata differs")
            if other["status"] == "scored":
                pair = (subject, session, other["bundletrack"], row["candidate"])
                pairs.append(pair)
                if row["grasped"]:
                    grasped.append(pair)
        if native or len(sdk) != report["registered"] or recordings & cohort:
            raise ValueError("incomplete roster or repeated recording")
        if publication_comparison(pairs,cohort) != report["all"]:
            raise ValueError("input no longer reproduces the archived cohort score")
        recordings.update(cohort)
        all_pairs.extend(pairs)
        sources.append(dict(sdk=receipt.name, native=report["native_receipt"], sdk_summary_sha256=digest(local_path),
                            native_rows_sha256=digest(native_path), paired_comparison_sha256=digest(report_path)))
        registered += len(sdk)
    if len(revisions)!=1:
        raise ValueError("cannot combine different tracker revisions")
    return dict(sdk_revision=revisions.pop(), registered_tracks=registered, recordings=len(recordings), sources=sources,
                all=publication_comparison(all_pairs,recordings), grasped=publication_comparison(grasped,recordings))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("receipts", nargs="+", type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(combine(a.receipts),indent=2)+"\n")
