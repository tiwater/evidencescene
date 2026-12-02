"""Combine the two prespecified cohorts and quantify transfer outside the pitcher diagnostic."""

import argparse
import json
from pathlib import Path

from collect_panel import publication_comparison, scene_group


def compare(rows):
    pairs = [
        (scene_group(r["scene"]), r["scene"], r["control"], r["candidate"])
        for r in rows
        if r["first_visible"] is not None
    ]
    expected = {(scene_group(r["scene"]), r["scene"]) for r in rows}
    report = publication_comparison(pairs, expected)
    counts = report["frame_counts_and_rates"]
    counts["control"] = counts.pop("native")
    report.pop("passes_accuracy_and_reliability_gates")
    return report


def combine(original, remaining, auxiliary):
    packets = sorted(original.glob("*/scores.json"))
    if len(packets) != 10:
        raise ValueError("missing original recording")
    rows = []
    for packet in [*packets, remaining / "scores.json"]:
        rows.extend(json.loads(packet.read_bytes()))
    targets = {(r["scene"], r["object"]) for r in rows}
    scenes = {scene for scene, _ in targets}
    if len(scenes) != 17 or len(targets) != 17 * 21 or len(rows) != len(targets):
        raise ValueError("missing or repeated target")
    report = dict(comparison="paired development SDKs", all_recordings=compare(rows))
    if auxiliary:
        diagnostic = "005_007_010_019_051"
        transfer = [r for r in rows if r["scene"] != diagnostic]
        if len(transfer) != 16 * 21:
            raise ValueError("diagnostic recording missing")
        report["other_sixteen_recordings"] = compare(transfer)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("remaining", type=Path)
    parser.add_argument("--auxiliary", action="store_true")
    print(json.dumps(combine(**vars(parser.parse_args())), indent=2, allow_nan=False))
