"""Count paired accuracy, availability and severe-error outcomes on complete trajectories."""

import json
from pathlib import Path


def compare(root):
    sources = []
    for pattern, expected in (
        ("sdk-cuda-edges/reference/*/score.json", 9),
        ("sdk-cuda-edges/generated/*/score.json", 9),
        ("sdk-cuda-edges/laval/*/score.json", 3),
        ("sdk-cuda-edges/dex/*/score.json", 3),
        ("sdk-cuda-subject02-mug/score.json", 1),
        ("ycbm-default/cuda/*/score.json", 3),
    ):
        paths = sorted(root.glob(pattern))
        if len(paths) != expected:
            raise ValueError(f"{pattern} contains {len(paths)} scorecards, expected {expected}")
        sources.extend(paths)
    comparisons = {}
    totals = {key: dict(ahead=0, tied=0, behind=0) for key in ("auc", "published", "over90")}
    for path in sources:
        data = json.loads(path.read_text())
        sdk, native = data["candidate"], data["bundletrack"]
        if sdk["denominator"] != native["denominator"]:
            raise ValueError(f"unpaired denominator in {path}")
        row = {}
        for key, counts in totals.items():
            delta = sdk[key] - native[key]
            benefit = -delta if key == "over90" else delta
            counts["ahead" if benefit > 0 else "behind" if benefit < 0 else "tied"] += 1
            row[key] = delta
        comparisons[path.relative_to(root).as_posix()] = row
    return dict(counts=totals, sdk_minus_bundletrack=comparisons)


if __name__ == "__main__":
    print(json.dumps(compare(Path(__file__).with_name("receipts")), indent=2))
