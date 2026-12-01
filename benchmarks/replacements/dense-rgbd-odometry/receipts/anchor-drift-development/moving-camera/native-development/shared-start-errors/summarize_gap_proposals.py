"""Audit unique new scored outputs and recording concentration across the opened panels."""

import gzip
import json
from pathlib import Path

from first_output_fallback import PC

METHODS = [
    "flow-gap-depth/measured",
    "wide-baseline-gaps/two-ended",
    "wide-baseline-gaps/two-sources",
    "multiview-gap-map/measured",
    "multiview-gap-map/triangulated",
    "multiview-gap-map/pooled",
    "local-rgbd-gap-graph/direct",
    "local-rgbd-gap-graph/graph",
    "temporal-gap-landmarks/foreground",
    "temporal-gap-landmarks/contact",
    "oriented-gap-flow/one-angle",
    "oriented-gap-flow/confirmed",
]


def run():
    import hashlib

    matched = {
        r["stream"]
        for r in json.loads((PC / "transfer-three-trackers/scores.json").read_bytes())[
            "tracks"
        ]
        if "native" in r
    }
    sets = {}
    results = {}
    hashes = {}
    for method in METHODS:
        samples = {}
        panels = {}
        for group in ("transfer", "grasped", "remaining"):
            scores = PC / method / (group + "-scores.json")
            doc = json.loads(scores.read_bytes())
            public = PC / method / (group + "-decisions.json.gz")
            if hashlib.sha256(public.read_bytes()).hexdigest() != doc["public_sha256"]:
                raise ValueError("decisions differ from scoring input")
            sources = {
                r["stream"]: r
                for r in json.loads(gzip.decompress(public.read_bytes()))["tracks"]
            }
            for r in doc["tracks"]:
                stream = r["stream"]
                emitted = {
                    e["frame"]
                    for e in sources[stream]["events"]
                    if e["result"] == "supplement"
                }
                if emitted != {x["frame"] for x in r["added"]}:
                    raise ValueError("different returned rows")
                for item in r["added"]:
                    if item["score"] is None:
                        continue
                    key = (stream, item["frame"])
                    if key in samples:
                        raise ValueError("overlapping open partitions")
                    samples[key] = item["score"]
                    panels[key] = group
            hashes[method + "/" + group] = doc["public_sha256"]
        baseline = set(sets[METHODS[0]]) if sets else set(samples)

        def stats(keys):
            return dict(
                scored=len(keys),
                native_matched_extra=sum(n in matched for n, i in keys),
                absent_from_original_flow=sum(k not in baseline for k in keys),
                unique_native_matched_extra=sum(
                    k not in baseline and k[0] in matched for k in keys
                ),
                subjects=len({n.split("/")[0] for n, i in keys}),
                recordings=len({tuple(n.split("/")[:2]) for n, i in keys}),
                worst_angle_deg=max(
                    (samples[k]["angle_deg"] for k in keys), default=None
                ),
                above45=sum(samples[k]["angle_deg"] > 45 for k in keys),
                above90=sum(samples[k]["angle_deg"] > 90 for k in keys),
            )

        sets[method] = samples
        results[method] = dict(
            all=stats(samples),
            groups={
                g: stats([k for k in samples if panels[k] == g])
                for g in ("grasped", "remaining", "transfer")
            },
        )
    base = set(sets[METHODS[0]])
    union = set().union(*(s.keys() for s in sets.values()))
    additions = []
    for k in sorted(union - base):
        choices = {m: s[k] for m, s in sets.items() if k in s}
        additions.append(
            dict(
                stream=k[0],
                frame=k[1],
                extra_matched=k[0] in matched,
                estimates=choices,
            )
        )
    root = PC / "wide-baseline-gaps"
    (root / "cross-method-audit.json").write_text(
        json.dumps(
            dict(
                hashes=hashes,
                summary=results,
                unique_scored_frames=len(union),
                beyond_flow=additions,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(
        "all distinct",
        len(union),
        "new beyond flow",
        len(additions),
        "new matched extra",
        sum(r["extra_matched"] for r in additions),
    )


if __name__ == "__main__":
    run()
