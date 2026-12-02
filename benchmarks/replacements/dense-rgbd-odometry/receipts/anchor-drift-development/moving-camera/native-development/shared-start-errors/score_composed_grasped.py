"""Rescore and aggregate all original and transfer grasped-object triples on the shared GPU."""

from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import yaml
from combined_dex_native import MODES, OUT as FIRST
from first_output_fallback import PC, aggregate, raw
from live_initialization import digest
from score_transfer import full_score, scoring_data
from test_descriptor_motion import enrollment
from transfer_three_trackers import performance

OUT = PC / "composed-dex-grasped"


def score(cache):
    old = PC / "combined-dex-native-additional"
    historical = {
        v["stream"]: v
        for v in json.loads((old / "scores.json").read_bytes())["tracks"]
        if v["grasped"]
    }
    prior = {
        r["stream"]: r
        for r in json.loads(
            (PC / "flow-gap-depth/measured/grasped-scores.json").read_bytes()
        )["tracks"]
    }
    rows = []
    timings = {}
    hashes = {}
    boots = set()
    models = {}
    grasp_ids = {}
    with ExitStack() as stack:
        trials = {}
        for path in (OUT, FIRST, old):
            manifest = json.loads((path / "manifest.json").read_bytes())
            hashes[path.name] = digest(path / "manifest.json")
            ar = stack.enter_context(tarfile.open(path / "trajectories.tar.gz"))
            check = [
                v["member"] for t in manifest["tracks"] for v in t["returns"].values()
            ]
            if sorted(ar.getnames()) != sorted(check):
                raise ValueError("different trajectory archive")
            for r in manifest["tracks"]:
                if path != OUT and r["stream"] not in historical:
                    continue
                n = r["stream"]
                if n in trials:
                    raise ValueError("overlapping enrollment")
                trials[n] = ar, r
        for group in ("grasped", "transfer"):
            for n, folder, file, primary, meta, _, sha in enrollment(
                cache, group, stack
            ):
                if n not in trials:
                    continue
                ar, r = trials.pop(n)
                sub, rec, cam, obj = n.split("/")
                target = int(obj.split(".")[0])
                if (sub, rec) not in grasp_ids:
                    with tarfile.open(
                        cache / folder / "data" / sub / (rec + ".tar")
                    ) as actions:
                        m = yaml.safe_load(actions.extractfile("meta.yml"))
                    grasp_ids[sub, rec] = m["ycb_ids"][m["ycb_grasp_ind"]]
                if grasp_ids[sub, rec] != target:
                    raise ValueError("wrong original grasp identity")
                ref, mesh = scoring_data(
                    cache,
                    folder,
                    sub,
                    rec,
                    cam,
                    target,
                    primary["frames"],
                    meta,
                    models,
                )
                row = dict(
                    stream=n,
                    subject=sub,
                    recording=rec,
                    panel=group,
                    reference_sha256=meta["action_sha256"],
                    model_sha256=meta["model_sha256"],
                )
                timings[n] = {}
                for arm in MODES:
                    m = r["returns"][arm]
                    d = raw(ar, m["member"], m["sha256"])
                    if (
                        d["archive_sha256"] != digest(cache / folder / "inputs" / file)
                        or d["decoded_inputs_sha256"]
                        != primary["decoded_inputs_sha256"]
                    ):
                        raise ValueError("different observation stream")
                    boots.add((d["gpu"]["uuid"], d["host_boot_sha256"]))
                    row[arm] = full_score(d["poses"], ref, mesh)
                    timings[n][arm] = d
                    if group == "transfer" and row[arm] != historical[n][arm]:
                        raise ValueError("transfer score changed")
                if group == "grasped" and row["combined"] != prior[n]["after"]:
                    raise ValueError("independent SDK flow decisions differ")
                rows.append(row)
        if (
            trials
            or len(boots) != 1
            or Counter(v["panel"] for v in rows)
            != {"grasped": 48, "transfer": len(historical)}
        ):
            raise ValueError("invalid final roster or GPU identity")
    groups = {}
    for name in ("grasped", "transfer", "all"):
        group = [v for v in rows if name == "all" or v["panel"] == name]
        paired = {
            m: aggregate(
                [(r["subject"], r["recording"], r[m], r["combined"]) for r in group]
            )
            for m in MODES[:2]
        }
        perf = {}
        for m in MODES:
            samples = [timings[r["stream"]][m] for r in group]
            perf[m] = dict(
                **performance(samples),
                first_response_p50_p95_s=np.percentile(
                    [r["cold_start_to_first_output_s"] for r in samples], [50, 95]
                ).tolist(),
            )
        groups[name] = dict(
            tracks=len(group),
            recordings=len({(r["subject"], r["recording"]) for r in group}),
            paired=paired,
            performance=perf,
        )
    result = dict(manifests=hashes, groups=groups, tracks=rows)
    (OUT / "scores.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    score(Path(sys.argv[1]))
