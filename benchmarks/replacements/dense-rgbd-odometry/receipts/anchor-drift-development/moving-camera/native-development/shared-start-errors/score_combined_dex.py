"""Score same-GPU DexYCB triples on two fixed development subsets and their union."""

from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import yaml
from combined_dex_native import MODES, OUT
from first_output_fallback import PC, aggregate, raw
from live_initialization import digest
from score_transfer import full_score, scoring_data
from test_descriptor_motion import enrollment
from transfer_three_trackers import performance


def summarize(samples, measurements):
    paired = {}
    exp = {a: [] for a in MODES}
    for r in samples:
        for arm in MODES:
            exp[arm].append(measurements[r["stream"]][arm])
    for mode in MODES[:2]:
        subsets = {
            "all": samples,
            "grasped": [r for r in samples if r["grasped"]],
            "other": [r for r in samples if not r["grasped"]],
        }
        paired[mode] = {
            g: aggregate(
                [(r["subject"], r["session"], r[mode], r["combined"]) for r in rows]
            )
            for g, rows in subsets.items()
        }
    perf = {}
    for arm, group in exp.items():
        perf[arm] = dict(
            **performance(group),
            cold_response_p50_p95_s=np.percentile(
                [r["cold_start_to_first_output_s"] for r in group], [50, 95]
            ).tolist(),
            labeled_poses_per_second=sum(r[arm]["published"] for r in samples)
            / sum(d["stream_elapsed_s"] for d in group),
        )
    return dict(paired=paired, performance=perf)


def score(cache, complete):
    sources = [OUT, PC / "combined-dex-native-additional"] if complete else [OUT]
    meta = [json.loads((p / "manifest.json").read_bytes()) for p in sources]
    hashes = [digest(p / "manifest.json") for p in sources]
    index = {r["stream"]: (j, r) for j, m in enumerate(meta) for r in m["tracks"]}
    if len(index) != 30 * len(sources):
        raise ValueError("incomplete or overlapping raw roster")
    historical = PC / "transfer-three-trackers"
    history = {
        r["stream"]: r
        for r in json.loads((historical / "scores.json").read_bytes())["tracks"]
        if "native" in r
    }
    prior = json.loads(
        (PC / "flow-gap-depth/measured/transfer-scores.json").read_bytes()
    )["tracks"]
    prior = {r["stream"]: r for r in prior}
    result = []
    runs = {}
    models = {}
    grasp = {}
    boots = set()
    with ExitStack() as stack:
        archives = [
            stack.enter_context(tarfile.open(p / "trajectories.tar.gz"))
            for p in sources
        ]
        for j, ar in enumerate(archives):
            names = [
                a["member"] for r in meta[j]["tracks"] for a in r["returns"].values()
            ]
            if len(names) != 90 or sorted(ar.getnames()) != sorted(names):
                raise ValueError("incorrect raw members")
        prev = stack.enter_context(
            tarfile.open(historical / "native-trajectories.tar.gz")
        )
        for n, folder, filename, ordinary, ref, _, _ in enrollment(
            cache, "transfer", stack
        ):
            if n not in index:
                continue
            j, r = index[n]
            sub, scene, cam, end = n.split("/")
            obj = int(end.split(".")[0])
            gt, mesh = scoring_data(
                cache, folder, sub, scene, cam, obj, ordinary["frames"], ref, models
            )
            if scene not in grasp:
                with tarfile.open(
                    cache / folder / "data" / sub / (scene + ".tar")
                ) as shard:
                    desc = yaml.safe_load(shard.extractfile("meta.yml"))
                    grasp[scene] = desc["ycb_ids"][desc["ycb_grasp_ind"]]
            out = dict(
                stream=n,
                subject=sub,
                session=scene,
                grasped=obj == grasp[scene],
                panel=j,
                action_sha256=ref["action_sha256"],
                model_sha256=ref["model_sha256"],
            )
            runs[n] = {}
            for m in MODES:
                member = r["returns"][m]
                d = raw(archives[j], member["member"], member["sha256"])
                if d["decoded_inputs_sha256"] != ordinary["decoded_inputs_sha256"] or d[
                    "archive_sha256"
                ] != digest(cache / folder / "inputs" / filename):
                    raise ValueError("different registered inputs")
                boots.add((d["gpu"]["uuid"], d["host_boot_sha256"]))
                runs[n][m] = d
                out[m] = full_score(d["poses"], gt, mesh)
            if out["combined"] != prior[n]["after"]:
                raise ValueError("SDK score differs from independent flow replay")
            if n in history:
                old = raw(prev, n, history[n]["native_sha256"])
                if full_score(old["poses"], gt, mesh) != history[n]["native"]:
                    raise ValueError("historical control score mismatch")
                poses = runs[n]["bundletrack"]["poses"]
                out["native_repeat"] = dict(
                    issuance_differences=sum(
                        (a is None) != (b is None)
                        for a, b in zip(old["poses"], poses, strict=True)
                    ),
                    different_shared_matrices=sum(
                        a is not None and b is not None and a != b
                        for a, b in zip(old["poses"], poses, strict=True)
                    ),
                    old_score=history[n]["native"],
                )
            result.append(out)
    if len(boots) != 1 or len(result) != len(index):
        raise ValueError("different devices or missing scores")
    groups = {"first": summarize([r for r in result if r["panel"] == 0], runs)}
    if complete:
        groups["additional"] = summarize([r for r in result if r["panel"] == 1], runs)
        groups["all"] = summarize(result, runs)
    dest = sources[-1] / "scores.json"
    dest.write_text(
        json.dumps(
            dict(source_manifests=hashes, groups=groups, tracks=result),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for g, v in groups.items():
        print(
            g,
            [
                (
                    m,
                    round(v["paired"][m]["all"]["recording_mean_paired_auc_gain"], 4),
                    [
                        x["published"]
                        for x in v["paired"][m]["all"][
                            "frame_counts_and_rates"
                        ].values()
                    ],
                )
                for m in MODES[:2]
            ],
            flush=True,
        )


if __name__ == "__main__":
    score(Path(sys.argv[1]), sys.argv[2:] == ["complete"])
