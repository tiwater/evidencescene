"""Compare full CPU/CUDA YCB SDK replays with their checksum-bound native reference."""

import json
from pathlib import Path
import numpy as np
from qualify import YCB_SPEC_BY_ID
from summarize_qualification import aggregate


def main():
    root = Path(__file__).resolve().parent / "receipts"
    out = {}
    for mode in ("reference", "generated"):
        deltas = {}
        for seq in YCB_SPEC_BY_ID:
            records = [
                json.loads((root / arm / mode / seq / "score.json").read_text())
                for arm in ("sdk-cpu-paired", "sdk-cuda-edges")
            ]
            cpu, cuda = records
            for key in (
                "decoded_inputs_sha256",
                "mesh_sha256",
                "baseline_sha256",
                "bundletrack",
            ):
                if cpu[key] != cuda[key]:
                    raise ValueError(f"unpaired {key} for {mode}/{seq}")
            deltas[seq] = cuda["candidate"]["auc"] - cpu["candidate"]["auc"]
        cpu = aggregate(root, "sdk-cpu-paired", mode)
        gpu = aggregate(root, "sdk-cuda-edges", mode)
        out[mode] = dict(
            cpu=cpu["candidate"],
            cuda=gpu["candidate"],
            archived_bundletrack_cuda=gpu["bundletrack"],
            cuda_wins_vs_bundletrack=gpu["sequence_wins"],
            object_cluster_interval=gpu["paired_delta_object_bootstrap_percentile_95"],
            cuda_minus_cpu_auc=deltas,
            largest_absolute_auc_change=max(map(abs, deltas.values())),
            mean_auc_change=float(np.mean(list(deltas.values()))),
        )
    for dataset in ("laval", "dex"):
        cpu_dir = root / "sdk-edges" / dataset
        for path in (root / "sdk-cuda-edges" / dataset).glob("*/score.json"):
            cuda_score = json.loads(path.read_text())
            cpu_score = json.loads(
                (cpu_dir / path.parent.name / "score.json").read_text()
            )
            for key in cuda_score:
                if key.endswith("_sha256") and cuda_score[key] != cpu_score[key]:
                    raise ValueError(f"unpaired {key} for {dataset}/{path.parent.name}")
        cuda = aggregate(root, "sdk-cuda-edges", dataset)
        out[dataset] = dict(
            archived_sdk_cpu=aggregate(root, "sdk-edges", dataset)["candidate"],
            cuda=cuda["candidate"],
            archived_bundletrack_cuda=cuda["bundletrack"],
            cuda_wins_vs_bundletrack=cuda["sequence_wins"],
        )
    (root / "cuda-device-comparison.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
