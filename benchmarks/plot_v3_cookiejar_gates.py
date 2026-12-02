"""Compare paired CPU trajectories against Vicon at every Cookiejar frame."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks/competitors/2026-11-21-public-suite"))
from evidencescene.metrics.pose_metrics import align_initial_gauge
from suite_common import laval_vicon_to_opencv
from rescore_laval_poses import validate_trajectories


def plot(truth_file):
    receipt = json.loads(
        (ROOT / "docs/benchmarks/v3-laval-fresh-scores.json").read_text()
    )["cookiejar"]
    pose_file = (
        ROOT / "benchmarks/receipts/v3-phase0/laval-2x2-poses/cookiejar/poses.json"
    )
    for path in (pose_file, truth_file):
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == receipt["inputs_sha256"][path.name]
        )
    truth = np.array(
        [laval_vicon_to_opencv(p) for p in np.load(truth_file).reshape(-1, 4, 4)]
    )
    poses = validate_trajectories(
        "cookiejar", json.loads(pose_file.read_text()), len(truth)
    )
    fig, axes = plt.subplots(
        3, 1, sharex=True, figsize=(7, 3.8), height_ratios=[2, 2, 0.64]
    )
    fig.subplots_adjust(left=0.15, right=0.98, top=0.89, bottom=0.24, hspace=0.21)
    states = []
    colors = ["#985332", "#00767b"]
    frames = np.arange(1, len(truth))
    for gate, color in zip(("gate_off", "gate_on"), colors):
        estimates = poses[gate]
        available = np.array([p is not None for p in estimates[1:]])
        fitted = np.array(
            [p for p in estimates[1:] if p is not None]
        ) @ align_initial_gauge(estimates[0], truth[0])
        ref = truth[1:][available]
        mm = np.linalg.norm(fitted[:, :3, 3] - ref[:, :3, 3], axis=1) * 1000
        cosine = (np.einsum("nij,nij->n", fitted[:, :3, :3], ref[:, :3, :3]) - 1) / 2
        deg = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        state = np.zeros(len(frames), dtype=int)
        state[available] = 1 + ((mm <= 10) & (deg <= 10)).astype(int)
        score = receipt["scores"][gate]
        assert (
            available.sum() == score["committed_avail"]
            and (state == 2).sum() == score["strict_10mm_10deg"]
        )
        states.append(state)
        for ax, values in zip(axes, (mm, deg)):
            y = np.full(len(frames), np.nan)
            y[available] = values
            ax.plot(frames, y, color=color, lw=0.95, marker=".", ms=1.8)
    for ax, label in zip(axes, ("Translation\nerror (mm)", "Rotation\nerror (°)")):
        ax.axhline(10, c="#4c575e", ls="--", lw=0.8)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        ax.set_ylim(bottom=0)
    levels = ["#dddddd", "#806399", "#16775b"]
    axes[2].imshow(
        states,
        aspect="auto",
        interpolation="nearest",
        extent=(0.5, len(frames) + 0.5, 1.5, -0.5),
        cmap=ListedColormap(levels),
        vmin=0,
        vmax=2,
    )
    axes[2].set_yticks([0, 1], ["Gate off", "Gate on"], fontsize=8)
    axes[2].set_xlabel("Frame after initialization", fontsize=9)
    axes[2].tick_params(length=2, labelsize=8)
    axes[2].spines[:].set_visible(False)
    fig.legend(
        [Line2D([], [], color=c) for c in colors]
        + [Line2D([], [], color="#4c575e", ls="--")],
        ["Gate off", "Gate on", "10 mm / 10° threshold"],
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.legend(
        [Patch(color=c) for c in levels],
        ["No pose published", "Outside tolerance", "Both thresholds met"],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    out = ROOT / "docs/architecture/figures"
    for suffix in ("svg", "pdf"):
        fig.savefig(
            out / f"cookiejar-gates.{suffix}", metadata={"Creator": "EvidenceScene"}
        )
    p = out / "cookiejar-gates.svg"
    p.write_text("\n".join(l.rstrip() for l in p.read_text().splitlines()) + "\n")
    a, b = np.array(states) == 2
    print(
        "Paired passes: both, off only, on only",
        (a & b).sum(),
        (a & ~b).sum(),
        (~a & b).sum(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth_file", type=Path)
    plot(parser.parse_args().truth_file)
