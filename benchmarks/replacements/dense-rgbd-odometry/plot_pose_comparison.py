"""Plot paired sequence gains and annotated rotation errors for the diagnosed tomato failure."""

import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qualify import (
    ROOT,
    YCB_SPEC_BY_ID,
    default_paths,
    load_ycb_gt_poses,
    load_ycb_sequence_stems,
    polar_so3,
)

HERE = Path(__file__).resolve().parent / "receipts"
EDGE = "#00766f"
BASE = "#445679"
EARLY = "#b57342"


def angles(poses, truth):
    gauge = np.linalg.inv(poses[0]) @ truth[0]
    out = np.full(len(poses), np.nan)
    for i, p in enumerate(poses):
        if p is not None:
            rotation = (p @ gauge)[:3, :3].T @ truth[i][:3, :3]
            out[i] = np.rad2deg(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    return out


def main():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#959ca0",
            "axes.linewidth": 0.55,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1.65]}
    )
    fig.subplots_adjust(left=0.107, right=0.98, bottom=0.2, top=0.83, wspace=0.42)
    names = list(YCB_SPEC_BY_ID)
    y = np.arange(len(names))
    for mode, marker, color, offset in (
        ("reference", "o", BASE, -0.12),
        ("generated", "D", EDGE, 0.12),
    ):
        delta = []
        for name in names:
            data = json.loads((HERE / "edges" / mode / name / "score.json").read_text())
            delta.append(100 * (data["candidate"]["auc"] - data["bundletrack"]["auc"]))
        left.scatter(
            delta,
            y + offset,
            marker=marker,
            color=color,
            s=15,
            label="Reference" if mode == "reference" else "SAM 2",
            zorder=4,
        )
    left.axvline(0, color="#777", lw=0.7)
    left.set_yticks(y, [YCB_SPEC_BY_ID[k].short_label for k in names], fontsize=7)
    left.invert_yaxis()
    left.set_xlabel("ADD AUC difference (points)")
    left.set_title(
        "(a)  Edge-refined CPU − BundleTrack", loc="left", fontsize=8.5, pad=9
    )
    left.legend(
        loc="upper center",
        bbox_to_anchor=(0.43, 1.24),
        fontsize=7,
        frameon=False,
        ncol=2,
        handletextpad=0.15,
        columnspacing=0.6,
    )
    seq = "tomato_soup_can_yalehand0"
    paths = default_paths()
    folder = paths["ycb_root"] / seq
    truth = load_ycb_gt_poses(folder, load_ycb_sequence_stems(folder))
    rows = json.loads(
        (
            paths["run_cache"] / "composed-native/ycb-generated" / seq / "results.json"
        ).read_text()
    )
    baseline = [
        polar_so3(r["pose"])
        if r["status"] == "candidate" and r["pose"] is not None
        else None
        for r in rows
    ]

    def load(arm):
        with gzip.open(HERE / arm / "generated" / seq / "poses.json.gz", "rt") as f:
            return json.load(f)

    for poses, label, color in (
        (load("conditioned"), "Local views", EARLY),
        (baseline, "BundleTrack", BASE),
        (load("edges"), "Edge-refined CPU", EDGE),
    ):
        right.plot(angles(poses, truth), lw=0.95, color=color, label=label)
    right.axhline(90, ls=":", lw=0.7, color="#6b6b6b")
    right.text(9, 92, "90°", fontsize=7, color="#666", va="bottom")
    right.set(
        xlim=(0, len(rows) - 1),
        ylim=(0, 180),
        xlabel="Frame",
        ylabel="Rotation error (degrees)",
    )
    right.set_title("(b)  Tomato can with SAM 2 masks", loc="left", fontsize=8.5, pad=9)
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.24),
        frameon=False,
        fontsize=6.8,
        ncol=3,
        handlelength=1,
        columnspacing=0.65,
    )
    for ax in (left, right):
        ax.tick_params(length=2.5, width=0.55)
        ax.grid(axis="x" if ax is left else "y", lw=0.45, color="#dbe0df", zorder=0)
        ax.set_axisbelow(True)
    fig.savefig(
        ROOT / "papers/figures/fig_paired_cpu_tracking.pdf",
        bbox_inches="tight",
        pad_inches=0.05,
    )
    fig.savefig(
        ROOT / "docs/assets/figures/paired_cpu_tracking.png",
        dpi=180,
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
