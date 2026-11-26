"""Plot individual process pairs for the shared reconstruction and publication experiments."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
receipts = root / "benchmarks/receipts/v3"
runs = json.loads((receipts / "tabletop-paired.json").read_bytes())["runs"]
writer = [[row["decode_to_publish_p95_ms"] for row in runs[version]] for version in ("v2", "v3")]
cpu = []
for mode in ("duplicated", "shared"):
    paths = sorted((receipts / "shared-computation").glob(f"{mode}-*.json"))
    cpu.append([1000 * json.loads(p.read_bytes())["process_cpu_s"] for p in paths])

fig, axes = plt.subplots(1, 2, figsize=(7.1, 3), constrained_layout=True)
for ax, series, labels, title, units, precision in (
    (axes[0], cpu, ("Duplicated", "Shared"), "Reconstruction for two readers", "Process CPU time (ms)", 0),
    (axes[1], writer, ("v2.8 owner", "v3 scene"), "Publishing a revision", "Writer p95 (ms)", 2),
):
    values = np.asarray(series)
    if values.shape != (2, 5):
        raise ValueError("Expected five paired processes in each experiment")
    ax.plot([0, 1], values, color="#7390a4", lw=1, marker="o", ms=3, alpha=.8)
    medians = np.median(values, axis=1)
    for x, val in enumerate(medians):
        ax.scatter(x, val, marker="D", color="#983e18", s=30, zorder=3)
        ax.annotate(f"{val:.{precision}f}", (x, val), xytext=(-7 if x == 0 else 7, 0),
                    textcoords="offset points", va="center", ha="right" if x == 0 else "left",
                    fontsize=9, color="#763014")
    ax.set_xlim(-.46, 1.46)
    ax.set_xticks([0, 1], labels)
    ax.set_ylim(0, max(values.ravel()) * 1.10)
    ax.set_ylabel(units)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
(root / "papers/figures").mkdir(parents=True, exist_ok=True)
(root / "docs/assets/figures").mkdir(parents=True, exist_ok=True)
fig.savefig(root / "papers/figures/fig_v3_shared_publication.pdf", metadata={"CreationDate": None})
fig.savefig(root / "docs/assets/figures/fig_v3_shared_publication.png", dpi=180)
