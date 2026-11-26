"""Render the three sequence-level streaming odometry results for the paper and site."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
scores = json.loads((root / "benchmarks/receipts/v3/laval-sparse/vicon.json").read_bytes())
fig, ax = plt.subplots(figsize=(6.2, 2.6), constrained_layout=True)
for y, (name, title) in enumerate([("clock-hard", "Clock hard"), ("clock-full", "Clock full"),
                                   ("cookiejar", "Cookiejar")]):
    row = scores[name]["metrics"]
    n = row["denominator_excluding_initial"]
    for offset, field, color, label in (
        (-.17, "available_post_initial_count", "#628caa", "Pose returned"),
        (.17, "strict_10mm_10deg_count", "#954526", "Within 10 mm and 10°"),
    ):
        count = row[field]
        percent = 100 * count / n
        ax.barh(y + offset, percent, height=.27, color=color, label=label if y == 0 else None)
        ax.text(percent + 1.2, y + offset, f"{count}/{n}", va="center", fontsize=8)
ax.set_yticks(range(3), ["Clock hard", "Clock full", "Cookiejar"])
ax.set_xlim(0, 118)
ax.set_ylim(2.5, -.5)
ax.set_xticks(range(0, 101, 25))
ax.set_xlabel("Share of post-initial frames (%)")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)
(root / "papers/figures").mkdir(parents=True, exist_ok=True)
(root / "docs/assets/figures").mkdir(parents=True, exist_ok=True)
fig.savefig(root / "papers/figures/fig_v3_laval_streaming.pdf", metadata={"CreationDate": None})
fig.savefig(root / "docs/assets/figures/fig_v3_laval_streaming.png", dpi=180)
