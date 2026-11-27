"""Render the paper's measured examples and conceptual plates to SVG and PDF."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "papers/figures/architecture-sources"
OUT = ROOT / "docs/architecture/figures"
INK, TEAL, AMBER, MUTED = "#162e39", "#0b6b6c", "#e2a137", "#48616b"
plt.rcParams.update(
    {"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42}
)


def text(fig, x, y, value, size=9, color=INK, **kwargs):
    fig.text(x, y, value, fontsize=size, color=color, va="center", **kwargs)


def picture(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.set_axis_off()
    return ax


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=240, facecolor="white")
    svg = OUT / f"{stem}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def illustrated(stem, jpeg, headings, descriptions):
    fig = plt.figure(figsize=(7, 2.92))
    ax = picture(fig, [0.012, 0.25, 0.976, 0.73])
    ax.imshow(Image.open(ART / jpeg))
    for j, (title, description) in enumerate(zip(headings, descriptions)):
        x = (j + 0.5) / 3
        text(fig, x, 0.18, title, 11.7, TEAL, ha="center", weight="bold")
        text(fig, x, 0.063, description, 8.5, ha="center", linespacing=1.2)
    save(fig, stem)


def overview(laval):
    receipt = json.loads(
        (ROOT / "docs/assets/examples/cookiejar-revision-1.json").read_text()
    )
    frame = receipt["observation_ns"]
    rgb = np.asarray(Image.open(laval / f"sample/{frame}.png").convert("RGB"))
    with np.load(laval / f"sam-owner/masks/{frame:06d}.npz") as data:
        mask, depth = data["mask"].astype(bool), data["depth_mm"] * 0.001
    intr = json.loads((laval / "sample/camera.json").read_text())
    fx, fy, cx, cy = [intr[k] for k in ("focalX", "focalY", "centerX", "centerY")]
    ply = (ROOT / "docs/assets/examples/cookiejar-revision-1.ply").read_text()
    vertices = np.array(
        [line.split() for line in ply.split("end_header\n")[1].splitlines()], float
    )
    assert len(vertices) == receipt["vertex_count"]
    fig = plt.figure(figsize=(7, 2.89))
    for x, title in (
        (0.015, "Recorded observation"),
        (0.344, "Geometry view"),
        (0.690, "Spatial API"),
    ):
        text(fig, x, 0.92, title, 11, weight="bold")

    ax = picture(fig, [0.015, 0.23, 0.30, 0.58])
    ax.imshow(rgb)
    y, x = np.nonzero(mask)
    mid_x, mid_y = np.mean([x.min(), x.max()]), np.mean([y.min(), y.max()])
    ax.contour(mask, levels=[0.5], colors=["#74f1dc"], linewidths=0.85)
    ax.set_xlim(mid_x - 173, mid_x + 173)
    ax.set_ylim(mid_y + 144, mid_y - 144)
    ax.set_aspect("auto")

    # Context points come from this depth frame. Only the highlighted PLY
    # vertices are the geometry returned in the archived graph publication.
    v, u = np.nonzero(mask & (depth > 0))
    z = depth[v, u]
    xyz = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    center = np.median(xyz, axis=0)
    angle = np.deg2rad(-25)

    def project(p):
        x, y, z = (p - center).T
        return x * np.cos(angle) + z * np.sin(angle), -y + 0.18 * z

    px, py = project(xyz)
    vx, vy = project(vertices)
    ax = picture(fig, [0.330, 0.215, 0.330, 0.61])
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0,rounding_size=0.045",
            transform=ax.transAxes,
            fc="#f0f5f4",
            ec="none",
            zorder=-1,
        )
    )
    lo, hi = np.quantile(z, [0.01, 0.99])
    keep = (z >= lo) & (z <= hi)
    ax.scatter(
        px[keep],
        py[keep],
        s=0.47,
        c=rgb[v[keep], u[keep]] / 255,
        alpha=0.62,
        linewidths=0,
        rasterized=True,
    )
    ax.scatter(vx, vy, s=23, c=AMBER, edgecolors=INK, linewidths=0.65, zorder=3)
    ax.set_xlim(-0.105, 0.105)
    ax.set_ylim(-0.073, 0.073)
    ax.set_aspect("equal", adjustable="datalim")
    text(fig, 0.015, 0.145, f"Laval Cookiejar · frame {frame}", 8.2, MUTED)
    text(fig, 0.343, 0.145, f"Gold = {len(vertices)} published vertices", 8.2, MUTED)
    entries = [
        ("entity", receipt["entity_id"]),
        ("revision", receipt["cursor"]["revision"]),
        ("pose rank", receipt["marginal_pose_rank"]),
        ("vertices", receipt["vertex_count"]),
        ("category", receipt["category"]["status"]),
    ]
    for j, (k, value) in enumerate(entries):
        row = 0.743 - j * 0.108
        text(fig, 0.69, row, k, 8.6, MUTED)
        text(
            fig,
            0.981,
            row,
            str(value),
            9.6,
            TEAL,
            ha="right",
            family="DejaVu Sans Mono",
            weight="bold",
        )
    text(
        fig,
        0.69,
        0.145,
        "Source  " + receipt["pose_observation"][:10] + "…",
        8.2,
        MUTED,
    )
    save(fig, "unified-state")


def lineage():
    rows = json.loads(
        (ROOT / "benchmarks/receipts/v3/so101-planning.json").read_text()
    )["rows"]
    projections = json.loads((ART / "projections.json").read_text())
    fig = plt.figure(figsize=(7, 3.15))
    for j, (policy, title, color) in enumerate(
        (
            ("cached", "Cached command", "#ae4e31"),
            ("dependencies", "Dependency-aware replan", TEAL),
        )
    ):
        x = 0.014 + j * 0.50
        row = next(
            r for r in rows if r["event"] == "change_target" and r["policy"] == policy
        )
        text(fig, x, 0.945, title, 11.6, color, weight="bold")
        ax = picture(fig, [x, 0.235, 0.468, 0.61])
        ax.imshow(Image.open(ART / f"{policy}.jpg"))
        pts = projections[policy]
        gx, gy = pts["goal_m"]
        ex, ey = pts["end_m"]
        ax.plot([gx, ex], [gy, ey], ls="--", color="white", lw=1.5)
        ax.scatter(
            [gx], [gy], s=104, facecolors="none", edgecolors="#8df2e8", linewidths=1.7
        )
        ax.scatter([ex], [ey], s=30, marker="x", color="white", linewidths=1.5)
        ax.set_xlim(135, 665)
        ax.set_ylim(409, 96)
        text(
            fig, x, 0.157, f"{row['error_m'] * 1000:.1f} mm", 13.8, color, weight="bold"
        )
        text(fig, x + 0.183, 0.15, "3D endpoint error", 8.4, MUTED)
    text(fig, 0.014, 0.048, "○  Revised goal", 8.4, TEAL)
    text(fig, 0.23, 0.048, "×  End effector", 8.4, INK)
    text(
        fig,
        0.984,
        0.048,
        "Scripted target change · MuJoCo SO-101",
        8.4,
        MUTED,
        ha="right",
    )
    save(fig, "revision-lineage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cookiejar", type=Path)
    args = parser.parse_args()
    overview(args.cookiejar)
    lineage()
    illustrated(
        "system-boundaries",
        "responsibilities.jpg",
        ["EvidenceScene", "Task orchestrator", "Skill runtime"],
        [
            "Publish the observed pose\nand its supporting evidence.",
            "Choose a target and plan\nan approach in the scene.",
            "Execute the selected skill\non the robot.",
        ],
    )
    illustrated(
        "shared-autonomy",
        "authority.jpg",
        ["Teleoperation", "Assistance", "Autonomous planning"],
        [
            "The operator steers\nusing the geometry view.",
            "An operator selects a surface\npoint for the planner.",
            "The planner queries the state\nand revalidates its target.",
        ],
    )
