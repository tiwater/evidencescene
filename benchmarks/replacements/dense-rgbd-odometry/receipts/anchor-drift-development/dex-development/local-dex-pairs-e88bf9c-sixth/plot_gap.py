"""Plot the opened camera/target stream with the most disagreement about when to emit a pose."""

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from compare_dex_development_accuracy import track
from score_dex_pair import MODELS, polar_so3


def render(data, archived_native, output):
    stats = json.loads((HERE / "coverage.json").read_bytes())
    case = max(
        stats["tracks"],
        key=lambda row: row["frames"]["native_only"] + row["frames"]["sdk_only"],
    )
    s, rec, cam, obj = (case[k] for k in ("subject", "session", "camera", "target"))

    def selected(r):
        return (r["subject"], r["session"], r["camera"], r.get("target", obj)) == (
            s,
            rec,
            cam,
            obj,
        )

    (packet,) = filter(selected, json.loads((data / "plan.json").read_bytes()))
    (local,) = filter(
        selected, json.loads((HERE / "summary.json").read_bytes())["rows"]
    )
    (original,) = filter(
        selected, json.loads((archived_native / "rows.json").read_bytes())
    )
    poses = {}
    with tarfile.open(HERE / "candidate-tracks.tar.gz") as a:
        poses["EvidenceScene"] = track(
            a, f"{s}/{rec}/{cam}/{obj}.json.gz", local["candidate"]["trajectory_sha256"]
        )["poses"]
    with tarfile.open(archived_native / "paired-tracks.tar.gz") as a:
        poses["BundleTrack"] = track(
            a,
            f"results/control/{s}--{rec}--{cam}/{obj}.json.gz",
            original["trajectory_sha256"]["bundletrack"],
        )["poses"]
    mesh = np.loadtxt(data / "models" / MODELS[obj - 1] / "points.xyz")
    center = np.append(mesh.mean(axis=0), 1.0)
    model = np.vstack((mesh.T, np.ones(len(mesh))))
    slot = packet["objects"].index(obj)
    with tarfile.open(data / "data" / s / (rec + ".tar")) as a:
        refs = []
        for i in range(packet["frames"]):
            with np.load(
                io.BytesIO(a.extractfile(f"{cam}/labels_{i:06d}.npz").read()),
                allow_pickle=False,
            ) as label:
                ref = label["pose_y"][slot]
            refs.append(np.vstack((ref, [0, 0, 0, 1])) if ref.any() else None)
    times = np.arange(len(refs))
    aligned = {"Reference": refs}
    for name, raw in poses.items():
        gauge = np.linalg.solve(polar_so3(raw[0]), refs[0])
        aligned[name] = [polar_so3(p) @ gauge if p is not None else None for p in raw]
    different = [
        i
        for i in times
        if (poses["EvidenceScene"][i] is None) != (poses["BundleTrack"][i] is None)
    ]
    one_sided = [i for i in different if poses["EvidenceScene"][i] is None]
    if not one_sided:
        one_sided = different
    chosen = [0, one_sided[len(one_sided) // 2], len(refs) - 1]
    colors = {
        "Reference": "#008579",
        "EvidenceScene": "#2250a4",
        "BundleTrack": "#b94d12",
    }
    markers = {"Reference": "o", "EvidenceScene": "x", "BundleTrack": "+"}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig = plt.figure(figsize=(7.35, 4.75), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=[2.1, 1.7, 0.38], hspace=0.08)
    axlist = []
    with ZipFile(data / "inputs" / packet["filename"]) as z:
        k = np.asarray(json.loads(z.read("camera.json"))["intrinsics"])
        images = []
        all_uv = []
        for i in chosen:
            rgb = np.asarray(Image.open(io.BytesIO(z.read(f"rgb/{i:06d}.jpg"))))
            mask = np.asarray(Image.open(io.BytesIO(z.read(f"seg/{i:06d}.png")))) == obj
            if mask.any():
                y, x = np.where(mask)
                all_uv.extend([[x.min(), y.min()], [x.max(), y.max()]])
            points = {}
            for name, arm in aligned.items():
                if arm[i] is None:
                    continue
                xyz = (arm[i] @ center)[:3]
                pix = k @ xyz
                uv = pix[:2] / pix[2]
                all_uv.append(uv)
                points[name] = uv
            images.append((rgb, mask, points))
        low = np.min(all_uv, axis=0) - 24
        high = np.max(all_uv, axis=0) + 24
        pad = max(0, 1.3 * (high[1] - low[1]) - (high[0] - low[0])) / 2
        low[0] -= pad
        high[0] += pad
        for col, (i, (rgb, mask, points)) in enumerate(
            zip(chosen, images, strict=True)
        ):
            ax = fig.add_subplot(grid[0, col])
            axlist.append(ax)
            ax.imshow(rgb)
            if mask.any():
                ax.contour(mask, levels=[0.5], colors="white", linewidths=0.65)
            for name, (u, v) in points.items():
                style = {
                    "marker": markers[name],
                    "ms": 11,
                    "mew": 2,
                    "mfc": "none",
                    "linestyle": "none",
                }
                ax.plot(u, v, **{**style, "ms": 12.5, "mew": 3.4}, color="white")
                ax.plot(u, v, **style, color=colors[name])
            ax.set(
                xlim=(max(0, low[0]), min(rgb.shape[1], high[0])),
                ylim=(min(rgb.shape[0], high[1]), max(0, low[1])),
            )
            ax.set_title(
                ("Frame 0 · gauge" if i == 0 else f"Frame {i}"), loc="left", fontsize=10
            )
            ax.axis("off")
    chart = fig.add_subplot(grid[1, :])
    errors = {}
    for name in poses:
        series = np.array(
            [
                np.linalg.norm((p[:3] - t[:3]) @ model, axis=0).mean() * 1000
                if p is not None and t is not None
                else np.nan
                for p, t in zip(aligned[name], refs, strict=True)
            ]
        )
        errors[name] = series
        chart.plot(
            times[1:], series[1:], color=colors[name], lw=1.55, label=name, zorder=3
        )
    chart.axhline(100, color="#686d75", ls="--", lw=0.8)
    chart.text(1.0, 101, "100 mm AUC limit", va="bottom", fontsize=7.8, color="#515760")
    chart.set(
        ylabel="ADD (mm)",
        xlim=(0, len(times) - 1),
        ylim=(0, max(110, max(np.nanmax(v) for v in errors.values()) * 1.12)),
    )
    chart.tick_params(axis="x", labelbottom=False, bottom=False)
    chart.spines["bottom"].set_visible(False)
    chart.yaxis.set_major_locator(MaxNLocator(4))
    chart.grid(axis="y", color="#e0e4e8", lw=0.6)
    strip = fig.add_subplot(grid[2, :], sharex=chart)
    for j, name in enumerate(poses):
        strip.scatter(
            times[1:][np.isfinite(errors[name][1:])],
            np.full(np.count_nonzero(np.isfinite(errors[name][1:])), j),
            marker="|",
            s=21,
            color=colors[name],
        )
    strip.set(
        ylim=(-0.7, 1.7),
        yticks=[0, 1],
        yticklabels=["EvidenceScene", "BundleTrack"],
        xlabel="Frame",
    )
    strip.tick_params(axis="y", length=0, labelsize=7)
    strip.spines["left"].set_visible(False)
    handles = [
        Line2D(
            [0],
            [0],
            color=colors[n],
            marker=markers[n],
            mfc="none",
            ls="none",
            ms=8,
            mew=1.5,
            label=n,
        )
        for n in colors
    ]
    fig.legend(
        handles=handles, ncol=3, loc="outside upper center", frameon=False, fontsize=8.5
    )
    fig.savefig(
        output,
        bbox_inches="tight",
        metadata={
            "Title": "Pose publication during a power-drill grasp",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)
    print(rec, cam, MODELS[obj - 1], chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("development_inputs", "archived_native", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(args.development_inputs, args.archived_native, args.output)
