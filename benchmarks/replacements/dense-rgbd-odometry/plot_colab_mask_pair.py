"""Show how two registered masks compare on the same T4 reorientation replay."""

import gzip
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qualify import ROOT, YCB_SPEC_BY_ID, default_paths, load_obj_vertices, load_ycb_gt_poses, load_ycb_sequence_stems, polar_so3
from suite_common import read_ycb_mask, ycb_mask_folder
from summarize_cloud_suite import verify_recording


def add_curve(file, truth, vertices):
    rows = json.loads(gzip.decompress(file.read_bytes()))
    estimates = [polar_so3(r["pose"]) if r["status"] == "candidate" else None for r in rows]
    gauge = np.linalg.inv(estimates[0]) @ truth[0]
    errors = np.full(len(rows), np.nan)
    for i, (pose, ref) in enumerate(zip(estimates, truth, strict=True)):
        if pose is not None:
            delta = pose @ gauge - ref
            errors[i] = np.linalg.norm(vertices @ delta[:3, :3].T + delta[:3, 3], axis=1).mean() * 1000
    return errors


def main():
    sequence = "cracker_box_reorient"
    root = Path(__file__).parent / "receipts/colab-ycb-suite"
    paths = default_paths()
    folder = paths["ycb_root"] / sequence
    stems = load_ycb_sequence_stems(folder)
    truth = load_ycb_gt_poses(folder, stems)
    vertices = load_obj_vertices(paths["ycb_root"] / "models" / YCB_SPEC_BY_ID[sequence].mesh_relpath)
    modes = ("reference", "generated")
    rois = [ycb_mask_folder(paths, sequence, mode) for mode in modes]
    colors = ["#007770", "#af4f2b"]
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(7.1, 3.25), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, height_ratios=(1, 1.5))
    for col, i in enumerate(np.rint(np.linspace(0, len(stems)-1, 4)).astype(int)):
        depth = cv2.imread(str(folder / "depth" / (stems[i]+".png")), -1)
        masks = [read_ycb_mask(p, mode, i, stems[i], depth.shape) for p, mode in zip(rois, modes)]
        union = masks[0] | masks[1]
        y, x = np.where(union)
        ys = slice(max(0, y.min()-6), y.max()+7)
        xs = slice(max(0, x.min()-6), x.max()+7)
        ax = fig.add_subplot(grid[0, col])
        roi = np.ma.masked_where(~union | (depth==0), depth)[ys,xs]
        ax.imshow(roi, cmap="Greys", interpolation="nearest")
        for mask, color, line in zip(masks, ("#354a83", "#a21e66"), ("solid", "dashed")):
            ax.contour(mask[ys,xs], levels=[.5], colors=[color], linewidths=.9, linestyles=line)
        ax.set_title(f"Frame {i}   ·   IoU {(masks[0] & masks[1]).sum()/union.sum():.2f}", fontsize=8)
        ax.set_axis_off()
    maximum_error = 0.0
    first = None
    for col, (mode, title) in enumerate(zip(modes, ("Reference mask", "SAM 2 mask"))):
        records, _, boot = verify_recording(root/mode, sequence, mode)
        if col == 0:
            host = boot
        elif boot != host:
            raise ValueError("mask conditions used different VM boots")
        ax = fig.add_subplot(grid[1, 2*col:2*col+2], sharey=first)
        if first is None:
            first = ax
            ax.set_ylabel("ADD (mm)")
        else:
            ax.tick_params(labelleft=False)
        for arm, color, label in zip(("edge-cuda","bundletrack"),colors,("SDK","BundleTrack")):
            errors = add_curve(root/mode/sequence/(arm+"-poses.json.gz"), truth, vertices)
            auc = np.maximum(0, 1-np.nan_to_num(errors[1:], nan=np.inf)/100).mean()
            np.testing.assert_allclose(auc, records[arm]["trajectory"]["auc"], atol=1e-10, rtol=0)
            maximum_error = max(maximum_error, np.nanmax(errors))
            ax.plot(errors, lw=.85, color=color, label=label)
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlim(0,len(stems)-1)
        ax.set_xlabel("Frame")
        ax.grid(axis="y",alpha=.2)
        if col==0:
            ax.legend(frameon=False, fontsize=7, loc="upper left")
    first.set_ylim(0, 1.05*maximum_error)
    fig.savefig(ROOT/"papers/figures/fig_t4_mask_pair.pdf")
    fig.savefig(ROOT/"docs/assets/figures/t4_mask_pair.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
