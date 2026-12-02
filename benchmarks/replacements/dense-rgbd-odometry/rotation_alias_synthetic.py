"""Probe competing RGB-D poses under controlled roll and partial appearance aliasing."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from competing_pose_probe import assess
from evidencescene.primitives.bundletrack_live_input import RegisteredBundleTrackInput
from evidencescene.tracking import MultiviewRgbdBackend


def observation(seed, variant):
    rng = np.random.default_rng(seed)
    y, x = np.indices((129, 129))
    mask = (x - 64) ** 2 + (y - 64) ** 2 < 51**2
    raw = rng.integers(0, 256, mask.shape, np.uint8)
    gray = np.where(y < 64, raw, raw[::-1, ::-1])
    gray[64] = 127
    gray[~mask] = 0
    depth = np.where(mask, 650, 0).astype(np.uint16)
    patch = (x - 85) ** 2 + (y - 60) ** 2 < 14**2
    if variant in ("color", "both"):
        gray[patch] = rng.integers(0, 256, int(patch.sum()), np.uint8)
    if variant in ("depth", "both"):
        depth[patch] -= 20
    return gray, depth, mask


def run(seed, variant, angle, device, noisy=False, tilted=False):
    gray, depth, mask = observation(seed, variant)
    k = np.array([[270.0, 0, 64], [0, 270.0, 64], [0, 0, 1.0]])
    warp = cv2.getRotationMatrix2D((64, 64), angle, 1.0)

    def rotate(array, method):
        return cv2.warpAffine(array, warp, gray.shape[::-1], flags=method)

    pair = [
        (gray, depth, mask),
        (
            rotate(gray, cv2.INTER_LINEAR),
            rotate(depth, cv2.INTER_NEAREST),
            rotate(mask.astype(np.uint8), cv2.INTER_NEAREST).astype(bool),
        ),
    ]
    truth = np.eye(3)
    truth[:2, :2] = warp[:2, :2]
    origin = np.array([0.0, 0.0, 0.65])
    center = origin
    if tilted:
        # Intersect rays with a transformed physical plane and resample its
        # original texture. Both supported variants have exactly planar depth.
        if variant not in ("color", "symmetric"):
            raise ValueError("tilted stress uses planar targets")
        tilt = cv2.Rodrigues(np.deg2rad([19.0, -11.0, 0.0]))[0]
        truth = tilt @ truth
        center = origin + [0.012, -0.009, 0.025]
        y, x = np.indices(mask.shape)
        rays = np.stack(((x - 64) / 270, (y - 64) / 270, np.ones_like(x)), axis=-1)
        normal = truth[:, 2]
        z = (center @ normal) / (rays @ normal)
        local = (z[:, :, None] * rays - center) @ truth
        uv = (local[:, :, :2] * (270 / 0.65) + 64).astype(np.float32)
        region = cv2.remap(mask.astype(np.uint8), uv, None, cv2.INTER_NEAREST).astype(
            bool
        )
        region[:, :39] = False
        image = cv2.remap(gray, uv, None, cv2.INTER_LINEAR)
        image[~region] = 0
        pair[1] = (
            image,
            np.where(region, np.rint(1000 * z), 0).astype(np.uint16),
            region,
        )
    if noisy:
        rng = np.random.default_rng(seed + 4096)
        for index, (image, mm, region) in enumerate(pair):
            image = np.clip(
                np.rint(image + rng.normal(0, 2, image.shape)), 0, 255
            ).astype(np.uint8)
            mm = np.where(region, np.rint(mm + rng.normal(0, 1, mm.shape)), 0).astype(
                np.uint16
            )
            pair[index] = image, mm, region
    digest = hashlib.sha256(k.tobytes())
    backend = MultiviewRgbdBackend(device=device, verify_pose=True)
    cv2.setRNGSeed(0)
    try:
        for step, (image, mm, region) in enumerate(pair, 1):
            rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            for arr in (rgb, mm, region):
                digest.update(arr)
            frame = RegisteredBundleTrackInput(
                ("lab", 0, "cam", 0, "rgb", "rgbd", "item"),
                step,
                step,
                rgb,
                mm,
                region,
                k,
                str(step),
            )
            row = backend.track_registered(frame)
            if step == 1:
                assert row["camera_from_object"] is not None
    finally:
        backend.close()
    primary = row["camera_from_object"]
    metric = [(im, mm * 0.001, m) for im, mm, m in pair]
    # This diagnostic only challenges a returned pose. The hypothesis generator
    # receives the images, calibration and estimate, without procedural labels.
    if primary is None:
        best, status, proposals = None, "primary_missing", 0
    else:
        best, status, proposals = assess(*metric, k, np.asarray(primary))

    def error(pose):
        if pose is None:
            return None
        return float(
            np.rad2deg(
                np.arccos(
                    np.clip(
                        (np.trace(np.asarray(pose)[:3, :3].T @ truth) - 1) / 2, -1, 1
                    )
                )
            )
        )

    return dict(
        seed=seed,
        variant=variant,
        roll_deg=angle,
        input_sha256=digest.hexdigest(),
        primary=primary,
        primary_error_deg=error(primary),
        witness=row["appearance_depth_check"],
        probe_status=status,
        probe_pose=None if best is None else best.tolist(),
        probe_error_deg=error(best),
        primary_center_error_mm=None
        if primary is None
        else float(
            1000
            * np.linalg.norm(
                np.asarray(primary)[:3, :3] @ origin
                + np.asarray(primary)[:3, 3]
                - center
            )
        ),
        probe_center_error_mm=None
        if best is None
        else float(1000 * np.linalg.norm(best[:3, :3] @ origin + best[:3, 3] - center)),
        proposals=proposals,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--noise-stress",
        action="store_true",
        help="use fresh seeds and angles with independent per-frame image and depth noise",
    )
    parser.add_argument(
        "--tilted-stress",
        action="store_true",
        help="use unseen seeds, an oblique plane and partial occlusion",
    )
    args = parser.parse_args()
    if args.tilted_stress and args.noise_stress:
        parser.error("choose one stress condition")
    cv2.setNumThreads(1)
    seeds, angles = range(3), (0, 15, 90, 135, 180)
    variants = ("symmetric", "color", "depth", "both")
    if args.noise_stress:
        seeds, angles = (37, 73, 109), (0, 27, 83, 121, 177)
    if args.tilted_stress:
        seeds, angles = (401, 402, 403, 404), (-159, -71, -13, 0, 51, 117)
        variants = ("symmetric", "color")
    rows = [
        run(
            seed,
            variant,
            angle,
            args.device,
            noisy=args.noise_stress or args.tilted_stress,
            tilted=args.tilted_stress,
        )
        for seed in seeds
        for angle in angles
        for variant in variants
    ]
    args.output.write_text(
        json.dumps(
            dict(
                device=args.device,
                noise_stress=args.noise_stress,
                tilted_stress=args.tilted_stress,
                rows=rows,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
