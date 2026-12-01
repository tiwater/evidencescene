"""Test a public first-image constraint on the already frozen sparse-initialization handoff."""

import json
from pathlib import Path
import sys
import tarfile

import cv2
import numpy as np
from PIL import Image
from first_view_descriptors import errors as reprojection, estimate
from initialization_transfer import OUT as TRANSFER
from live_gauge_handoff import OUT as MEASURED
from live_initialization import DEV_SOURCES, OUT as INITIAL, digest, raw
from publication_comparison import publication_comparison
from score_ycbm_common_start import compare_track, read_meshes, read_references
from shared_material_reach import consistent


def load_image(folder, i, object_id):
    stem = f"{i:06d}"

    def im(suffix):
        with Image.open(folder / (stem + suffix)) as f:
            return np.asarray(f.convert("RGB") if suffix == ".jpg" else f).copy()

    rgb = im(".jpg")
    mask = im(".seg.png") == object_id
    return (
        rgb,
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
        mask,
        cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)),
    )


def normalized(view):
    rgb, _, mask, interior = view
    pixels = rgb[interior != 0]
    if not len(pixels):
        return view
    low, high = np.percentile(pixels, [10, 90], axis=0)
    rgb = np.rint(np.clip((rgb - low) / np.maximum(high - low, 16), 0, 1) * 255).astype(
        np.uint8
    )
    return rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), mask, interior


def track_points(base, current, pts, depth, normalized_images=False):
    empty = np.empty((0, 2), float)
    if pts is None:
        return empty, empty, np.empty(0)
    opt = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    start = None
    displacement = None
    if normalized_images:
        if not base[2].any() or not current[2].any():
            return empty, empty, np.empty(0)
        displacement = (
            np.mean(np.nonzero(current[2]), axis=1)
            - np.mean(np.nonzero(base[2]), axis=1)
        )[::-1].astype(np.float32)
        start = pts + displacement
        opt["flags"] = cv2.OPTFLOW_USE_INITIAL_FLOW
    q, ok, _ = cv2.calcOpticalFlowPyrLK(base[1], current[1], pts, start, **opt)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(
        current[1],
        base[1],
        q,
        None if displacement is None else q - displacement,
        **opt,
    )
    p = pts[:, 0]
    q = q[:, 0]
    good = (
        (ok[:, 0] != 0)
        & (rev[:, 0] != 0)
        & (np.linalg.norm(back[:, 0] - p, axis=1) < 1.2)
    )
    h, w = current[2].shape
    good &= (
        np.isfinite(q).all(axis=1)
        & (q[:, 0] >= 0)
        & (q[:, 0] <= w - 1)
        & (q[:, 1] >= 0)
        & (q[:, 1] <= h - 1)
    )
    p, q = p[good], q[good]
    x, y = np.rint(q).astype(int).T
    u, v = np.rint(p).astype(int).T
    good = (current[3][y, x] > 0) & (
        np.abs(base[0][v, u].astype(int) - current[0][y, x]).max(axis=1) < 45
    )
    p, q = p[good], q[good]
    z = consistent(depth, current[2], q)
    good = z > 0
    return p[good], q[good], z[good]


def propose(folder, obj, primary, alternate, dec, normalized_images):
    cam = json.loads((folder / "_camera_settings.json").read_bytes())[
        "camera_settings"
    ][0]["intrinsic_settings"]
    k = np.array(
        [[cam["fx"], cam.get("s", 0), cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1]]
    )
    (oid,) = [
        x["segmentation_class_id"]
        for x in json.loads((folder / "_object_settings.json").read_bytes())[
            "exported_objects"
        ]
        if x["class"] == obj
    ]
    first = alternate["first_visible"]
    base = load_image(folder, first, oid)
    initial = np.asarray(alternate["poses"][first])
    if normalized_images:
        base = normalized(base)
    pts = cv2.goodFeaturesToTrack(
        base[1], maxCorners=1200, qualityLevel=0.005, minDistance=3, mask=base[3]
    )
    original = np.array(dec["offset"])
    trial = None
    evidence = []
    validations = []
    for witness in dec["witness"]:
        i = witness["frame"]
        current = load_image(folder, i, oid)
        with Image.open(folder / f"{i:06d}.depth.png") as im:
            depth = np.rint(np.asarray(im, dtype=float) / 10).astype(np.uint16)
        if normalized_images:
            current = normalized(current)
        p, q, z = track_points(base, current, pts, depth, normalized_images)
        audit = dict(frame=i, measured_matches=len(z))
        evidence.append(audit)
        if len(z) < 16:
            continue
        arm = np.array(primary["poses"][i])
        observed = initial @ np.linalg.inv(arm @ original)
        if trial is None:
            cv2.setRNGSeed(0)
            reason, fit = estimate(q, p, z, p, k, observed)
            audit["fit"] = reason
            if fit:
                trial = np.linalg.solve(arm, np.linalg.solve(fit["pose"], initial))
            continue
        xyz = (np.column_stack((q, np.ones(len(q)))) @ np.linalg.inv(k).T) * z[:, None]
        scores = []
        for motion in (observed, initial @ np.linalg.inv(arm @ trial)):
            err = np.minimum(reprojection(motion, xyz, p, k), 1e4)
            scores.append(
                dict(
                    median_px=float(np.median(err)), within_two=float(np.mean(err <= 2))
                )
            )
        audit["ordinary"], audit["direct"] = scores
        validations.append(scores)
    accepted = (
        len(validations) >= 3
        and all(
            x[1]["median_px"] <= 1.5 and x[1]["within_two"] >= 0.75 for x in validations
        )
        and np.median([a["median_px"] - b["median_px"] for a, b in validations]) >= 0.5
    )
    return dict(
        verification=dec["frame"],
        offset=trial.tolist() if accepted else None,
        observations=evidence,
    )


def staged(cache, partition, s):
    if partition == "transfer":
        return cache / "ag-r200-init/ycbm-data"
    (data,) = [
        cache / k / "data"
        for k in DEV_SOURCES
        if (cache / k / "data/inputs" / s).is_dir()
    ]
    return data


def evaluate(stage, cache, models, normalized_images=False, scene_repo=None):
    cv2.setNumThreads(1)
    ds = json.loads((INITIAL / "handoff-decisions.json").read_bytes())["decisions"]
    live = {
        r["member"]: r
        for r in json.loads((MEASURED / "measurements.json").read_bytes())["tracks"]
    }
    stem = "exposure-first-view" if normalized_images else "physical-first-view"
    if scene_repo is not None:
        from scene_first_gauge import solver, scene_proposal

        stem = "scene-first-view"
        link_type = solver(scene_repo)
    path = MEASURED / (stem + ".json")
    results = {} if stage == "collect" else json.loads(path.read_bytes())["tracks"]
    truth = {}
    scores = {}
    meshes = {}
    for part, source in (("development", INITIAL), ("transfer", TRANSFER)):
        rows = [
            r
            for r in json.loads((source / "manifest.json").read_bytes())["tracks"]
            if r.get("choice", {}).get("selected") == "alternate"
        ]
        if stage == "score":
            meshes.update(read_meshes(models, {r["object"] for r in rows}))
        with (
            tarfile.open(source / "trajectories.tar.gz") as ar,
            tarfile.open(MEASURED / "trajectories.tar.gz") as ar_live,
        ):
            for r in rows:
                s, o = r["scene"], r["object"]
                c = r.get("condition", "original")
                tag = c + "/" + s + "/" + o
                key = part + "/" + tag
                data = staged(cache, part, s)
                dec = ds[tag] if part == "development" else r["handoff"]
                a, b = [
                    raw(ar, r[arm]["member"], r[arm]["sha256"]) for arm in ("off", "on")
                ]
                if stage == "collect":
                    if scene_repo is not None:
                        results[key] = scene_proposal(
                            data / "inputs" / s,
                            o,
                            a,
                            b,
                            dec,
                            condition=c,
                            link_type=link_type,
                            load_image=load_image,
                        )
                        continue
                    results[key] = propose(
                        data / "inputs" / s, o, a, b, dec, normalized_images
                    )
                    continue
                meta = live[key + ".json.gz"]
                hand = raw(ar_live, meta["member"], meta["sha256"])
                off = results[key]["offset"]
                i = dec["frame"]
                route = (
                    hand["poses"]
                    if off is None
                    else hand["poses"][: i + 1]
                    + [
                        (np.asarray(p) @ off).tolist() if p is not None else None
                        for p in a["poses"][i + 1 :]
                    ]
                )
                if s not in truth:
                    truth[s] = read_references(data / "truth" / s, a["frames"])
                score = compare_track(
                    dict(control=hand["poses"], candidate=route),
                    truth[s][o],
                    a["first_visible"],
                    meshes[o][0],
                )
                scores.setdefault(part + "/" + c, []).append(
                    dict(scene=s, object=o, **score)
                )
    if stage == "collect":
        path.write_text(
            json.dumps(
                dict(
                    manifest_sha256=digest(MEASURED / "measurements.json"),
                    tracks=results,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    else:
        out = {
            k: publication_comparison(
                [
                    (
                        r["scene"],
                        r["scene"],
                        r["primary"]["control"],
                        r["primary"]["candidate"],
                    )
                    for r in rows
                ],
                {(r["scene"], r["scene"]) for r in rows},
            )
            for k, rows in scores.items()
        }
        (MEASURED / (stem + "-scores.json")).write_text(
            json.dumps(
                dict(public_decision_sha256=digest(path), summary=out, tracks=scores),
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    if sys.argv[1] not in ("score", "collect"):
        raise ValueError("unknown stage")
    if sys.argv[4:] not in ([], ["exposure"]) and not (
        len(sys.argv) == 6 and sys.argv[4] == "scene"
    ):
        raise ValueError(
            "expected no variant, exposure, or scene followed by a pinned SDK checkout"
        )
    evaluate(
        sys.argv[1],
        *map(Path, sys.argv[2:4]),
        normalized_images=sys.argv[4:] == ["exposure"],
        scene_repo=Path(sys.argv[5]) if sys.argv[4:5] == ["scene"] else None,
    )
