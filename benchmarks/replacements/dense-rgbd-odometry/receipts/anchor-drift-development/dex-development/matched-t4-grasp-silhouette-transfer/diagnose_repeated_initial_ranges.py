"""Diagnostic of repeated registered depth while the first-view appearance stays still."""

from pathlib import Path
from zipfile import ZipFile
import json, tarfile, io
import cv2, numpy as np, yaml
from scipy.spatial import cKDTree
from score_dex_pair import MODELS


def run(data):
    rows = []
    for clip in json.loads((data / "plan.json").read_text()):
        with (
            ZipFile(data / "inputs" / clip["filename"]) as obs,
            tarfile.open(
                data / "data" / clip["subject"] / (clip["session"] + ".tar")
            ) as truth,
        ):

            def read(k, i, ext):
                return cv2.imdecode(
                    np.frombuffer(obs.read(f"{k}/{i:06}.{ext}"), np.uint8), -1
                )

            k = np.array(json.loads(obs.read("camera.json"))["intrinsics"])
            cam = clip["camera"]
            with np.load(
                io.BytesIO(truth.extractfile(cam + "/labels_000000.npz").read())
            ) as f:
                refs = f["pose_y"]
            meta = yaml.safe_load(truth.extractfile("meta.yml"))
            gray = [
                cv2.cvtColor(read("rgb", i, "jpg"), cv2.COLOR_BGR2GRAY).astype(float)
                for i in range(12)
            ]
            seg = [read("seg", i, "png") for i in range(12)]
            depth = [read("depth", i, "png") for i in range(12)]
            for obj in clip["objects"]:
                row = dict(session=clip["session"], camera=cam, target=obj)
                rows.append(row)
                yy, xx = np.nonzero(seg[0] == obj)
                if len(xx) < 24:
                    continue
                masks = []
                values = []
                for i in range(12):
                    now = seg[i] == obj
                    overlap = (now & (seg[0] == obj)).sum() / (
                        now | (seg[0] == obj)
                    ).sum()
                    if (
                        overlap < 0.90
                        or np.median(abs(gray[i][yy, xx] - gray[0][yy, xx])) > 5
                    ):
                        break
                    masks.append(
                        now[yy, xx] & (abs(gray[i][yy, xx] - gray[0][yy, xx]) < 12)
                    )
                    values.append(depth[i][yy, xx])
                row["compatible_prefix"] = len(values)
                if len(values) < 6:
                    continue
                v = np.array(values, dtype=np.int32).T
                m = np.array(masks).T & (v > 0)
                # Count repeated returns within 8 mm per ray, in bounded pixel chunks.
                est = np.zeros(len(xx))
                ok = np.zeros(len(xx), bool)
                for i in range(0, len(xx), 512):
                    a = v[i : i + 512]
                    good = m[i : i + 512]
                    near = (
                        (abs(a[:, :, None] - a[:, None, :]) <= 8)
                        & good[:, :, None]
                        & good[:, None, :]
                    )
                    counts = near.sum(2)
                    best = counts.argmax(1)
                    select = near[np.arange(len(a)), best]
                    enough = (select.sum(1) >= 4) & (select.sum(1) >= 0.7 * good.sum(1))
                    if enough.any():
                        est[i + np.where(enough)[0]] = np.nanmedian(
                            np.where(select[enough], a[enough], np.nan), axis=1
                        )
                        ok[i + np.where(enough)[0]] = True
                ref = refs[meta["ycb_ids"].index(obj)]
                if not ref.any():
                    continue
                mesh = np.loadtxt(data / "models" / MODELS[obj - 1] / "points.xyz")
                v3 = mesh @ ref[:, :3].T + ref[:, 3]
                uv = v3 @ k.T
                tree = cKDTree(uv[:, :2] / uv[:, 2:])
                nb = tree.query_ball_point(np.column_stack([xx, yy]), 1)
                gt = np.array([v3[s, 2].min() * 1000 if s else np.nan for s in nb])
                common = ok & m[:, 0] & np.isfinite(gt)
                row["geometry_checked"] = int(common.sum())
                if common.any():
                    for key, a in [("first_mm", v[:, 0]), ("repeated_mm", est)]:
                        e = abs(a[common] - gt[common])
                        row[key] = dict(
                            p50=float(np.median(e)),
                            p90=float(np.percentile(e, 90)),
                            within10=int((e < 10).sum()),
                        )
    return rows


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.data), indent=2) + "\n")
