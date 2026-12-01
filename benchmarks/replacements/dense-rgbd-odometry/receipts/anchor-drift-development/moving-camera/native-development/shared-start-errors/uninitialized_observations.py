"""Measure visible target pixels and native ranges on every wholly unissued development track."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from zipfile import ZipFile

import cv2
import numpy as np

from changed_dex_errors import DEV
from cache_dex_s0 import digest
from replay_dex_observations import decode
from score_metric_challenges import catalog_inputs


def examine(cache):
    cv2.setNumThreads(1)
    folder = DEV / "reachable-development"
    summary = json.loads((folder / "dex.json").read_bytes())
    catalog = catalog_inputs()
    results = []
    with tarfile.open(folder / "dex-trajectories.tar.gz") as archive:
        for r in summary["rows"]:
            if r["candidate"]["published"] > 0:
                continue
            name = "{subject}/{recording}/{camera}/{target}.json.gz".format_map(r)
            blob = archive.extractfile(name).read()
            if sha256(blob).hexdigest() != r["sha256"]:
                raise ValueError("changed trajectory")
            raw = json.loads(gzip.decompress(blob))
            cohort, _ = catalog[r["subject"], r["recording"], r["camera"], r["target"]]
            packet = next((cache / cohort / "inputs").glob("*" + raw["archive_sha256"] + ".zip"))
            if digest(packet) != raw["archive_sha256"]:
                raise ValueError("different input packet")
            frames = []
            with ZipFile(packet) as z:
                for i in range(raw["frames"]):
                    mask = decode(z, f"seg/{i:06d}.png", -1) == r["target"]
                    depth = decode(z, f"depth/{i:06d}.png", -1)
                    frames.append(dict(frame=i, pixels=int(mask.sum()), ranges=int(np.count_nonzero(depth[mask]))))
            results.append(dict(stream=name, archive_sha256=raw["archive_sha256"], frames=frames,
                                sdk_raw_poses=sum(v is not None for v in raw["poses"]),
                                sdk_scored=r["candidate"], native_scored=r["native_t4"]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    print(json.dumps(examine(parser.parse_args().cache), indent=2, allow_nan=False))
