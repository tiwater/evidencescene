"""Prepare one immutable private Drive input ZIP per sequence and a separate SDK archive."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_STORED

from qualify import ROOT, default_paths, YCB_SPEC_BY_ID, load_ycb_sequence_stems


def pack(sequence, cache):
    paths = default_paths()
    spec = YCB_SPEC_BY_ID[sequence]
    seq = paths["ycb_root"] / sequence
    stems = load_ycb_sequence_stems(seq)
    members = {}

    def add(key, p):
        members[key] = p

    for category in ("rgb", "depth", "gt_mask"):
        for stem in stems:
            add(f"ycb/{sequence}/{category}/{stem}.png", seq / category / f"{stem}.png")
    for file in sorted((seq / "annotated_poses").glob("*.txt")):
        add(f"ycb/{sequence}/annotated_poses/{file.name}", file)
    add(f"ycb/{sequence}/cam_K.txt", seq / "cam_K.txt")
    add(
        f"ycb/models/{spec.mesh_relpath}",
        paths["ycb_root"] / "models" / spec.mesh_relpath,
    )
    for mode in ("reference", "generated"):
        key = f"composed-native/ycb-{mode}/{sequence}/results.json"
        add(f"cache/{key}", paths["run_cache"] / key)
    key = f"point2pose/ycb-gen/{sequence}/masks"
    masks = paths["run_cache"] / key
    if (
        spec.prior_p2p_gen
        and (paths["prior_ycb_root"] / spec.prior_p2p_gen / "masks").is_dir()
    ):
        masks = paths["prior_ycb_root"] / spec.prior_p2p_gen / "masks"
    if not masks.is_dir():
        raise FileNotFoundError(masks)
    for file in sorted(masks.glob("*.png")):
        add(f"cache/{key}/{file.name}", file)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        archive = Path(tmp) / "data.zip"
        with ZipFile(archive, "w", ZIP_STORED) as z:
            for key, file in sorted(members.items()):
                z.write(file, key)
        return publish(archive, cache / sequence)


def publish(file, prefix):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    dest = prefix.with_name(f"{prefix.name}-{h.hexdigest()}.zip")
    if not dest.exists():
        file.rename(dest)
    return dest.name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("sequence", nargs="*", metavar="SEQUENCE")
    p.add_argument("--sdk-only", action="store_true", help="refresh code and keep existing input archives")
    a = p.parse_args()
    if a.sdk_only:
        if a.sequence:
            p.error("--sdk-only uses the sequences already in manifest.json")
        previous = json.loads((a.cache / "manifest.json").read_text())["sequences"]
        if not previous:
            p.error("manifest.json contains no input sequences")
        for seq, filename in previous.items():
            if seq not in YCB_SPEC_BY_ID or Path(filename).name != filename or not (a.cache / filename).is_file():
                p.error(f"invalid or missing cached input for {seq}")
    elif not a.sequence or set(a.sequence).difference(YCB_SPEC_BY_ID):
        p.error("supply one or more supported sequence names")
    a.cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.cache) as tmp:
        code = Path(tmp) / "code.zip"
        cmd = [
            "git",
            "-C",
            str(ROOT),
            "archive",
            "--format=zip",
            "-o",
            str(code.resolve()),
            "HEAD",
            "evidencescene",
            "benchmarks/competitors/2026-11-21-public-suite/suite_common.py",
            "benchmarks/competitors/2026-11-21-public-suite/run_bundletrack_suite.py",
        ]
        cmd.extend(
            str(f.relative_to(ROOT))
            for f in sorted(Path(__file__).resolve().parent.glob("*.py"))
            if subprocess.run(
                [
                    "git",
                    "-C",
                    str(ROOT),
                    "ls-files",
                    "--error-unmatch",
                    str(f.relative_to(ROOT)),
                ],
                capture_output=True,
            ).returncode
            == 0
        )
        subprocess.run(cmd, check=True)
        data = dict(
            code=publish(code, a.cache / "sdk"),
            sequences=previous if a.sdk_only else {s: pack(s, a.cache) for s in a.sequence},
        )
        manifest = Path(tmp) / "manifest.json"
        manifest.write_text(json.dumps(data, indent=2) + "\n")
        manifest.replace(a.cache / "manifest.json")


if __name__ == "__main__":
    main()
