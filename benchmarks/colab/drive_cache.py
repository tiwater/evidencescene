"""Store and restore immutable Laval scene archives under a mounted Drive directory."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

SCENES = ("clock-hard", "clock-full", "cookiejar")


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def read_manifest(path, scene):
    entries = {}
    for row in path.read_text().splitlines():
        checksum, name = row.split(maxsplit=1)
        member = PurePosixPath(name)
        if member.parts[0] != scene:
            continue
        if ".." in member.parts or str(member) != name or name in entries:
            raise ValueError(f"Invalid manifest entry {name}")
        entries[name] = checksum
    if not entries:
        raise ValueError(f"No entries for {scene}")
    return entries


def transfer(archive, entries, destination=None):
    seen = set()
    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            name = member.name
            if not member.isfile() or name not in entries or name in seen:
                raise ValueError(f"Unexpected member {name}")
            src = tar.extractfile(member)
            if destination is None:
                checksum = digest(src)
            else:
                output = destination / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("xb") as f:
                    shutil.copyfileobj(src, f, 1024 * 1024)
                with output.open("rb") as f:
                    checksum = digest(f)
            if checksum != entries[name]:
                raise ValueError(f"Incorrect digest for {name}")
            seen.add(name)
    if seen != entries.keys():
        raise ValueError(f"Incomplete archive: {len(seen)} of {len(entries)} files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("store", "restore"))
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("path", type=Path, help="For store, a scene tar archive. For restore, a local dataset root.")
    args = parser.parse_args()
    entries = read_manifest(args.manifest, args.scene)
    key = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    folder = args.cache / "inputs" / "laval" / key
    archive = folder / (args.scene + ".tar.gz")
    if args.action == "store":
        folder.mkdir(parents=True, exist_ok=True)
        if archive.exists():
            transfer(archive, entries)
        else:
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                staged = Path(tmp) / archive.name
                shutil.copyfile(args.path, staged)
                transfer(staged, entries)
                os.replace(staged, archive)
    else:
        args.path.mkdir(parents=True, exist_ok=True)
        target = args.path / args.scene
        if target.exists():
            for name, checksum in entries.items():
                with (args.path / name).open("rb") as f:
                    if digest(f) != checksum:
                        raise ValueError(f"Existing dataset differs at {name}")
        else:
            with tempfile.TemporaryDirectory(dir=args.path) as tmp:
                staged = Path(tmp)
                transfer(archive, entries, staged)
                os.rename(staged / args.scene, target)
    print(f"{args.scene}: verified {len(entries)} input files, manifest {key}")


if __name__ == "__main__":
    main()
