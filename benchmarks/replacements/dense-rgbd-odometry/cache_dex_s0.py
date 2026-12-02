"""Cache complete RGB-D clips for the publisher's DexYCB s0 test action and camera split."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import io
import re
import tarfile
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

import yaml

# Publisher download page. Split and serial ordering are from dex-ycb-toolkit
# commit 64551b001d360ad83bc383157a559ec248fb9100.
SUBJECTS = {
    "20200820-subject-03": "1FkUxas8sv8UcVGgAzmSZlJw1eI5W5CXq",
    "20200903-subject-04": "14up6qsTpvgEyqOQ5hir-QbjMB_dHfdpA",
    "20200908-subject-05": "1NBA_FPyGWOQF5-X9ueAat5g8lDMz-EmS",
    "20200918-subject-06": "1UWIN2-wOBZX2T0dkAi4ctAAW8KffkXMQ",
    "20200928-subject-07": "1oWEYD_o3PVh39pLzMlJcArkDtMj4nzI0",
    "20201002-subject-08": "1GTNZwhWbs7Mfez0krTgXwLPndvrw1Ztv",
    "20201015-subject-09": "1j0BLkaCjIuwjakmywKdOO9vynHTWR0UH",
    "20201022-subject-10": "1FvFlRfX-p5a5sAWoKEGc17zKJWwKaSB-",
}
CAMERAS = (
    "836212060125",
    "839512060362",
    "840412060917",
    "841412060263",
    "932122060857",
    "932122060861",
    "932122061900",
    "932122062010",
)
FRAME = re.compile(r"(color|aligned_depth_to_color|labels)_(\d{6})\.(jpg|png|npz)")
EXTENSIONS = {"color": "jpg", "aligned_depth_to_color": "png", "labels": "npz"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(cache, subject, block=32 << 20):
    partial = cache / (subject + ".tar.gz.partial")
    metadata = cache / (subject + ".source.json")
    source = json.loads(metadata.read_bytes()) if metadata.exists() else None
    offset = partial.stat().st_size if partial.exists() else 0
    if offset and (not source or offset > source["bytes"]):
        raise ValueError("partial archive has no matching source descriptor")
    url = f"https://drive.usercontent.google.com/download?id={SUBJECTS[subject]}&export=download&confirm=t"
    while source is None or offset < source["bytes"]:
        stop = min(offset + block, source["bytes"]) - 1 if source else block - 1
        req = Request(
            url + f"&es_range={offset}", headers={"Range": f"bytes={offset}-{stop}"}
        )
        with urlopen(req, timeout=120) as response:
            header = response.headers
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", header.get("Content-Range", "")
            )
            if (
                response.status != 206
                or not match
                or header.get_filename() != subject + ".tar.gz"
            ):
                raise ValueError(
                    f"unexpected archive response for {subject} at {offset}"
                )
            start, end, size = map(int, match.groups())
            descriptor = dict(
                subject=subject,
                drive_id=SUBJECTS[subject],
                bytes=size,
                last_modified=header["Last-Modified"],
            )
            if (
                start != offset
                or end != min(stop, size - 1)
                or (source and source != descriptor)
            ):
                raise ValueError("source changed or invalid range response")
            data = response.read(end - start + 2)
            if len(data) != end - start + 1:
                raise ValueError("truncated archive block")
        if not source:
            source = descriptor
            metadata.write_text(json.dumps(source, indent=2) + "\n")
        with partial.open("ab") as out:
            out.write(data)
        offset += len(data)
    return partial, source


def extract(archive, output, subject, source):
    sessions = set()
    with tarfile.open(archive, "r|gz") as tar:
        for entry in tar:
            parts = Path(entry.name).parts
            if (
                len(parts) == 3
                and parts[0] == subject
                and parts[2] == "meta.yml"
                and entry.isfile()
            ):
                if not re.fullmatch(r"\d{8}_\d{6}", parts[1]) or parts[1] in sessions:
                    raise ValueError("unexpected session identity")
                sessions.add(parts[1])
            tar.members.clear()
    if len(sessions) != 100:
        raise ValueError(f"{subject}: expected 100 sessions, found {len(sessions)}")
    selected = sorted(sessions)[4::5]
    manifests = {}
    with contextlib.ExitStack() as stack:
        writers = {
            s: stack.enter_context(tarfile.open(output / (s + ".tar"), "w"))
            for s in selected
        }
        counts = {
            s: {c: {k: set() for k in EXTENSIONS} for c in CAMERAS} for s in selected
        }
        with tarfile.open(archive, "r|gz") as tar:
            for entry in tar:
                tar.members.clear()
                parts = Path(entry.name).parts
                if (
                    not entry.isfile()
                    or len(parts) < 3
                    or parts[0] != subject
                    or parts[1] not in writers
                ):
                    continue
                session = parts[1]
                if len(parts) == 3 and parts[2] == "meta.yml":
                    stream = tar.extractfile(entry)
                    body = stream.read()
                    meta = yaml.safe_load(body)
                    manifests[session] = {"frames": int(meta["num_frames"])}
                    # A streaming archive member cannot be rewound.
                    info = tarfile.TarInfo("meta.yml")
                    info.size = len(body)
                    writers[session].addfile(info, io.BytesIO(body))
                elif (
                    len(parts) == 4
                    and parts[2] in CAMERAS
                    and (match := FRAME.fullmatch(parts[3]))
                ):
                    kind, index, extension = match.groups()
                    indices = counts[session][parts[2]][kind]
                    if extension != EXTENSIONS[kind] or int(index) in indices:
                        raise ValueError("unexpected or duplicated camera sample")
                    indices.add(int(index))
                    info = tarfile.TarInfo("/".join(parts[2:]))
                    info.size = entry.size
                    writers[session].addfile(info, tar.extractfile(entry))
    for session in selected:
        n = manifests[session]["frames"]
        if n <= 0 or any(
            ids != set(range(n))
            for groups in counts[session].values()
            for ids in groups.values()
        ):
            raise ValueError(
                f"incomplete RGB/depth/annotation frame triplets: {session}"
            )
        manifests[session]["shard_sha256"] = digest(output / (session + ".tar"))
    return dict(
        source=source,
        archive_sha256=digest(archive),
        cameras=CAMERAS,
        toolkit_revision="64551b001d360ad83bc383157a559ec248fb9100",
        sessions=manifests,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--subject", choices=SUBJECTS)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with (args.cache / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for subject in [args.subject] if args.subject else SUBJECTS:
            dest = args.cache / subject
            if dest.exists():
                receipt = json.loads((dest / "manifest.json").read_bytes())
                if len(receipt["sessions"]) != 20 or any(
                    digest(dest / (s + ".tar")) != m["shard_sha256"]
                    for s, m in receipt["sessions"].items()
                ):
                    raise ValueError(f"invalid cached shards for {subject}")
                continue
            archive, source = fetch(args.cache, subject)
            with tempfile.TemporaryDirectory(dir=args.cache) as tmp:
                out = Path(tmp) / subject
                out.mkdir()
                report = extract(archive, out, subject, source)
                (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
                out.rename(dest)
            archive.unlink()
            print(subject, "verified", len(report["sessions"]), "sessions", flush=True)


if __name__ == "__main__":
    main()
