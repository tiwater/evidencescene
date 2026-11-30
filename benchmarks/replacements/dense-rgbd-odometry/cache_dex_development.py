"""Cache the two prospectively registered camera views of four non-test DexYCB actions."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import time
from urllib.request import Request, urlopen

import yaml

from cache_dex_s0 import FRAME, digest

SOURCES = {
    "20200709-subject-01": ("1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk", "c970321e59e0709a04201db7e8678369a803ecb379fcfc60f3507276e07ff043"),
    "20200813-subject-02": ("1Uo7MLqTbXEa-8s7YQZ3duugJ1nXFEo62", "19da5de3a2552cb70cc895cfdc77a87fad479d0507446b36ee087ad73f0d433f"),
}
CAMERAS = ("836212060125", "932122060857")


class ArchivePrefix:
    """Extend the on-disk prefix only to the compressed offset requested by tarfile."""

    def __init__(self, stream, file_id):
        self.stream = stream
        self.file_id = file_id

    def read(self, n):
        position = self.stream.tell()
        data = self.stream.read(n)
        if len(data) == n:
            return data
        start = self.stream.tell()
        end = start + (16 << 20) - 1
        if end >= 2 << 30:
            raise ValueError("registered prefix exceeded two GiB")
        url = f"https://drive.usercontent.google.com/download?id={self.file_id}&export=download&confirm=t&es_range={start}"
        for attempt in range(4):
            try:
                with urlopen(Request(url, headers={"Range": f"bytes={start}-{end}"}), timeout=75) as response:
                    interval = response.headers.get("Content-Range", "")
                    if response.status != 206 or not re.fullmatch(fr"bytes {start}-{end}/\d+", interval):
                        raise ValueError(f"unexpected publisher range {interval!r}")
                    block = response.read(end - start + 2)
                    if len(block) != end - start + 1:
                        raise OSError("truncated publisher range")
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        self.stream.write(block)
        self.stream.flush()
        self.stream.seek(position)
        return self.stream.read(n)


def prepare(subject, original, cache):
    file_id, expected = SOURCES[subject]
    cache.mkdir(exist_ok=True, parents=True)
    folder = cache / subject
    if folder.exists():
        manifest = json.loads((folder / "manifest.json").read_text())
        if any(digest(folder / (name + ".tar")) != sha for name, sha in manifest["actions"].items()):
            raise ValueError("retained action checksum mismatch")
        return
    prefix = cache / (subject + ".prefix")
    if not prefix.exists():
        source = original / ("subject" + subject[-2:] + "-prefix-64m.part")
        if digest(source) != expected:
            raise ValueError("original publisher prefix checksum mismatch")
        shutil.copyfile(source, prefix)
    with tempfile.TemporaryDirectory(dir=cache) as temporary, prefix.open("r+b") as stream:
        if hashlib.sha256(stream.read(64 << 20)).hexdigest() != expected:
            raise ValueError("prefix identity mismatch")
        stream.seek(0)
        out = Path(temporary) / subject
        out.mkdir()
        order, archives, counts = [], {}, {}
        with ExitStack() as stack, tarfile.open(fileobj=ArchivePrefix(stream, file_id), mode="r|gz") as tar:
            for member in tar:
                tar.members.clear()
                parts = Path(member.name).parts
                if len(parts) < 2 or not member.isfile():
                    continue
                if parts[0] != subject or not re.fullmatch(r"\d{8}_\d{6}", parts[1]):
                    raise ValueError("unexpected archive layout")
                action = parts[1]
                if action not in order:
                    order.append(action)
                if len(order) == 4:
                    break
                if action == order[0]:
                    continue
                if action not in archives:
                    archives[action] = stack.enter_context(tarfile.open(out / (action + ".tar"), "w"))
                    counts[action] = set()
                if len(parts) == 3 and parts[2] == "meta.yml":
                    name = "meta.yml"
                elif len(parts) == 4 and parts[2] in CAMERAS and FRAME.fullmatch(parts[3]):
                    name = "/".join(parts[2:])
                else:
                    continue
                if name in counts[action]:
                    raise ValueError("duplicate source member")
                counts[action].add(name)
                info = tarfile.TarInfo(name)
                info.size = member.size
                archives[action].addfile(info, tar.extractfile(member))
        if len(order) != 4 or len(archives) != 2:
            raise ValueError("incomplete registered actions")
        actions = {}
        for action in order[1:3]:
            path = out / (action + ".tar")
            with tarfile.open(path) as tar:
                metadata = yaml.safe_load(tar.extractfile("meta.yml"))
            required = {"meta.yml"}
            for camera in CAMERAS:
                for frame in range(metadata["num_frames"]):
                    for stem, ext in (("color","jpg"),("aligned_depth_to_color","png"),("labels","npz")):
                        required.add(f"{camera}/{stem}_{frame:06d}.{ext}")
            if counts[action] != required:
                raise ValueError(f"incomplete registered camera packets for {action}")
            actions[action] = digest(path)
        manifest = dict(subject=subject, publisher_file_id=file_id, prefix_bytes=prefix.stat().st_size,
                        prefix_sha256=digest(prefix), skipped_action=order[0], cameras=CAMERAS, actions=actions)
        (out / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        out.rename(folder)
        print(subject, actions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", choices=SOURCES)
    parser.add_argument("prefix_directory", type=Path)
    parser.add_argument("cache", type=Path)
    options = parser.parse_args()
    prepare(options.subject, options.prefix_directory, options.cache)
