"""Build the revised SDK twice and compare clean replays to the measured trajectories."""

from pathlib import Path
import sys
import tarfile
import tempfile

from pack_composed_worker import pack
from verify_packaged_composition import check
from verify_revisable_flow import REV, OUT
from live_initialization import digest


def verify(cache, repo, alternate):
    out = OUT / "portable"
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        temp = Path(temp)
        archive = temp / "worker.tar.gz"
        pack(repo, alternate, archive, REV)
        pack(repo, alternate, temp / "rebuilt.tar.gz", REV)
        if digest(archive) != digest(temp / "rebuilt.tar.gz"):
            raise ValueError("builds differ")
        with tarfile.open(archive) as ar:
            ar.extractall(temp / "unpacked", filter="data")
        check(cache, archive, proof=out, revised_dex=OUT)
        (out / "worker.tar.gz").write_bytes(archive.read_bytes())


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
