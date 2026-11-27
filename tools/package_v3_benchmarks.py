"""Package v3 benchmark evidence and the corresponding replay source for the site."""
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def main():
    # Use tracked sources so local builds, caches and downloaded models stay out.
    patterns = [
        "LICENSE", "README.md", "setup.py", "pyproject.toml", "evidencescene",
        "benchmarks/colab/*.ipynb", "benchmarks/colab/drive_cache.py", "examples/*.py", "benchmarks/semantics/*.py", "benchmarks/performance/*.py",
        "benchmarks/planning/*.py", "benchmarks/surface_mesh/*.py",
        "benchmarks/competitors/2026-11-06-ycb",
        "benchmarks/receipts/ycbineoat-bleach-generated-mask-20261028/score.json",
        "benchmarks/competitors/2026-11-21-public-suite/results/ycbineoat_9seq_full_scorecard.json",
        "benchmarks/competitors/2026-11-21-public-suite/*.py",
        "benchmarks/competitors/2026-11-21-public-suite/README.md",
        "benchmarks/competitors/2026-11-21-public-suite/results/laval_3seq_competitors_and_unified_2x2.json",
        "benchmarks/surface_mesh/recorded-persistent-planar-v3-phase0.json",
        "benchmarks/surface_mesh/recorded-persistent-planar-20261125-v230.json",
        "papers/figures/architecture-sources", "docs/assets/examples/cookiejar-revision-1.*",
        "docs/assets/scene3d/scene_rgb_points.bin", "docs/assets/scene3d/scene_meta.json",
        "benchmarks/plot_v3_*.py", "tools/check_arch.py", "docs/benchmarks/v3-baseline.md",
        "docs/benchmarks/v3-laval-inputs.sha256", "docs/benchmarks/v3-*.json",
    ]
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *patterns], cwd=ROOT)
    files = {ROOT / name for name in tracked.decode().split("\0") if name}
    for directory in ("v3", "v3-phase0"):
        files.update(path for path in (ROOT / "benchmarks/receipts" / directory).rglob("*")
                     if path.is_file())
    with ZipFile(ROOT / "docs/benchmarks/v3-results.zip", "w") as archive:
        for path in sorted(files):
            info = ZipInfo(path.relative_to(ROOT).as_posix())
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())


if __name__ == "__main__":
    main()
