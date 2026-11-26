"""Package versioned v3 receipts and replay protocols for the static project site."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def main():
    files = list((ROOT / "benchmarks/receipts/v3").rglob("*"))
    files += [ROOT / name for name in (
        "docs/benchmarks/v3-baseline.md",
        "docs/benchmarks/v3-laval-inputs.sha256",
        "benchmarks/surface_mesh/recorded-persistent-planar-v3-phase0.json",
        "benchmarks/competitors/2026-11-21-public-suite/results/laval_3seq_competitors_and_unified_2x2.json",
    )]
    with ZipFile(ROOT / "docs/benchmarks/v3-results.zip", "w") as archive:
        for path in sorted(p for p in files if p.is_file()):
            info = ZipInfo(path.relative_to(ROOT).as_posix())
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())


if __name__ == "__main__":
    main()
