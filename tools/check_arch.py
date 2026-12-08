#!/usr/bin/env python3
"""Static AST architecture, intra-package DAG, and module-size checker (`make check-arch`).

Enforces:
  1. Acyclic static imports between top-level modules and subpackages.
  2. Acyclic static imports between sibling submodules inside every subpackage.
  3. Layer purity:
     - `protocol`   (L0): zero internal `evidencescene.*` imports and zero heavy perception deps.
     - `client`     (L1): depends ONLY on `client` and `protocol`; zero server/perception deps.
     - `primitives` (L2): depends ONLY on `primitives` and `_accel`.
     - `volumetric` (L2): depends ONLY on `volumetric` and `primitives`.
  4. Installed code is independent of SIRA and checkout-only modules.
  5. File-size guardrails on modularized core packages so monoliths cannot silently re-grow.
"""
from __future__ import annotations

import argparse
import ast
from importlib.util import resolve_name
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "evidencescene"

EXTERNAL_PROJECT_MODULES = frozenset({"benchmarks", "examples", "sira", "tests", "tools"})
THIN_CLIENT_FORBIDDEN_DEPS = frozenset({"cv2", "scipy", "torch", "PIL", "timm", "numpy"})
FORBIDDEN_BENCHMARK_AND_SIM_TOKENS: tuple[str, ...] = (
    "robocasa",
    "robocoliseum",
    "robodojo",
    "simplerenv",
    "libero",
    "geniesim",
    "robotarena",
    "robolab",
    "pandaomron",
    "arx5",
    "widowx",
    "agibot",
    "maniskill",
    "robosuite",
    "_check_success",
)

# Core packages checked strictly for ALL intra-package cycles (including function-local imports)
STRICT_INTRA_DAG_PACKAGES: frozenset[str] = frozenset(
    {
        "protocol",
        "client",
        "primitives",
        "volumetric",
        "affordance",
        "spatial_relations",
        "spatial_runtime",
        "service",
    }
)

# Per-package module line-count ceilings (prevents monolith regression across all packages)
REFACTORED_PACKAGE_LINE_LIMITS: dict[str, int] = {
    "protocol": 1600,
    "client": 1600,
    "service": 1600,
    "primitives": 1600,
    "perception": 1600,
    "observability": 1600,
    "runtime": 1600,
    "metrics": 1600,
    "teleop": 1600,
    "affordance": 1600,
    "spatial_relations": 1600,
    "spatial_runtime": 1600,
    "volumetric": 2000,
    # Non-regression ratchets on pre-existing large modules pending dedicated splits
    "tracking": 2100,
    "surface": 2600,
    "spatial_state": 2700,
}


def _find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    visited: set[str] = set()
    stack: list[str] = []
    on_stack: set[str] = set()
    cycles: list[list[str]] = []

    def dfs(node: str) -> None:
        visited.add(node)
        stack.append(node)
        on_stack.add(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in visited:
                dfs(nxt)
            elif nxt in on_stack:
                idx = stack.index(nxt)
                cycles.append(stack[idx:] + [nxt])
        stack.pop()
        on_stack.remove(node)

    for n in sorted(graph.keys()):
        if n not in visited:
            dfs(n)
    return cycles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EvidenceScene static AST architecture & DAG checker")
    parser.add_argument(
        "--report-sizes",
        action="store_true",
        help="Print per-package maximum module line counts",
    )
    args = parser.parse_args([] if argv is None else argv)

    errors: list[str] = []
    edges: dict[str, set[str]] = {}
    intra_edges_all: dict[str, dict[str, set[str]]] = {}
    intra_edges_top: dict[str, dict[str, set[str]]] = {}
    pkg_sizes: dict[str, list[tuple[int, str]]] = {}

    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(PKG_ROOT)
        src_pkg = rel.parts[0] if len(rel.parts) > 1 else path.stem
        src_sub = path.stem if len(rel.parts) > 1 else None
        package = ".".join(("evidencescene", *rel.parent.parts))
        edges.setdefault(src_pkg, set())

        src_text = path.read_text(encoding="utf-8")
        lower_text = src_text.lower()
        for tok in FORBIDDEN_BENCHMARK_AND_SIM_TOKENS:
            if tok.lower() in lower_text:
                errors.append(
                    f"[anti-cheat-purity] {rel} contains forbidden benchmark/embodiment/oracle token `{tok}`"
                )
        line_count = len(src_text.splitlines())
        pkg_sizes.setdefault(src_pkg, []).append((line_count, str(rel)))

        if src_pkg in REFACTORED_PACKAGE_LINE_LIMITS:
            limit = REFACTORED_PACKAGE_LINE_LIMITS[src_pkg]
            if line_count > limit:
                errors.append(
                    f"[file-size] {rel} has {line_count} lines (exceeds {src_pkg} ceiling of {limit} lines)"
                )

        if src_sub is not None:
            intra_edges_all.setdefault(src_pkg, {}).setdefault(src_sub, set())
            intra_edges_top.setdefault(src_pkg, {}).setdefault(src_sub, set())

        tree = ast.parse(src_text, filename=str(path))
        top_level_nodes = set(tree.body)
        for node in ast.walk(tree):
            lineno = getattr(node, "lineno", 0)
            is_top_level = node in top_level_nodes
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                if base == "evidencescene":
                    modules = [f"{base}.{alias.name}" for alias in node.names]
                else:
                    modules = [base]
            else:
                continue
            for mod in modules:
                top_mod = mod.split(".", 1)[0]
                if top_mod in EXTERNAL_PROJECT_MODULES:
                    errors.append(f"[runtime-dependency] {rel}:{lineno} imports `{mod}`")
                if src_pkg in ("protocol", "client") and top_mod in THIN_CLIENT_FORBIDDEN_DEPS:
                    if not (top_mod == "numpy" and rel.name in ("frame_wire.py", "transports.py")):
                        errors.append(
                            f"[thin-layer] {rel}:{lineno} `{src_pkg}` must not import heavy dependency `{mod}`"
                        )
                if mod.startswith("evidencescene."):
                    parts = mod.split(".")
                    tgt_pkg = parts[1] if len(parts) > 1 else "_root"
                    if tgt_pkg != src_pkg:
                        edges[src_pkg].add(tgt_pkg)
                        if src_pkg == "protocol":
                            errors.append(
                                f"[layer] {rel}:{lineno} `protocol` (L0) must not import `{tgt_pkg}`"
                            )
                        elif src_pkg == "client" and tgt_pkg != "protocol":
                            errors.append(
                                f"[layer] {rel}:{lineno} `client` (L1) may only import `protocol`, not `{tgt_pkg}`"
                            )
                        elif src_pkg == "primitives" and tgt_pkg != "_accel":
                            errors.append(
                                f"[layer] {rel}:{lineno} `primitives` must not import higher layer `{tgt_pkg}`"
                            )
                        elif src_pkg == "volumetric" and tgt_pkg != "primitives":
                            errors.append(
                                f"[layer] {rel}:{lineno} `volumetric` must only import `primitives`, not `{tgt_pkg}`"
                            )
                    elif src_sub is not None and len(parts) >= 3:
                        tgt_sub = parts[2]
                        if tgt_sub != src_sub:
                            intra_edges_all[src_pkg][src_sub].add(tgt_sub)
                            if is_top_level:
                                intra_edges_top[src_pkg][src_sub].add(tgt_sub)

    for cyc in _find_cycles(edges):
        errors.append(f"[cycle] circular subpackage dependency: {' -> '.join(cyc)}")

    for pkg_name, sub_graph in sorted(intra_edges_all.items()):
        graph_to_check = sub_graph if pkg_name in STRICT_INTRA_DAG_PACKAGES else intra_edges_top[pkg_name]
        for cyc in _find_cycles(graph_to_check):
            errors.append(f"[intra-cycle] circular submodule dependency inside `{pkg_name}`: {' -> '.join(cyc)}")

    if errors:
        print("EvidenceScene architecture check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    edge_summary = ", ".join(f"{k}->{sorted(v)}" for k, v in sorted(edges.items()) if v)
    print(f"EvidenceScene architecture check OK (strict inter+intra DAG, zero cycles): {edge_summary}")
    if args.report_sizes:
        for pkg_name in sorted(pkg_sizes):
            entries = sorted(pkg_sizes[pkg_name], reverse=True)
            mx_lines, mx_path = entries[0]
            print(f"  [size] {pkg_name:22s}: {len(entries):2d} file(s), max={mx_lines:4d}L ({mx_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
