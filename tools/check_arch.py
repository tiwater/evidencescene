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

# Core packages checked strictly for ALL intra-package cycles (including function-local imports).
# Every subpackage is strict: the previous gap let `tracking` hide two real cycles because
# non-strict packages were only cycle-checked on top-level imports.
STRICT_INTRA_DAG_PACKAGES: frozenset[str] = frozenset(
    {
        "protocol",
        "client",
        "primitives",
        "volumetric",
        "affordance",
        "spatial_relations",
        "spatial_runtime",
        "spatial_state",
        "service",
        "perception",
        "observability",
        "runtime",
        "metrics",
        "teleop",
        "surface",
    }
)

# Per-node module line-count ceilings. EVERY node has one: the previous dict covered only
# 14 of 25, leaving 1000+ line root modules (`contact_verification`, `dynamic_tracking`)
# free to grow, and `spatial_state` carried a 2700 ceiling against a 1680-line reality, so
# it could silently re-monolithise by 60%.
REFACTORED_PACKAGE_LINE_LIMITS: dict[str, int] = {
    "__init__": 200,
    "_accel": 250,
    "affordance": 1600,
    "cli": 750,
    "client": 1250,
    "contact_verification": 1150,
    "datasets": 800,
    "dynamic_tracking": 1150,
    "explore_rgb": 400,
    "explore_sequence": 120,
    "metrics": 700,
    "observability": 1250,
    "perception": 1600,
    "primitives": 1350,
    "protocol": 1600,
    "runtime": 1100,
    "scene_handoff": 100,
    "server": 50,
    "service": 1350,
    "spatial_export": 150,
    "spatial_relations": 1600,
    "spatial_runtime": 1600,
    "spatial_state": 1800,
    "surface": 2600,
    "teleop": 1000,
    "volumetric": 2000,
}

# The package root may only re-export the thin client and Layer-0 protocol types. Its
# `_LAZY_SYMBOLS` table is string-keyed, so the AST import scan records ZERO edges for it --
# which previously let 11 exports reach into Layer-3 subpackages and drag numpy/cv2/scipy
# into `import evidencescene`.
ROOT_EXPORT_ALLOWED_PACKAGES: frozenset[str] = frozenset({"client", "protocol"})

# Bare `Any` in a public Layer-0/client contract is an escape hatch. These are the
# pre-existing ones, each either a numpy-shaped buffer (unavoidable in a stdlib-only
# layer), a thread primitive, or a documented multi-shape union. This is a RATCHET: adding
# a new bare `Any` requires editing this list, which forces the decision to be explicit.
ALLOWED_BARE_ANY: frozenset[tuple[str, str]] = frozenset(
    {
        # numpy-shaped buffers in a pure-stdlib layer
        ("client/scene_client.py", "ingest_frames.plane_hint"),
        ("client/scene_client.py", "align_vo_frame.frame"),
        ("client/scene_client.py", "propose_contacts.entity_obb"),
        ("client/scene_client.py", "project_active_entities.camera_obs_or_id"),
        ("client/scene_client.py", "watch.stop_event"),
        ("client/transports.py", "watch.stop_event"),
        ("protocol/transport.py", "watch.stop_event"),
        ("protocol/frame_wire.py", "WireFrame.rgb_u8"),
        ("protocol/frame_wire.py", "WireFrame.depth_m"),
        ("protocol/frame_wire.py", "WireFrame.intrinsics_3x3"),
        ("protocol/queries.py", "SweptPathQuery.tool_capsule"),
        ("protocol/queries.py", "SweptPathQuery.held_obb"),
        ("protocol/queries.py", "CorridorQuery.held_obb"),
        ("protocol/queries.py", "WholeArmTrajectoryQuery.held_obb"),
        ("protocol/queries.py", "ContactCheck.contact"),
        ("protocol/queries.py", "MatingAlignmentQuery.male_pose_or_feature"),
        ("protocol/queries.py", "MatingAlignmentQuery.female_feature_or_roi"),
        ("protocol/queries.py", "MatingAlignmentQuery.contact_receipt"),
        # cursor unions; should be narrowed to SceneCursor | Mapping[str, Any] | None
        ("protocol/queries.py", "RelocationCheck.before_cursor"),
        ("protocol/queries.py", "ContainmentCheck.compare_against_cursor"),
        ("protocol/queries.py", "GraspRetentionCheck.compare_against_cursor"),
        ("protocol/queries.py", "SeparationCheck.compare_against_cursor"),
        ("protocol/queries.py", "LiftEvacuationCheck.before_cursor"),
        ("protocol/queries.py", "LiftEvacuationCheck.after_cursor"),
        # generic helpers that accept any JSON-ish object by contract
        ("protocol/types.py", "freeze_mappings.obj"),
        ("protocol/types.py", "json_sanitize.obj"),
        ("protocol/types.py", "to_wire_dict.obj"),
        ("protocol/types.py", "wire_fields.obj"),
        # ContactProposalParams: gripper/reach overrides and OBB accept several shapes
        ("protocol/requests.py", "ContactProposalParams.gripper_override"),
        ("protocol/requests.py", "ContactProposalParams.reach_override"),
        ("protocol/requests.py", "ContactProposalParams.entity_obb"),
        ("protocol/requests.py", "ArticulationQueryParams.before_cursor"),
        ("protocol/requests.py", "SceneOpenParams.robot"),
        # Claim/pattern argument roles. Each is a closed two-way union -- a typed reference
        # or a typed projection marker -- validated at construction by _require_*_ref, so
        # the annotation cannot be narrowed without losing the open-role capability.
        ("protocol/claims.py", "Holds.entity"),
        ("protocol/claims.py", "Inside.entity"),
        ("protocol/claims.py", "Inside.region"),
        ("protocol/claims.py", "Category.entity"),
        ("protocol/claims.py", "Category.value"),
        ("protocol/claims.py", "AssignedName.value"),
        ("protocol/claims.py", "Present.entity"),
        ("protocol/claims.py", "Exists.pattern"),
        # Generic wire codec: encodes arbitrary receipt payloads (typed references,
        # mappings, sequences, cursors) by dispatching on runtime type.
        ("protocol/claims.py", "encode_wire.value"),
        ("protocol/claims.py", "decode_wire.value"),
        # Scene receiver operations take a closed Layer-0 spec union; the dispatch happens
        # inside Scene against the v0.13 write path, so the annotation stays open here.
        ("client/scene_client.py", "configure.spec"),
        ("client/scene_client.py", "observe.observations"),
    }
)

# A single object may not accumulate this many public methods ACROSS ITS WHOLE MRO.
# The file-size ceiling does not catch mixin-assembled god objects: splitting a class into
# mixins satisfies the per-file check while the composed object keeps growing.
#
# 65 is a RATCHET, not an endorsement: `EvidenceSceneRuntime` already sits at 64 across 8
# mixins and `SpatialRelationEvaluator` at 42 across 7. Decomposing them is outstanding
# debt; until then this forbids the composed surface from growing at all.
MAX_COMPOSED_PUBLIC_METHODS = 65

# Layer-0 spec/receipt/config types that MUST be re-exported from the package root.
# Everything else in protocol/*.__all__ (codecs, mime constants, parser helpers, value
# types) is deliberately not on the root.
LAYER0_MUST_BE_ROOT_EXPORTED: frozenset[str] = frozenset(
    {
    "ArticulationQueryParams",
    "ArticulationReceipt",
    "ChangeReceipt",
    "ClearanceReceipt",
    "ContactCandidateBinding",
    "ContactCheck",
    "ContactProposalParams",
    "ContactProposalsReceipt",
    "ContainmentCheck",
    "CorridorQuery",
    "DropSlotQueryParams",
    "DropSlotsReceipt",
    "EffectorSpec",
    "EffectorState",
    "EntitiesReceipt",
    "ForegroundQuery",
    "GraspRetentionCheck",
    "GripperSpec",
    "HoldEntity",
    "IngestConfig",
    "IngestReceipt",
    "LifecycleUpdate",
    "LiftEvacuationCheck",
    "MatingAlignmentQuery",
    "ParallelJawPadCalibration",
    "PinnedCursorsReceipt",
    "PixelQueryItem",
    "PixelsReceipt",
    "PrecisionFeatureQuery",
    "PrecisionReceipt",
    "PrismaticFixtureSpec",
    "ReachCapabilitySpec",
    "ReanchorFixtureSpec",
    "ReceptacleReceipt",
    "ReceptacleSpec",
    "RegionClearParams",
    "RegionMergeParams",
    "ReleaseEntity",
    "RelocateEntity",
    "RelocationCheck",
    "RevoluteFixtureSpec",
    "RobotSpec",
    "RobotState",
    "RoiChangeQuery",
    "RoiObservationReceipt",
    "SceneOpenParams",
    "SeparationCheck",
    "SnapshotReceipt",
    "StabilityCheck",
    "SurfaceContinuityCheck",
    "SweptPathQuery",
    "ToolTipQuery",
    "TrackConfig",
    "TrackReceipt",
    "VerificationReceipt",
    "ViewerReceipt",
    "VoAlignmentReceipt",
    "WholeArmTrajectoryQuery",
    "WriteReceipt",
    }
)

# Objects above this are reported as decomposition debt (warning, not failure) so the
# remaining work stays visible in `--report-sizes` instead of being forgotten.
GOD_OBJECT_DEBT_THRESHOLD = 40




def _imports_only(path: Path, allowed: frozenset[str]) -> bool:
    """True when every `evidencescene.*` import in `path` targets an allowed package."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        mods: list[str] = []
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods = [node.module]
        for mod in mods:
            if not mod.startswith("evidencescene."):
                continue
            parts = mod.split(".")
            if len(parts) > 1 and parts[1] not in allowed:
                return False
    return True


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
    root_export_keys: list[ast.AST] = []
    class_own_methods: dict[str, set[str]] = {}
    class_bases: dict[str, list[str]] = {}
    class_locations: dict[str, tuple[str, int]] = {}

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

        # ---- Bare `Any` ratchet on public Layer-0 / client contracts ----
        if src_pkg in ("client", "protocol"):
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                    for a in (*node.args.args, *node.args.kwonlyargs):
                        if isinstance(a.annotation, ast.Name) and a.annotation.id == "Any":
                            key = (str(rel), f"{node.name}.{a.arg}")
                            if key not in ALLOWED_BARE_ANY:
                                errors.append(
                                    f"[bare-any] {rel}:{node.lineno} public `{node.name}({a.arg}: Any)` is an "
                                    "unescaped escape hatch; narrow the type or add it to ALLOWED_BARE_ANY"
                                )
                elif isinstance(node, ast.ClassDef):
                    for f in node.body:
                        if (
                            isinstance(f, ast.AnnAssign)
                            and isinstance(f.annotation, ast.Name)
                            and f.annotation.id == "Any"
                        ):
                            fname = getattr(f.target, "id", "?")
                            key = (str(rel), f"{node.name}.{fname}")
                            if key not in ALLOWED_BARE_ANY:
                                errors.append(
                                    f"[bare-any] {rel}:{f.lineno} public field `{node.name}.{fname}: Any` is an "
                                    "unescaped escape hatch; narrow the type or add it to ALLOWED_BARE_ANY"
                                )
                        # `dict[str, Any]` in a Layer-0 spec field is an untyped bag.
                        if isinstance(f, ast.AnnAssign) and isinstance(f.annotation, ast.Subscript):
                            sub = f.annotation
                            if (
                                isinstance(sub.value, ast.Name)
                                and sub.value.id == "dict"
                                and isinstance(sub.slice, ast.Subscript)
                            ):
                                inner = sub.slice
                                if (
                                    isinstance(inner.value, ast.Name)
                                    and inner.value.id == "str"
                                    and isinstance(inner.slice, ast.Name)
                                    and inner.slice.id == "Any"
                                ):
                                    errors.append(
                                        f"[untyped-bag] {rel}:{f.lineno} `{node.name}."
                                        f"{getattr(f.target, 'id', '?')}: dict[str, Any]` is an untyped bag in a "
                                        "Layer-0 spec; use a typed value"
                                    )

        # ---- Collect class shapes; composed size is resolved after the full scan ----
        # A single pass undercounts badly: mixin modules are parsed in filename order, so
        # `EvidenceSceneRuntime` in runtime.py resolves before serialization.py /
        # tracking_ops.py / verification_ops.py / volumetric_queries.py are seen.
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            class_own_methods[node.name] = {
                f.name
                for f in node.body
                if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and not f.name.startswith("_")
            }
            def _base_name(b: ast.expr) -> str | None:
                if isinstance(b, ast.Name):
                    return b.id
                if isinstance(b, ast.Attribute):
                    return b.attr
                if isinstance(b, ast.Subscript):
                    # e.g. `class CompleteMatches(Generic[T])`
                    inner = b.value
                    if isinstance(inner, ast.Name):
                        return inner.id
                    if isinstance(inner, ast.Attribute):
                        return inner.attr
                return None

            class_bases[node.name] = [
                n for n in (_base_name(b) for b in node.bases) if n is not None
            ]
            class_locations[node.name] = (str(rel), node.lineno)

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
                        elif src_pkg == "volumetric" and tgt_pkg not in ("primitives", "protocol"):
                            # `protocol` is Layer 0, i.e. BELOW volumetric: a downward
                            # dependency, needed to emit the canonical wire envelope.
                            errors.append(
                                f"[layer] {rel}:{lineno} `volumetric` must only import `primitives` "
                                f"or Layer-0 `protocol`, not `{tgt_pkg}`"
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

    # ---- Composed public-method ceiling, resolved to a fixed point ----
    composed: dict[str, set[str]] = {name: set(own) for name, own in class_own_methods.items()}
    for _ in range(len(composed) + 1):
        changed = False
        for name, bases in class_bases.items():
            merged = set(class_own_methods.get(name, set()))
            for b in bases:
                merged |= composed.get(b, set())
            if merged != composed.get(name):
                composed[name] = merged
                changed = True
        if not changed:
            break
    god_object_debt: list[tuple[int, str, str]] = []
    for name, methods in sorted(composed.items()):
        loc = class_locations.get(name, ("?", 0))
        if len(methods) > MAX_COMPOSED_PUBLIC_METHODS:
            errors.append(
                f"[god-object] {loc[0]}:{loc[1]} `{name}` exposes {len(methods)} public methods across its "
                f"MRO (ceiling {MAX_COMPOSED_PUBLIC_METHODS}); mixin splitting hides object size from the "
                "per-file check"
            )
        elif len(methods) > GOD_OBJECT_DEBT_THRESHOLD:
            god_object_debt.append((len(methods), name, loc[0]))

    # ---- Package-root export surface ----
    root_init = PKG_ROOT / "__init__.py"
    if root_init.exists():
        root_tree = ast.parse(root_init.read_text(encoding="utf-8"))
        for node in root_tree.body:
            if not isinstance(node, ast.AnnAssign):
                continue
            target = getattr(node.target, "id", "")
            if target != "_LAZY_SYMBOLS" or not isinstance(node.value, ast.Dict):
                continue
            for key, val in zip(node.value.keys, node.value.values):
                if not (isinstance(key, ast.Constant) and isinstance(val, ast.Tuple)):
                    continue
                root_export_keys.append(key)
                if len(val.elts) != 2 or not all(isinstance(e, ast.Constant) for e in val.elts):
                    continue
                sym, mod = str(key.value), str(val.elts[0].value)
                parts = mod.split(".")
                tgt_pkg = parts[1] if len(parts) > 1 else ""
                if tgt_pkg not in ROOT_EXPORT_ALLOWED_PACKAGES:
                    # An introspection module over client+protocol only is Layer-0 pure too.
                    # Verify that rather than allow-listing a package name.
                    mod_file = PKG_ROOT / (Path(*parts[1:]) if len(parts) > 1 else parts[0])
                    mod_file = mod_file.with_suffix(".py") if not mod_file.exists() else mod_file
                    if not (mod_file.exists() and _imports_only(mod_file, ROOT_EXPORT_ALLOWED_PACKAGES)):
                        errors.append(
                            f"[root-export] __init__.py exports `{sym}` from `{mod}`; the package root may "
                            f"only re-export {sorted(ROOT_EXPORT_ALLOWED_PACKAGES)} (or a module importing "
                            "nothing else) so `import evidencescene` stays Layer-0 pure"
                        )

    # ---- Every public Layer-0 spec/receipt type must be reachable from the package root ----
    # A new Layer-0 type that is only exported from its own module is an export hole:
    # consumers cannot import it from the documented entrypoint, and a caller that filters
    # unknown keyword arguments silently falls back to defaults instead of failing.
    root_exported = {str(k.value) for k in root_export_keys}
    for mod_name in ("requests", "queries", "receipts", "robot", "types"):
        mod_path = PKG_ROOT / "protocol" / f"{mod_name}.py"
        if not mod_path.exists():
            continue
        mod_tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        for node in mod_tree.body:
            if not isinstance(node, ast.Assign):
                continue
            tgt = getattr(node.targets[0], "id", "")
            if tgt != "__all__" or not isinstance(node.value, (ast.List, ast.Tuple)):
                continue
            for elt in node.value.elts:
                if not isinstance(elt, ast.Constant):
                    continue
                name = str(elt.value)
                if name.startswith("_"):
                    continue
                # value types that are not spec/receipt surface are exempt
                if name not in root_exported and name in LAYER0_MUST_BE_ROOT_EXPORTED:
                    errors.append(
                        f"[root-export-hole] protocol/{mod_name}.py exports `{name}` but the package root "
                        "does not; a Layer-0 spec/receipt type must be importable from `evidencescene`"
                    )

    if errors:
        print("EvidenceScene architecture check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    edge_summary = ", ".join(f"{k}->{sorted(v)}" for k, v in sorted(edges.items()) if v)
    print(f"EvidenceScene architecture check OK (strict inter+intra DAG, zero cycles): {edge_summary}")
    if args.report_sizes:
        for n, name, path in sorted(god_object_debt, reverse=True):
            print(f"  [debt] {name} ({path}): {n} public methods across MRO -- decomposition outstanding")
        for pkg_name in sorted(pkg_sizes):
            entries = sorted(pkg_sizes[pkg_name], reverse=True)
            mx_lines, mx_path = entries[0]
            print(f"  [size] {pkg_name:22s}: {len(entries):2d} file(s), max={mx_lines:4d}L ({mx_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
