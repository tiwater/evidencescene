"""The API reference artifacts must match the installed SDK.

ARCHITECTURE 4.4 requires the reference to be rendered from the spec extracted from the
same release artifact, the machine-readable spec to be published alongside the page, and
the rendered entries to be verified against the release spec.

These tests are that verification. They re-run the extraction and compare it with the
checked-in artifacts, so neither the page nor the spec can drift from the SDK without
failing here.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC_PATH = REPO_ROOT / "docs" / "api" / "api-spec.json"
PAGE_PATH = REPO_ROOT / "docs" / "api" / "index.md"
GENERATOR = REPO_ROOT / "tools" / "build_api_reference.py"


def test_generator_reports_artifacts_are_current() -> None:
    """`--check` must pass: the committed page and spec match a fresh extraction."""
    proc = subprocess.run(
        [sys.executable, str(GENERATOR), "--check"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


def test_spec_is_present_and_versioned() -> None:
    assert SPEC_PATH.exists(), "docs/api/api-spec.json is missing"
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    for key in ("sdk_version", "protocol_version", "spec_schema_version"):
        assert key in spec, f"spec is missing {key}"
    assert spec["spec_schema_version"] == 1


def test_spec_covers_what_4_4_requires() -> None:
    """Every field 4.4 names must be present, or the section says why it is not."""
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    for key in (
        "wire_compatibility",
        "errors",
        "union_variants",
        "planes",
        "vocabularies",
        "specs",
        "receipts",
        "nested_payload_fields",
    ):
        assert key in spec, f"spec is missing {key}"
    # member kind and result schema are per-entry. Every member must declare a kind, and
    # the kinds must distinguish plain methods from classmethods and properties.
    kinds = {
        m.get("member_kind")
        for plane in spec["planes"].values()
        for m in plane["methods"].values()
    }
    assert None not in kinds, "a plane member has no member_kind"
    assert "method" in kinds
    assert "classmethod" in kinds, "factories such as connect/in_process must be covered"
    assert "property" in kinds, "read-only properties must be covered"
    assert all("result_schema" in r for r in spec["receipts"].values())


def test_page_is_rendered_from_the_spec() -> None:
    """The page must carry the versions and entries the spec declares."""
    assert PAGE_PATH.exists(), "docs/api/index.md is missing"
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    page = PAGE_PATH.read_text(encoding="utf-8")

    assert spec["sdk_version"] in page, "page does not show the SDK version"
    assert spec["protocol_version"] in page, "page does not show the protocol version"

    for plane_name, plane in spec["planes"].items():
        assert plane_name in page, f"page omits plane {plane_name}"
        heading = f"### `{plane_name}` — `{plane['class']}`"
        section = page.split(heading, 1)[1].split("\n#", 1)[0]
        for method_name, m in plane["methods"].items():
            # A property renders as `name: T`; a callable renders as `name(...)`.
            assert f"`{method_name}(" in section or f"`{method_name}:" in section, (
                f"page omits {plane_name}.{method_name}"
            )
            kind = m.get("member_kind", "")
            assert kind, f"{plane_name}.{method_name} has no member_kind in the spec"
            # The kind is rendered per entry, so it must appear on that member's line.
            entry_lines = [
                ln
                for ln in section.splitlines()
                if f"`{method_name}(" in ln or f"`{method_name}:" in ln
            ]
            assert any(ln.endswith(f"_{kind}_") for ln in entry_lines), (
                f"{plane_name}.{method_name} is rendered without its member_kind {kind!r}"
            )

    for name in spec["vocabularies"]:
        assert f"`{name}`" in page, f"page omits vocabulary {name}"
    for name in spec["errors"]:
        assert f"`{name}`" in page, f"page omits error {name}"
    for name in spec["receipts"]:
        assert f"`{name}`" in page, f"page omits receipt {name}"


def test_spec_projection_roles_match_constructor_and_wire_contract():
    from evidencescene.protocol import claims as c

    spec = json.loads(SPEC_PATH.read_text())
    roles = spec["predicate_roles"]
    assert set(roles) == set(c.PREDICATES)
    assert roles["Inside"]["region"]["projection"] == c.REGION.to_dict()
    assert roles["AssignedName"]["entity"]["projection"] is None
    scope = {"region": c.RegionRef("world", 2, "bin"), "source": {
        "scene_id": "world", "epoch": 2, "revision": 3, "camera": "front",
    }}
    assert c.decode_wire(json.loads(json.dumps(c.encode_wire(scope)))) == scope
    with pytest.raises(ValueError):
        c.Inside(c.EntityRef("world", 2, "obj"), c.Projection("REGION", "EntityRef"))


def test_snapshot_wire_schema_describes_the_serialized_receipts():
    from evidencescene import describe_surface
    from evidencescene.protocol.claims import CATEGORY, ENTITY, Category, EntityRef, Present, encode_wire
    from tests.failure_scenes import open_block_scene

    svc, scene = open_block_scene()
    ref = EntityRef(scene.scene_id, scene.cursor.epoch, "block")
    schemas = describe_surface()["snapshot_result_schemas"]

    def find_branch(expected_kind: str) -> dict:
        """Pick the find variant by its declared kind, not by position in oneOf.

        Selecting by index couples this test to the order the generator happens to emit,
        so reordering the variants would fail it for a reason unrelated to the contract.
        """
        for branch in schemas["find"]["oneOf"]:
            if branch["properties"]["kind"]["const"] == expected_kind:
                return branch
        raise AssertionError(f"no find schema variant declares kind={expected_kind!r}")

    for verb, param, schema, expected_kind in (
        ("evaluate", Present(ref), schemas["evaluate"], None),
        ("find", Present(ENTITY), find_branch("partial"), "partial"),
        ("find", Category(ref, CATEGORY), find_branch("complete"), "complete"),
    ):
        key = "claim" if verb == "evaluate" else "pattern"
        raw = svc.dispatch_query(scene.scene_id, verb, {key: encode_wire(param), "at_cursor": scene.cursor.to_dict()})
        assert set(schema["required"]) <= raw.keys() <= schema["properties"].keys()
        if verb == "find":
            # The variant is chosen by the caller, so the produced kind must be the one asked for.
            assert raw["kind"] == expected_kind, (raw["kind"], expected_kind)
            assert raw["kind"] == schema["properties"]["kind"]["const"]
        else:
            assert raw["status"] in schema["properties"]["status"]["enum"]
        assert set(raw["scope"]) == set(schema["properties"]["scope"]["required"])
