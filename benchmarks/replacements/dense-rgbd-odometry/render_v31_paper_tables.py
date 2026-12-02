"""Evaluate v3.1 Colab benchmark receipts against release gates and render LaTeX tables."""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path


def _load_receipts_root(source: Path, tmp_dir: Path) -> Path:
    if source.is_dir():
        return source
    if source.is_file() and (source.name.endswith(".tar.gz") or source.name.endswith(".tgz")):
        dest = tmp_dir / "extracted"
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(source, "r:gz") as tar:
            tar.extractall(dest, filter="data")
        return dest
    raise FileNotFoundError(f"Unsupported receipts source: {source}")


def _evaluate_laval(laval_summary: dict | None) -> dict:
    if not laval_summary or not laval_summary.get("volumetric_on"):
        return {"status": "missing", "passed": False}
    on = laval_summary["volumetric_on"]
    off = laval_summary.get("volumetric_off")
    by_scene = {r["scene"]: r for r in on.get("results", [])}
    off_by_scene = {r["scene"]: r for r in (off or {}).get("results", [])}
    checks = {}
    for scene in ("clock-hard", "clock-full", "cookiejar"):
        row = by_scene.get(scene)
        if row is None:
            checks[scene] = {"present": False, "passed": False}
            continue
        m = row["metrics"]
        bt = row["bundletrack_baseline"]
        beats_t4 = m["auc"] > bt["archived_t4_auc"]
        beats_online = (
            True
            if bt["fresh_online_auc"] is None
            else m["auc"] > bt["fresh_online_auc"]
        )
        checks[scene] = {
            "present": True,
            "sdk_auc": m["auc"],
            "volumetric_off_auc": (
                off_by_scene[scene]["metrics"]["auc"]
                if scene in off_by_scene
                else None
            ),
            "archived_t4_auc": bt["archived_t4_auc"],
            "fresh_online_auc": bt["fresh_online_auc"],
            "published": m["published"],
            "denominator": m["denominator"],
            "over90": m["over90"],
            "decoded_fps": row.get("decoded_fps"),
            "update_p50_ms": row.get("update_p50_ms"),
            "beats_archived_t4": beats_t4,
            "beats_fresh_online": beats_online,
            "passed": beats_t4 and beats_online and m["over90"] == 0,
        }
    passed = len(checks) == 3 and all(c["passed"] for c in checks.values())
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "mean_auc": on.get("mean_auc"),
        "scenes": checks,
    }


def _evaluate_ycb(ycb_summary: dict | None) -> dict:
    if not ycb_summary or not ycb_summary.get("modes"):
        return {"status": "missing", "passed": False}
    modes = ycb_summary["modes"]
    checks = {}
    for mode, floor in (("reference", 0.880), ("generated", 0.885)):
        stats = modes.get(mode)
        if not stats:
            checks[mode] = {"present": False, "passed": False}
            continue
        ok = (
            stats["sequences"] == 9
            and stats["sdk_mean_auc"] > stats["bundletrack_mean_auc"]
            and stats["sdk_mean_auc"] >= floor
            and stats["sdk_over90"] <= stats["bundletrack_over90"]
        )
        checks[mode] = {
            "present": True,
            "sequences": stats["sequences"],
            "sdk_mean_auc": stats["sdk_mean_auc"],
            "bundletrack_mean_auc": stats["bundletrack_mean_auc"],
            "mean_gain_auc": stats["mean_gain_auc"],
            "wins_auc": stats["wins_auc"],
            "sdk_published": stats["sdk_published"],
            "bundletrack_published": stats["bundletrack_published"],
            "denominator": stats["denominator"],
            "sdk_over90": stats["sdk_over90"],
            "bundletrack_over90": stats["bundletrack_over90"],
            "passed": ok,
        }
    passed = all(c["passed"] for c in checks.values())
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "modes": checks,
    }


def _evaluate_holdout(summary: dict | None, *, expected_roster: int) -> dict:
    if not summary:
        return {"status": "missing", "passed": False, "expected_roster": expected_roster}
    roster = int(summary.get("roster_count", 0))
    gain = float(summary.get("recording_mean_auc_gain", float("-inf")))
    ci = summary.get("ci95") or [float("-inf"), float("-inf")]
    sdk_pub = int(summary.get("sdk_published", 0))
    nat_pub = int(summary.get("native_published", 0))
    sdk_over90_rate = float(summary.get("sdk_over90_rate", 1.0))
    nat_over90_rate = float(summary.get("native_over90_rate", 0.0))
    passed = (
        roster == expected_roster
        and gain >= 0.01
        and float(ci[0]) > 0.0
        and sdk_pub >= nat_pub
        and sdk_over90_rate <= nat_over90_rate
    )
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "roster_count": roster,
        "expected_roster": expected_roster,
        "recording_mean_auc_gain": gain,
        "ci95": ci,
        "sdk_published": sdk_pub,
        "native_published": nat_pub,
        "sdk_over90_rate": sdk_over90_rate,
        "native_over90_rate": nat_over90_rate,
    }


def evaluate_receipts(receipts_dir: Path) -> dict:
    def read_json(rel: str):
        p = receipts_dir / rel
        return json.loads(p.read_text()) if p.is_file() else None

    laval = _evaluate_laval(read_json("laval/summary.json"))
    ycb = _evaluate_ycb(read_json("ycb/summary.json"))
    dex = _evaluate_holdout(read_json("dex-s0/summary.json"), expected_roster=5128)
    ycbm = _evaluate_holdout(read_json("ycbm-reserved/summary.json"), expected_roster=189)
    gates = {
        "laval": laval,
        "ycb_ineoat": ycb,
        "dex_s0_holdout": dex,
        "ycbm_reserved_holdout": ycbm,
    }
    return {
        "release_ready": all(g["passed"] for g in gates.values()),
        "gates": gates,
    }


def render_latex_tables(report: dict) -> str:
    lines = [
        "% Auto-generated by render_v31_paper_tables.py — do not edit manually.",
        "",
    ]
    laval = report["gates"]["laval"]
    if laval["status"] != "missing":
        lines += [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Laval Vicon verification of the EvidenceScene v3.1 pure-sensor SDK (with 72$^3$ Lab+TSDF volumetric anchor) versus BundleTrack.}",
            "\\label{tab:v31-laval}",
            "\\small",
            "\\begin{tabular}{lrrrrrr}",
            "\\toprule",
            "Sequence & SDK (Vol. On) & SDK (Vol. Off) & BT Online & BT T4 & Poses & FPS \\\\",
            "\\midrule",
        ]
        for scene, label in (
            ("clock-hard", "Clock-hard"),
            ("clock-full", "Clock-full"),
            ("cookiejar", "Cookiejar"),
        ):
            c = laval["scenes"].get(scene, {})
            if not c.get("present"):
                continue
            off_s = (
                f"{c['volumetric_off_auc']:.4f}"
                if c.get("volumetric_off_auc") is not None
                else "---"
            )
            onl_s = (
                f"{c['fresh_online_auc']:.4f}"
                if c.get("fresh_online_auc") is not None
                else "OOM"
            )
            fps_s = f"{c['decoded_fps']:.2f}" if c.get("decoded_fps") is not None else "---"
            lines.append(
                f"{label} & \\textbf{{{c['sdk_auc']:.4f}}} & {off_s} & {onl_s} & "
                f"{c['archived_t4_auc']:.4f} & {c['published']}/{c['denominator']} & {fps_s} \\\\"
            )
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    ycb = report["gates"]["ycb_ineoat"]
    if ycb["status"] != "missing":
        lines += [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{YCBInEOAT 9-sequence regression check of the EvidenceScene v3.1 release candidate versus BundleTrack.}",
            "\\label{tab:v31-ycb}",
            "\\small",
            "\\begin{tabular}{lrrrrr}",
            "\\toprule",
            "Mask Condition & SDK Mean AUC & BT Mean AUC & Gain & Wins & SDK / BT $>90^\\circ$ \\\\",
            "\\midrule",
        ]
        for mode, label in (("reference", "Reference masks"), ("generated", "Shared SAM~2 masks")):
            c = ycb["modes"].get(mode, {})
            if not c.get("present"):
                continue
            lines.append(
                f"{label} & \\textbf{{{c['sdk_mean_auc']:.4f}}} & {c['bundletrack_mean_auc']:.4f} & "
                f"{c['mean_gain_auc']:+.4f} & {c['wins_auc']}/{c['sequences']} & "
                f"{c['sdk_over90']}/{c['bundletrack_over90']} \\\\"
            )
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    holdouts = [
        ("DexYCB s0 (held-out)", report["gates"]["dex_s0_holdout"]),
        ("YCB-M reserved (held-out)", report["gates"]["ycbm_reserved_holdout"]),
    ]
    if any(g["status"] != "missing" for _, g in holdouts):
        lines += [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Official held-out generalization results of EvidenceScene v3.1 versus pinned BundleTrack.}",
            "\\label{tab:v31-holdout}",
            "\\small",
            "\\begin{tabular}{lrrrr}",
            "\\toprule",
            "Dataset & Roster & AUC Gain [95\\% CI] & SDK / BT Poses & Gate \\\\",
            "\\midrule",
        ]
        for label, g in holdouts:
            if g["status"] == "missing":
                lines.append(f"{label} & 0/{g['expected_roster']} & Pending & --- & Pending \\\\")
            else:
                ci_lo, ci_hi = g["ci95"]
                verdict = "PASS" if g["passed"] else "FAIL"
                lines.append(
                    f"{label} & {g['roster_count']}/{g['expected_roster']} & "
                    f"{g['recording_mean_auc_gain']:+.4f} [{ci_lo:+.4f}, {ci_hi:+.4f}] & "
                    f"{g['sdk_published']}/{g['native_published']} & {verdict} \\\\"
                )
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Receipts directory or .tar.gz bundle")
    parser.add_argument("--tex-out", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="es-v31-receipts-") as tmp:
        root = _load_receipts_root(args.source, Path(tmp))
        report = evaluate_receipts(root)
        tex = render_latex_tables(report)

    if args.tex_out is not None:
        args.tex_out.parent.mkdir(parents=True, exist_ok=True)
        args.tex_out.write_text(tex)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["release_ready"] else 1)


if __name__ == "__main__":
    main()
