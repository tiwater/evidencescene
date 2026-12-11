from pathlib import Path
import json, subprocess, hashlib, platform
root=Path('/home/hugh/tc/evidencescene')
art=root/'.beads/artifacts/v3-phase0'
py=root/'.beads/venv-v3-phase0/bin/python'
subprocess.run([str(py),'-m','evidencescene.cli','demo','--json','--out',str(art/'demo-supported.json')],cwd=root,check=True,stdout=subprocess.DEVNULL)
p=json.loads((art/'kernel-v1-supported.json').read_text())
assert len(p['results'])==7 and all(r['status']=='ok' for r in p['results'])
freeze=subprocess.check_output(['/home/hugh/.local/bin/uv','pip','freeze','--python',str(py)],text=True)
(art/'requirements-lock.txt').write_text(freeze)
rows='\n'.join(f"| `{r['case']}` | {r['median_ms']} | {r.get('p95_ms')} | `{r['output_digest']}` |" for r in p['results'])
text=f'''# v3 Phase 0 baseline — 2026-11-26

## Scope and source

Host: `rtx5090`; repository `/home/hugh/tc/evidencescene`; starting commit `e9dc396bd6352a40ca80e845708a0bc13e7c1143`; package 2.8.0. Worktree includes documentation changes and the development dependency fix described below. RTX 5090 32607 MiB; NVIDIA driver 580.126.09.

Initial system Python 3.10.12 / NumPy 1.21.5 / SciPy 1.8.0 / pytest 6.2.5 does not satisfy package constraints. Its 84 passing tests and old-pytest configuration warning are a diagnostic run, not the supported-environment release baseline.

## Supported environment and validation

An isolated environment was installed at `.beads/venv-v3-phase0`. Exact resolved versions are retained in `.beads/artifacts/v3-phase0/requirements-lock.txt`. Python {p['environment']['python']}, NumPy {p['environment']['numpy']}; CPU {p['environment']['cpu']}.

Fresh install initially produced **83 passes / 1 failure**: the build-extension regression test directly invokes `setup.py`, but the development environment lacked `setuptools`. Added `setuptools>=68` to the dev extra. After reinstall: **84 passed in 7.38s**, no configuration warning. Architecture DAG check passed. The synthetic CLI demonstration completed and its JSON report is retained. This is not physical closed-loop validation.

## Kernel baseline

Commands, from the repository:

```sh
.beads/venv-v3-phase0/bin/python -m pytest -q
.beads/venv-v3-phase0/bin/python tools/check_arch.py
.beads/venv-v3-phase0/bin/python benchmarks/performance/bench_suite.py --label v3-phase0-supported --out .beads/artifacts/v3-phase0/kernel-v1-supported.json
.beads/venv-v3-phase0/bin/python -m evidencescene.cli demo --json --out .beads/artifacts/v3-phase0/demo-supported.json
```

| Workload | Median ms | p95 ms | Output digest |
| --- | ---: | ---: | --- |
{rows}

One baseline run; no speedup or GPU utilization claim is derived from these CPU/kernel measurements. Record equivalent workloads and output digest parity before comparing candidates. Raw supported/system environment JSON, logs and demo artifacts are local in `.beads/artifacts/v3-phase0/`.

## Documentation findings and work begun

See [documentation audit](../documentation-audit-v3.md) and [architecture migration plan](../architecture/evidencescene-v3.md). Existing v2 APIs and evidence were retained. Corrected README dependency minimum, measured-surface scope label, historical benchmark “current” wording, and 1.68x typo against the recorded 1.65x report. Added explicit separation of proposed v3 APIs from shipped v2.8 behavior.

Epic `es-8e6`; Phase 0 `es-8e6.1` is in progress. Phase 1–5 are `es-8e6.2` through `es-8e6.6` with dependencies.

## Remaining Phase 0 gates

- Locate and freeze representative recorded input manifests and reproduce pose/surface accuracy baselines; not run in this session.
- Inspect existing visualization transport and upstream live-owner adapters before selecting runtime integration boundaries.
- Measure end-to-end latency, concurrency and memory under a representative workload; define numerical regression budgets from those measurements.
- Finalize canonical entity, revision, clock and bounded history schemas before Phase 1 implementation.

Phase 0 is deliberately not marked complete. v3 runtime and P1/P2 research have not been implemented or validated. GitHub issue creation previously returned 403; no issue was created here. Original-session SSH was not executed; this session successfully used `ssh tims`.
'''
(root/'docs/benchmarks/v3-baseline.md').write_text(text)
bd='/home/hugh/.local/bin/bd'
subprocess.run([bd,'update','es-8e6.1','--notes','Baseline commit e9dc396. Documentation migration and source map recorded. Fresh supported dev environment exposed setuptools omission; fixed dev extra, 84 tests now pass, DAG passes, all 7 kernel cases OK and synthetic demo saved. See docs/benchmarks/v3-baseline.md. Remaining: representative recorded pose/surface replay, end-to-end/concurrency/memory budgets, final state schema. Keep in_progress.'],cwd=root,check=True)
subprocess.run([bd,'export','--output',str(art/'beads-export.jsonl')],cwd=root,check=True)
for rel in ['EvidenceScene-v3.0.md','docs/architecture/evidencescene-v3.md','docs/documentation-audit-v3.md','docs/benchmarks/v3-baseline.md']:
    body=(root/rel).read_bytes()
    print(rel,len(body),hashlib.sha256(body).hexdigest())
