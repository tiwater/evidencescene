# Documentation audit for the shared-state direction

Reviewed 2026-11-26 on RTX 5090 at baseline e9dc396.

| Material | Finding | Disposition |
| --- | --- | --- |
| `README.md` | Correctly describes reconstruction baseline capabilities, but lacks target runtime/dual interfaces; NumPy minimum disagrees with package metadata | Add explicit proposed shared-state direction and links; correct minimum; retain current implementation claims as historical evidence |
| `docs/measured-surfaces.md` | Title says 2.1 although content includes later persistent/multi-plane APIs | Remove narrow title version, explain scope; retain measured-geometry/provenance limits |
| `benchmarks/performance/README.md` | Historical unpinned “Current” and “current tree” claims; 1.68x conflicts with recorded result summary | Label historical results and verify ratio from recorded JSON; add dated Phase 0 entry |
| [Release notes for v2.1.0 through v2.8.0](https://github.com/tiwater/evidencescene/releases) | Historical release provenance | Each tagged release carries its notes, including subsequent corrections. |
| `papers/evidencescene/README.md`, `main.tex`, checked-in PDFs | Existing paper/evaluation scope, not the new runtime specification | Retain as reconstruction baseline evidence; add pointer to proposed shared-state work, defer manuscript rewrite until validation |
| `detailed-evidence.*`, unused table fragments | Already explicitly marked older evidence in paper README | Keep as provenance; no deletion justified |
| Dated competitor and kernel result snapshots | Reproducibility artifacts, not current system guarantees | Retain; never substitute kernel gains for end-to-end or physical success |
| `docs/index.html`, videos and demos | Existing published demonstration | Keep as reconstruction baseline demonstration; do not advertise unimplemented shared-state APIs |

No historical evidence was deleted. Cleanup consists of correcting stale scope labels, removing ambiguous “current” language, and providing a single target architecture entry point. New proposed contracts are separate from shipped API documentation.

## Project page evidence audit, November 27

The two historical Laval comparison videos use the October 29 development
runs. Recomputed origin translation errors and returned-pose counts directly
from their native, Point2Pose and Vicon records. All 203 Clock and 296
Cookiejar frames include initialization. Clock had 44 available upstream
Point2Pose poses and 158 available repair-fork poses. Cookiejar had 208
available upstream poses. The native run returned a candidate on every frame,
with 8.71 mm mean Clock error and 16.81 mm median Cookiejar error. The source
errors use frame-zero alignment at the native tracker origin. The renderer
samples every other input frame, yielding 102 and 148 video frames.

Corrected the Clock legend and page captions to use these denominators and
qualified availability as a returned candidate. Removed a memory delta from
the Cookiejar video comparison because the trajectory files contain no
per-process memory measurement. The November public scorecard and the shared-state
sparse CPU experiment evaluate distinct tracker configurations.
[Source and clip hashes, per-frame errors and availability](../benchmarks/receipts/v3/site-laval-clips.json)
