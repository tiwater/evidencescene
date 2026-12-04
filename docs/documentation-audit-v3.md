# Shared spatial state · product and evidence review

Reviewed 2026-12-03 against main at `31fb020f`, the v3.2.0rc1 manuscript, the two tagged releases and the published examples. The November reviews below describe earlier revisions.

## December 4 follow-up · v3.2.0rc2

The findings below describe the December 3 baseline. The candidate now rejects unknown task names, out-of-order bundles on the active clock, and coordinate picks more than 28 mm from measured support. A withheld assessment returns a null target. Camera rank uses observed shared voxels and per-camera support. Live callers still supply dispatch time on the observation clock. The local SO-101 host integration binds a mesh hit to its displayed entity and cursor, handles a conflicting edit and releases completed assessments. The operator trial used a simulated workcell and scripted browser input. [Integration and tracking measurements](../benchmarks/receipts/v3.2-rc2/)

## What a host can rely on

An operator needs to identify an object, understand which parts were observed, and commit a correction to the object they saw. A planner needs to know whether its specific spatial assumptions still hold when it is ready to act. Their common reference is the entity, coordinate frame, evidence and scene cursor. EvidenceScene owns that binding. The host supplies calibration and a common clock, draws the view, and chooses and executes actions. [Architecture and ownership](architecture/evidencescene-v3.md) · [SDK](../evidencescene/spatial_runtime.py)

| Published example | What someone can verify | Remaining integration work |
| --- | --- | --- |
| [Four-camera pouring replay](demo/replay.html) | Inspect the carton, cup and robot in a calibrated frame at a recorded instant. The solid models come from dimensions and robot CAD. | The viewer scrubs a recording. It has no path for committing a correction and observing a planner's response. |
| [Red cylinder on main](assets/examples/red-cylinder/state.json) | Two simulated RGB-D views support a dimensioned solid and two different geometric decisions at revision 4. The host supplied the identity, pose and shape class. | The solid approximates the observed extent. Picking an arbitrary triangle needs a mapping back to supported geometry. The task checks establish neither contact feasibility nor a successful grasp. |
| [Operator–agent handoff](demo/) | Six simulated approaches quantify the effect of a 181 mm target edit. Browser buttons replay the recorded choices. The released terminal example makes real SDK selections on a synthetic tabletop. | A user can rerun the SDK handoff without SIRA. Repeating the arm experiment requires the matching SIRA checkout. Operator workload and physical outcomes remain unmeasured. |
| [Paper and real-scene replays](../papers/evidencescene/main.tex) | Cookiejar frame 38 checks that 11 exported vertices and a machine query refer to one publication. Another experiment times both readers on a repeated 37-frame recording. | Neither experiment follows a person correcting a recognizable physical object through a subsequent robot plan and observed outcome. |

## Contract findings reproduced on main

We replayed the [public RGB-D capture](assets/examples/red-cylinder/rgbd.npz) using the frames, hints and calibration in the [example](../examples/shared_object.py). Each independent probe below starts with a new runtime. The task and selection probes use `red_cylinder` in `sim_world`. These are specific counterexamples. Their frequency in deployment is unmeasured.

| Priority and condition | Observed SDK result | Criterion for closing the gap |
| --- | --- | --- |
| P0 · Unknown task name | At revision 4, `handle_grasp` with its default 28 mm offset yields `hold`. The typo `handel_grasp` yields `target_available` at the entity origin. The fallback evaluates position only and drops the grasp-axis constraints. | A caller can enumerate the supported tasks. Unknown tasks cannot issue a usable target. Explicit point-only tasks keep their declared semantics. |
| P0 · Delayed camera bundle | Ingest the captured bundle at 5,000 ms, then again at 72 ms on the same clock. The second entity publication reports 5,000 ms. A body query at 5,000 ms reports age 0 and returns a target. | Retain the original capture time or reject the out-of-order update. A delayed frame cannot renew an entity's freshness. |
| P1 · Live stream stalls | With just the 72 ms publication, revalidating a body query with the default clock arguments returns a target. Passing 2,072,000,001 ns on the sensor clock returns `hold` under the default 2,000 ms age limit. | A live caller can distinguish replay time from dispatch time and withhold expired targets while the camera is silent. |
| P1 · Camera contributes no depth | Replace all wrist depths with zero and keep its calibration. The snapshot lists only `front_top` as contributing and zero corroborated surfels, while rig observability reports rank 6/6 across two cameras. The rig calculation constructs landmark observations for every configured camera. | The reported rig rank uses actual camera–landmark incidence and exposes missing cross-view support. The rig diagnostic and the entity's separate pose gate must be evaluated independently. |
| P1 · Pick misses the object | Submit `target_xyz_m=[10,10,10]` with the correct entity and displayed cursor. The runtime commits vertex 98 near `[0.35119,0.00812,1.09891]` m. Coordinate picking has no maximum snap distance. | A miss leaves the selection intact. A successful pick identifies the rendered entity and supported location within a declared tolerance. |

The SDK also returns a candidate coordinate in the initial assessment of the unsupported handle. Its revalidation response correctly withholds the coordinate. Integrators should consume the revalidated point only on `target_available` and supply the dispatch time in the observation clock. Use indexed picks from the viewed revision until a host has validated its mesh hit testing. [Selection, freshness and query implementation](../evidencescene/spatial_runtime.py) · [Task evidence and revisions](../evidencescene/spatial_state.py)

## Which results should lead a release

Lead with the decision the shared state changed. On the two scripted target edits, the simulated arm finished 2.5–2.6 mm from the revised approach goal after revalidation and about 183 mm away using cached coordinates. The unchanged-target control was 2.6 mm under both policies. For speed, the hour-long Colab CPU replay delivered all 54,057 publications to both readers at 15 Hz. Decode-to-read p95 was 29.07 ms for the renderer and 28.95 ms for the machine reader. This timing ends at local consumption. [Arm endpoints](benchmarks/sira-retarget.json) · [Reader measurements](../benchmarks/receipts/v3/colab-endurance/shared-state-hour.json)

The following comparisons answer different adoption questions.

| Proposed advantage | Current evidence | Comparison needed for a broader claim |
| --- | --- | --- |
| Correct the intended target without restarting unrelated work | Nine deterministic simulator trials compared cached plans, replan-on-every-revision and dependency checks. The latter two reached all three inspection goals within 15 mm, with two replans and one replan respectively. Cached plans reached two goals. | Keep inputs and tracking fixed and compare all three policies over multiple objects, distractors and edits. Report goal errors, unnecessary replans and time to recovery. [Policy trials](../benchmarks/receipts/v3/so101-planning.json) |
| Give both consumers the same geometry at lower compute cost | In five paired runs on 37 recorded frames, a shared reconstruction and two independent reconstructions produced matching outputs. Median process CPU time fell from 496 to 244 ms (51%). Median run-level p95 to both outputs fell from 11.89 to 8.96 ms (25%). | Repeat on a target host at the intended camera load with display and planner connected. Publish accuracy, coverage, p95 and the host's time budget together. [Paired records](../benchmarks/receipts/v3/shared-computation/) |
| Let a planner use partial observations for a specific task | The cylinder demonstrates one supported and one unsupported target at the same pose. On 68 archived Laval updates the task-specific and full-pose gates made identical decisions for the tested depth and XYZ requirements. | On labeled occlusions compare always accept, reject the whole pose and task-specific checks. Count both erroneous releases and valid targets withheld. [Manuscript evaluation](../papers/evidencescene/main.tex) |
| Help an operator identify and correct the right object | The solid models and recorded views can be inspected. The published arm choices were scripted. | Give operators the same correction task with camera views alone and with the shared-object interface. Record wrong-object picks, time to a correct commit and the downstream plan result. |

Tracking AUC and tracker update latency measure one producer. v3.2.0rc1 covers two YCB development recordings. The 2.9–4.5× p95 latency ratio belongs to an earlier paired T4 run. Two of its nine recordings exceeded a 10% relative AUC gain. The proposed >0.93 YCB/Laval and >0.85 grasped DexYCB scores are development targets. [Release and comparison protocols](https://tiwater.github.io/evidencescene/benchmark/)

The next product acceptance case should follow one identifiable object through a physical RGB-D recording with documented calibration, identity source and pose source. Have a person pick a supported part on the solid, revise it after planning, then replay a dropout and an unrelated edit. Record the displayed and queried revisions, expected and actual agent decisions, incorrect target releases, unnecessary holds and missed picks with denominators. Time the correction from commit to planner consumption at p50 and p95. Measure physical task success separately if an arm executes the plan. These measurements would support claims about usability and deployment speed.

## Historical documentation review · November 26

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
