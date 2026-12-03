// The browser selects a recorded branch. All agent decisions and coordinates come from the SDK checks.
const byId = (id) => document.getElementById(id);
const targets = [...document.querySelectorAll("[data-pick]")];
const next = byId("next");
const reset = byId("reset");
const response = byId("response");
const outcome = byId("outcome");
const coordinates = (point) => `[${point.map((n) => n.toFixed(5)).join(", ")}] m`;

function start(receipt) {
  const baseline = receipt.cases.unchanged;
  let run;

  function showSelection(label, point) {
    byId("selection").textContent = label;
    byId("position").textContent = coordinates(point);
  }

  function showAgentFields(label, value, point) {
    byId("field-label").textContent = label;
    byId("agent-value").textContent = value;
    byId("agent-point").textContent = JSON.stringify(point);
    byId("agent-fields").hidden = false;
  }

  function showInitial() {
    run = null;
    reset.hidden = next.hidden = response.hidden = outcome.hidden = true;
    response.open = false;
    byId("json").textContent = "";
    for (const button of targets) {
      button.disabled = false;
      button.setAttribute("aria-pressed", String(button.dataset.pick === "A"));
    }
    const initial = baseline.revalidated;
    showSelection("Planned target A", initial.initial_selection_m);
    showAgentFields("planned_revision", initial.checks[0].planned_cursor.revision, initial.initial_selection_m);
    byId("revision").textContent = `Planned at revision ${initial.checks[0].planned_cursor.revision}`;
    byId("decision").textContent = "Plan ready for A";
    byId("explanation").textContent = "Choose a point in the image to run the agent’s pre-motion check.";
  }

  function showOutcome() {
    byId("distance-label").textContent = `Final distance to the inspection goal, ${receipt.inspection_clearance_m * 1000} mm above the selected point.`;
    byId("cached-error").textContent = `${run.cached.error_to_latest_goal_mm.toFixed(1)} mm`;
    byId("checked-error").textContent = `${run.revalidated.error_to_latest_goal_mm.toFixed(1)} mm`;
    const moved = run !== baseline;
    byId("checked-photo").src = moved ? "approach-revalidated.webp" : "approach-cached.webp";
    byId("checked-photo").alt = `Simulated arm at the approach position over ${moved ? "B" : "A"}.`;
    outcome.hidden = false;
  }

  function showCheck(index) {
    const checks = run.revalidated.checks;
    const check = checks[index];
    showAgentFields("decision", check.decision, check.scene_point_m);
    const changed = check.planned_cursor.revision !== check.cursor.revision;
    byId("revision").textContent = changed
      ? `Plan revision ${check.planned_cursor.revision} → scene revision ${check.cursor.revision}`
      : `Plan and scene at revision ${check.cursor.revision}`;
    byId("json").textContent = JSON.stringify(checks.slice(0, index + 1), null, 2);
    response.hidden = false;
    next.hidden = index + 1 >= checks.length;

    if (check.decision === "invalidate_plan") {
      byId("decision").textContent = "Discard the plan for A";
      byId("explanation").textContent = `The operator changed the target. The SDK returned ${check.decision} with reason ${check.reason}. The old assessment returns no coordinates.`;
    } else if (check.decision === "target_available") {
      const label = run === baseline ? "A" : "B";
      byId("decision").textContent = `Target ${label} is available`;
      byId("explanation").textContent = `The agent received ${coordinates(check.scene_point_m)} from the current selection. The simulator used this point to compute the inspection approach.`;
      showOutcome();
    } else {
      byId("decision").textContent = "Hold the plan";
      byId("explanation").textContent = check.reason;
    }
  }

  for (const button of targets) {
    button.addEventListener("click", () => {
      const label = button.dataset.pick;
      run = label === "A" ? baseline : receipt.cases.left_to_right;
      for (const option of targets) {
        option.disabled = true;
        option.setAttribute("aria-pressed", String(option === button));
      }
      showSelection(`Selected target ${label}`, run.revalidated.latest_selection_m);
      reset.hidden = false;
      showCheck(0);
      (next.hidden ? reset : next).focus({ preventScroll: true });
    });
  }
  next.addEventListener("click", () => {
    showCheck(1);
    response.querySelector("summary").focus({ preventScroll: true });
  });
  reset.addEventListener("click", () => {
    showInitial();
    targets[1].focus({ preventScroll: true });
  });
  showInitial();
}

try {
  const result = await fetch("../benchmarks/trax-retarget.json");
  if (!result.ok) throw new Error(result.statusText);
  start(await result.json());
} catch {
  byId("selection").textContent = "Targets unavailable";
  byId("decision").textContent = "Could not load the recorded run";
  byId("explanation").textContent = "Reload the page to retry, or open the recorded inputs and responses below.";
}
