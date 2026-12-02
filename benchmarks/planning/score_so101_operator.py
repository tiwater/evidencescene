"""Summarize matched SO-101 trial event files, retaining interrupted trials."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median


def summarize(paths):
    groups = defaultdict(list)
    seen = set()
    protocol = None
    targets = {}
    for path in paths:
        raw = path.read_bytes()
        # Flushed events are newline terminated. A partial last line can
        # result from interruption and supplies no complete observation.
        lines = raw.splitlines(keepends=True)
        events = []
        for line in lines:
            try:
                events.append(json.loads(line))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if line.endswith(b"\n"):
                    raise
                break
        if not events or events[0]["event"] != "trial_start":
            raise ValueError(f"{path}: missing trial start")
        start = events[0]
        trial_id = start["trial_id"]
        if trial_id in seen:
            raise ValueError(f"Duplicate trial ID {trial_id}")
        seen.add(trial_id)
        fields = ("backend", "config_sha256", "cloud_sha256", "cameras", "tolerance_m", "max_commands_per_stage")
        settings = {key: start[key] for key in fields}
        if protocol is not None and settings != protocol:
            raise ValueError(f"{path}: protocol differs")
        protocol = settings
        mode, source = start["mode"], start["input_source"]
        if (mode, source) not in {("manual", "terminal"), ("manual", "scripted"), ("assisted", "terminal"),
                                  ("assisted", "scripted"), ("autonomous", "planner")}:
            raise ValueError(f"{path}: invalid mode or input source")
        changed = restored = None
        takeovers = 0
        previous = -1
        for i, event in enumerate(events):
            kind, stamp = event["event"], event["elapsed_ns"]
            if stamp < previous or (kind == "trial_end" and i != len(events) - 1) or (kind == "trial_start" and i):
                raise ValueError(f"{path}: inconsistent event order")
            previous = stamp
            if kind in ("initial_target", "target_changed"):
                geometry = [event["vertex"], event["goal_m"]]
                if targets.setdefault(kind, geometry) != geometry:
                    raise ValueError(f"{path}: mismatched {kind}")
                if kind == "target_changed":
                    changed = stamp
            elif kind == "endpoint" and event["stage"] == 1 and event["success"]:
                if changed is None:
                    raise ValueError(f"{path}: recovery before target change")
                restored = stamp - changed
            elif kind == "takeover":
                takeovers += 1
        end = events[-1]
        finished = end["event"] == "trial_end"
        if finished and (end["recovery_ns"] != restored or end["takeovers"] != takeovers
                         or end["completed"] != (restored is not None)):
            raise ValueError(f"{path}: terminal summary disagrees with events")
        window = end.get("recovery_observation_ns") if finished else None
        if changed is not None and not finished:
            window = previous - changed
        if finished and ((window is None) != (changed is None)
                         or (changed is not None and not (0 <= (restored or 0) <= window <= previous - changed))):
            raise ValueError(f"{path}: invalid recovery observation window")
        groups[(mode, source)].append(dict(trial_id=trial_id, operator=start["operator"],
            sha256=hashlib.sha256(raw).hexdigest(), completed=finished and end["completed"],
            interrupted=not finished, takeovers=takeovers, recovery_ns=restored,
            recovery_observation_ns=window))
    rows = []
    for (mode, source), trials in sorted(groups.items()):
        recovered = [t["recovery_ns"] for t in trials if t["recovery_ns"] is not None]
        censored = [t["recovery_observation_ns"] for t in trials if t["recovery_ns"] is None
                    and t["recovery_observation_ns"] is not None]
        rows.append(dict(mode=mode, input_source=source, attempts=len(trials),
                         completions=sum(t["completed"] for t in trials),
                         interrupted=sum(t["interrupted"] for t in trials),
                         takeovers_per_attempt=sum(t["takeovers"] for t in trials)/len(trials),
                         recovered=len(recovered), median_recovery_ns=median(recovered) if recovered else None,
                         unrecovered_windows_ns=censored, trials=sorted(trials, key=lambda t: t["trial_id"])))
    return dict(protocol=protocol, targets=targets, groups=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path)
    print(json.dumps(summarize(parser.parse_args().trials), indent=2))
