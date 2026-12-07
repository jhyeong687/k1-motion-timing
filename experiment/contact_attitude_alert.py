"""Evaluate bounded posture and phase updates after frozen, causal alarms."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
from pathlib import Path
import time

from contact_alert_verify import PLAN as DETECTOR_PLAN
from contact_analysis import read
from contact_attitude import AttitudeRunner
from contact_study import DT, OUT, write_json
from run import CFG, DEFAULT_ASSETS, digest, scenes
from sim import Variant


PLAN = {
    "source": "alert-verification",
    "decision": "first alarm from independently fixed detector, including any pre-push alarms",
    "primary_ms": 240,
    "primary_contrasts": [
        ["phase-temporal-combined", "phase-temporal-advance"],
        ["phase-temporal-combined", "raw-recalibrated-combined"],
        ["phase-temporal-combined", "keep"],
    ],
    "control": "phase shifts use +/-40 ms; posture feedback is bounded by four degrees",
    "endpoint": "No first fall through onset+1.5 s and tracking thresholds over the final 0.2 s. "
                "An intervention that starts in or before the scoring window must have ended before it.",
    "late_alarms": "allow later effects on full-clip outcomes; if the alarm is past the scoring window "
                   "it cannot change earlier recovery",
    "scope": "earlier detector cohort replay; new control arms; MuJoCo only",
}


def score(runner, nominal, onset, force, direction, state):
    decision, offset, tilt = state
    runner.max_correction_deg = tilt
    metrics, _, _, trace, first = runner.rollout(
        nominal, onset, force, direction, decision=decision, offset=offset, trace=True
    )
    end = onset + round(1.5 / DT)
    start = end - round(.2 / DT)
    t = end - first
    fall = metrics["first_fall_s"]
    fall_1500 = fall is not None and fall <= 1.5
    window = trace[start - first:t + 1]
    threshold = math.degrees(CFG["rejoin_rms_rad"])
    window_matches = (len(window) == round(.2 / DT) + 1 and
                      all(row[2] <= threshold and row[3] <= CFG["rejoin_torso_deg"] for row in window))
    restored = (decision is None or decision >= end or
                decision + round(runner.schedule_span / DT) <= start)
    return {
        "rejoin_1500": bool(window_matches and restored and not fall_1500),
        "match_1500": bool(window_matches and not fall_1500),
        "fall_1500": bool(fall_1500),
        "terminal_rejoin": metrics["terminal_rejoin"],
        "full_fall": metrics["full_fall"],
        "first_fall_s": fall,
        "applied_tick": decision + 1 if decision is not None else None,
    }


def armed(runner, alarm, offset, tilt):
    if alarm is None or alarm + round(runner.schedule_span / DT) > len(runner.sim.ref_q) - 1:
        return None, 0, 0
    return alarm, offset, tilt


def contrast_arms(runner, tick, raw_alarm, phase_alarm):
    return {
        "keep": (None, 0, 0),
        "scheduled-combined": armed(runner, tick + 3, 40, 4),
        "raw-recalibrated-advance": armed(runner, raw_alarm, 40, 0),
        "raw-recalibrated-combined": armed(runner, raw_alarm, 40, 4),
        "phase-temporal-advance": armed(runner, phase_alarm, 40, 0),
        "phase-temporal-attitude": armed(runner, phase_alarm, 0, 4),
        "phase-temporal-combined": armed(runner, phase_alarm, 40, 4),
    }


def absolute_alarm(onset, trigger):
    latency_ms = trigger["latency_ms"]
    return None if latency_ms is None else onset + latency_ms // 20


def execute(row, assets, scene):
    clip, sid = row["clip"], row["scene"]
    _, friction, roll, pitch = scene
    wrappers = {}
    pushes = []
    for trial in row["pushed"]:
        width = trial["pulse_ms"]
        if width not in wrappers:
            runner = AttitudeRunner(CFG, clip, assets, Variant(pulse_s=width / 1000.), friction, roll, pitch)
            wrappers[width] = runner, runner.nominal()
        runner, nominal = wrappers[width]
        tick = trial["onset"]
        direction = (0, 90, 180, 270)[(sid // 5) % 4]
        bearing = math.degrees(nominal.states[tick].force_angle) + direction
        mass = float(runner.sim.model.body_subtreemass[0])
        force = mass * trial["dose"] / (width / 1000.)
        raw_alarm = absolute_alarm(tick, trial["raw-recalibrated"])
        phase_alarm = absolute_alarm(tick, trial["phase-temporal"])
        states = contrast_arms(runner, tick, raw_alarm, phase_alarm)
        independent = {
            state: score(runner, nominal, tick, force, bearing, state)
            for state in dict.fromkeys(states.values())
        }
        arms = {key: independent[state] for key, state in states.items()}
        expected = trial["first_fall"]
        actual = arms["keep"]["first_fall_s"]
        if not (expected is None and actual is None):
            assert expected is not None and actual is not None and math.isclose(expected, actual, abs_tol=1e-9)
        pushes.append({
            "clip": clip, "scene": sid, "tick": tick, "direction": direction,
            "pulse_ms": width, "dose": trial["dose"], "states": states,
            "outcomes": arms, "rollouts": len(independent),
        })

    # Verify clean tracking when an alarm is spuriously raised. No trial here
    # gets an artificial trigger, and the future-force input always remains zero.
    runner, nominal = wrappers[min(wrappers)]
    sham_arms = {"keep": (None, 0, 0)}
    for detector in ("raw-recalibrated", "phase-temporal"):
        at = row["sham"][detector]
        sham_arms[detector + "-combined"] = armed(runner, at, 40, 4)
    sham = {}
    for name, state in sham_arms.items():
        decision, offset, tilt = state
        # start the report at the alarm (or at frame zero for the baseline)
        origin = decision if decision is not None else 0
        runner.max_correction_deg = tilt
        result, *_ = runner.rollout(nominal, origin, 0., 0., decision=decision, offset=offset)
        sham[name] = {
            "effective_alarm": decision,
            "terminal_rejoin": result["terminal_rejoin"],
            "full_fall": result["full_fall"],
        }
    return pushes, {"clip": clip, "scene": sid, "outcomes": sham}


def write_gzip(path, rows):
    staging = path.with_suffix(".temporary")
    with staging.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipout:
        for row in rows:
            zipout.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    staging.replace(path)


def main(assets, workers):
    lock = dict(PLAN, source_sha256=digest(Path(__file__)),
                alarms_sha256=digest(OUT / "alert-verification.jsonl.gz"),
                controller_sha256=digest(Path(__file__).with_name("contact_attitude.py")))
    lock_path = OUT / "attitude-alert-lock.json"
    if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
        raise RuntimeError("Attitude alarm protocol or inputs changed")
    write_json(lock_path, lock)
    contexts = {clip: scenes(DETECTOR_PLAN["seeds"]["final"] + i, DETECTOR_PLAN["final_per_clip"])
                for i, clip in enumerate(DETECTOR_PLAN["clips"])}
    data = read(PLAN["source"])
    begin = time.monotonic()
    pushes, shams = [], []
    checkpoints = OUT / "_jobs" / "attitude-alert"
    checkpoints.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for row in data:
            clip, scene = row["clip"], row["scene"]
            key = checkpoints / f"{clip}-{scene}.json"
            if key.is_file():
                saved = json.loads(key.read_text())
                pushes.extend(saved["pushes"])
                shams.append(saved["sham"])
            else:
                futures[pool.submit(execute, row, assets, contexts[clip][scene])] = key
        for count, future in enumerate(as_completed(futures), len(shams) + 1):
            cases, sham = future.result()
            write_json(futures[future], {"pushes": cases, "sham": sham})
            pushes.extend(cases)
            shams.append(sham)
            if count % 15 == 0:
                print(f"Attitude after causal alarm: {count}/{len(data)} scene groups", flush=True)
    pushes.sort(key=lambda row: (row["clip"], row["scene"], row["pulse_ms"], row["tick"], row["dose"]))
    shams.sort(key=lambda row: (row["clip"], row["scene"]))
    path = OUT / "attitude-alert.jsonl.gz"
    sham_path = OUT / "attitude-alert-sham.jsonl.gz"
    write_gzip(path, pushes)
    write_gzip(sham_path, shams)
    write_json(OUT / "attitude-alert-run.json", {
        "scenarios": len(pushes), "sham_scenarios": len(shams), "rollouts": sum(row["rollouts"] for row in pushes),
        "seconds": round(time.monotonic() - begin, 2), "sha256": digest(path), "sham_sha256": digest(sham_path),
    })


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__)
    arguments.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    arguments.add_argument("--workers", type=int, default=5)
    args = arguments.parse_args()
    main(args.assets.resolve(), args.workers)
