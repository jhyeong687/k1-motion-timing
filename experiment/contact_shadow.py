"""Test whether short, force-blind shadow rollouts can choose recovery actions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import math
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from contact_attitude import AttitudeRunner, run_trial
from contact_attitude_alert import write_gzip
from contact_study import DT, OUT, write_json
from robotis import product as quat_product, yaw_quat
from run import CFG, DEFAULT_ASSETS, digest, scenes
from sim import Snapshot, STATE, TrialMonitor, Variant


PLAN = {
    "clips": ["dance1", "dance2", "squat"],
    "scene_seed": 2026120873,
    "n_scenes": 8,
    "ticks": [47, 94, 141, 192],
    "doses_m_s": [.75, 1.05, 1.35],
    "directions": [0, 90, 180, 270],
    "pulse_ms": [100, 140],
    "decision_ms": 80,
    "forecast_horizons_ms": [160, 320, 480],
    "shadow_friction": [.84, 1.16],
    "arm_set": {"keep": [0, 0], "advance": [40, 0], "delay": [-40, 0],
                "attitude": [0, 4], "combined": [40, 4]},
    "rank": "mean normalized joint and torso tracking violation in latter half of forecast; "
            "penalty for early shadow fall; robust score is worst across two hidden-friction models",
    "switching": "keep unless chosen shadow score improves by at least 0.08",
    "primary": "320 ms worst-case shadow; compare against keep and every fixed arm under matched decision delay",
    "information": "post-push simulator integration snapshot at the decision; shadow plant "
                   "never receives future external force, true friction, future fall, or rejoin label",
    "scope": "privileged simulation-state diagnostic, scheduled 80 ms intervention, offline latency measurement",
}


def snapshot_at_decision(runner, snap, onset, decision, force):
    runner.restore(snap)
    runner.max_correction_deg = 0
    last, pending, previous = snap.last_action, snap.pending_ctrl, snap.previous_sensors
    for frame in range(onset, decision):
        last, pending, previous = runner.step(frame, snap.heading, last, pending, previous, 0., 0., force)
    model, data = runner.sim.model, runner.sim.data
    state = np.empty(mj.mj_stateSize(model, STATE))
    mj.mj_getState(model, data, state, STATE)
    return Snapshot(state, snap.heading, last.copy(), pending.copy(), previous, snap.force_angle, snap.support)


def tracking_violation(runner, frame, heading):
    obs = runner.sensors()
    joint = np.sqrt(np.mean((obs.position - runner.sim.ref_q[frame]) ** 2))
    qt = quat_product(obs.orientation, yaw_quat(obs.position[runner.sim.waist_idx]))
    reference = quat_product(heading, runner.sim.ref_torso[frame])
    torso = math.degrees(2 * math.acos(min(1., abs(float(np.dot(qt, reference))))))
    return max(0., joint / CFG["rejoin_rms_rad"] - 1.) + max(0., torso / CFG["rejoin_torso_deg"] - 1.)


def forecast(runner, decision, state, shift, tilt):
    runner.restore(state)
    runner.max_correction_deg = tilt
    monitor = TrialMonitor(runner)
    last, pending, previous = state.last_action, state.pending_ctrl, state.previous_sensors
    violation = [tracking_violation(runner, decision, state.heading)]
    time_marks = {round(ms / 1000. / DT): str(ms) for ms in PLAN["forecast_horizons_ms"]}
    scores = {}
    for step in range(1, max(time_marks) + 1):
        frame = decision + step - 1
        last, pending, previous = runner.step(frame, state.heading, last, pending, previous, shift / 1000.,
                                              (step - 1) * DT, (0., 0.), monitor)
        violation.append(tracking_violation(runner, frame + 1, state.heading))
        if step in time_marks:
            score = float(np.mean(violation[step // 2:]))
            if monitor.first_fall_s is not None:
                score += 10. + max(0., 1. - monitor.first_fall_s / (step * DT))
            scores[time_marks[step]] = score
    return scores


def choose(scores):
    # Dictionary order matches the manifest's controller order, including exact ties.
    selected = min(scores, key=scores.__getitem__)
    return selected if scores["keep"] - scores[selected] >= .08 else "keep"


def group(clip, scene, assets):
    seed_idx, mu, roll, pitch = scene
    shadows = [AttitudeRunner(CFG, clip, assets, Variant(), value, roll, pitch)
               for value in PLAN["shadow_friction"]]
    cases = []
    for width in PLAN["pulse_ms"]:
        actual = AttitudeRunner(CFG, clip, assets, Variant(pulse_s=width / 1000.), mu, roll, pitch)
        nominal = actual.nominal()
        mass = float(actual.sim.model.body_subtreemass[0])
        for tick, direction, dose in product(PLAN["ticks"], PLAN["directions"], PLAN["doses_m_s"]):
            decision = tick + round(PLAN["decision_ms"] / 1000. / DT)
            bearing_rad = nominal.states[tick].force_angle + math.radians(direction)
            force = mass * dose / actual.variant.pulse_s
            wrench = force * np.array([math.cos(bearing_rad), math.sin(bearing_rad)])
            state = snapshot_at_decision(actual, nominal.states[tick], tick, decision, wrench)
            start = time.perf_counter()
            predictions = {
                arm: [forecast(shadow, decision, state, shift, tilt) for shadow in shadows]
                for arm, (shift, tilt) in PLAN["arm_set"].items()
            }
            forecast_ms = 1000 * (time.perf_counter() - start)
            policies = {}
            for horizon in PLAN["forecast_horizons_ms"]:
                key = str(horizon)
                policies["worst-" + key] = choose(
                    {name: max(value[key] for value in scores) for name, scores in predictions.items()})
                policies["single-" + key] = choose({name: scores[0][key] for name, scores in predictions.items()})
            logged = {}
            for arm, (shift, tilt) in PLAN["arm_set"].items():
                action_time = decision if shift or tilt else None
                logged[arm] = run_trial(actual, nominal, tick, force, math.degrees(bearing_rad), action_time, shift, tilt)
            cases.append({"clip": clip, "scene": seed_idx, "tick": tick, "direction": direction, "dose": dose,
                          "pulse_ms": width, "policies": policies, "forecasts": predictions,
                          "forecast_wall_ms": forecast_ms, "outcomes": logged})
    return cases


def run(assets, workers):
    lock = dict(PLAN, source_sha256=digest(Path(__file__)),
                attitude_sha256=digest(Path(__file__).with_name("contact_attitude.py")))
    target = OUT / "shadow-lock.json"
    if target.exists() and json.loads(target.read_text()) != lock:
        raise RuntimeError("Shadow simulation protocol changed")
    write_json(target, lock)
    checkpoint = OUT / "_jobs" / "shadow"
    checkpoint.mkdir(parents=True, exist_ok=True)
    begin = time.monotonic()
    specifications = list(product(PLAN["clips"], scenes(PLAN["scene_seed"], PLAN["n_scenes"])))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        remaining = {}
        for clip, scene in specifications:
            key = checkpoint / f"{clip}-{scene[0]}.json"
            if key.is_file():
                rows.extend(json.loads(key.read_text()))
            else:
                remaining[executor.submit(group, clip, scene, assets)] = key
        for task in as_completed(remaining):
            result = task.result()
            write_json(remaining[task], result)
            rows.extend(result)
            print(f"Shadow forecast: {len(rows)} cases archived", flush=True)
    rows.sort(key=lambda row: (row["clip"], row["scene"], row["tick"], row["direction"], row["dose"], row["pulse_ms"]))
    path = OUT / "shadow.jsonl.gz"
    write_gzip(path, rows)
    write_json(OUT / "shadow-run.json", {
        "scenarios": len(rows), "true_rollouts": sum(len(row["outcomes"]) for row in rows),
        "shadow_rollouts": sum(len(row["forecasts"]) * len(PLAN["shadow_friction"]) for row in rows),
        "seconds": round(time.monotonic() - begin, 2), "sha256": digest(path),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.assets.resolve(), args.workers)
