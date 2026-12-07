"""Run paired timing interventions around repeated K1 support transitions."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from itertools import groupby, product
import json
import math
from pathlib import Path
import platform
import time

import mujoco as mj
import numpy as np
import onnxruntime as ort

from adaptive_control import TimingRunner, alarm_tick, triggers, HISTORY
from robotis import support_label
from run import CFG, DEFAULT_ASSETS, RESULTS, asset_hashes, digest, scenes
from sim import TrialMonitor, Variant

SOURCE = Path(__file__)
PROTOCOL = SOURCE.with_name("contact_protocol.json")
C = json.loads(PROTOCOL.read_text())
P = C["development"]
OUT = RESULTS / "contact"
DT = CFG["control_dt_s"]


def as_ticks(seconds):
    return round(seconds / DT)


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def drift_lock(assets):
    chosen_files = (
        SOURCE, PROTOCOL, SOURCE.with_name("adaptive_control.py"),
        SOURCE.with_name("sim.py"), SOURCE.with_name("robotis.py"), SOURCE.with_name("protocol.json"),
        RESULTS / "adaptive" / "detector.json",
    )
    provenance = {
        "sources": {path.name: digest(path) for path in chosen_files},
        "assets": asset_hashes(assets),
        "versions": {"mujoco": mj.__version__, "onnxruntime": ort.__version__, "numpy": np.__version__,
                     "machine": platform.machine()},
    }
    file = OUT / "development-lock.json"
    if file.is_file():
        if json.loads(file.read_text()) != provenance:
            raise RuntimeError("Existing run was locked to different sources, assets or versions")
    else:
        write_json(file, provenance)
    return digest(file)


def contact_runs(labels, dwell):
    start = 0
    previous_label = None
    previous_length = 0
    for label, group in groupby(labels):
        length = sum(1 for _ in group)
        if min(length, previous_length) >= dwell:
            yield start, previous_label, label
        start += length
        previous_label = label
        previous_length = length


def anchors(nominal):
    """Choose only from clean motion. Selection never reads a perturbed result."""
    labels = [snap.support if snap is not None else None for snap in nominal.states]
    first = as_ticks(C["start_s"])
    last = len(labels) - 1 - as_ticks(C["primary_horizon_s"])
    deltas = [as_ticks(ms / 1000) for ms in P["reference_delta_ms"]]
    events = list(contact_runs(labels, as_ticks(C["support_dwell_s"])))
    transitions = [e[0] for e in events]
    landings = [tick for tick, before, after in events
                if before in ("left", "right") and after == "double"
                and max(first + 2, as_ticks(.82)) <= tick <= last - 2]
    if not landings:
        raise ValueError("No touchdown within the fixed observation window")
    later = next(x for x in landings if x >= landings[0] + as_ticks(.65))
    lifts = [tick for tick, before, after in events
             if before == "double" and after in ("left", "right")
             and first + 2 <= tick <= last - 2
             and min(abs(tick - x) for x in (landings[0], later)) >= 5]
    anchor_points = []
    for kind, event in (("land", landings[0]), ("land", later), ("lift", lifts[0])):
        anchor_points.extend((event + d, kind, event) for d in deltas)
    for target in (1.15, 2.55, 3.55):
        candidates = [i for i in range(first,last+1) if labels[i] == "double"
                      and min(abs(i-t) for t in transitions) >= 6
                      and all(abs(i-a[0]) >= 5 for a in anchor_points)]
        nearest = min(candidates, key=lambda x: (abs(x - target / DT), x))
        anchor_points.append((nearest, "steady", None))
    assert len(anchor_points) == len({a[0] for a in anchor_points}) == P["anchors_per_scene"]
    return sorted(anchor_points)


def contact_time(observations, direction, start_tick):
    for t, before, after in contact_runs(observations, as_ticks(C["support_dwell_s"])):
        if t < start_tick:
            continue
        if direction == "land" and before in ("left", "right") and after == "double":
            return t * DT
        if direction == "lift" and before == "double" and after in ("left", "right"):
            return t * DT
    return None


def replay(runner, nominal, onset, direction, dose, decision_ms, offset_ms, detector,
           transition, *, trace=False):
    if onset is None or nominal.states[onset] is None:
        raise ValueError("Undefined nominal branch")
    sim = runner.sim
    snap = nominal.states[onset]
    runner.restore(snap)
    decision = as_ticks(decision_ms / 1000)
    runner.return_time = runner.schedule_span + (decision * DT if offset_ms else 0.)
    monitor = TrialMonitor(runner, trace)
    mass = float(sim.model.body_subtreemass[0])
    angle = snap.force_angle + math.radians(direction)
    axis = np.array([math.cos(angle), math.sin(angle)])
    pulse = axis * (mass * dose / runner.variant.pulse_s)
    outcome_tick = as_ticks(C["primary_horizon_s"])
    contact_ticks = as_ticks(C["contact_window_s"])
    contacts = []
    alarm = None
    phase_features = {}
    start = max(0, onset-HISTORY+1)
    groups = deque(nominal.groups[start:onset], maxlen=HISTORY)
    errors = deque(nominal.inputs[start:onset], maxlen=HISTORY)
    prefix_velocity = None
    is_control = offset_ms == 0
    first_sham_alarm = alarm_tick(nominal.groups[:onset], detector) if is_control else None
    last, pending, previous = snap.last_action, snap.pending_ctrl, snap.previous_sensors
    for t, frame in enumerate(range(onset, len(sim.ref_q))):
        active = bool(dose) and t < as_ticks(runner.variant.pulse_s)
        monitor.sample(frame, t, snap.heading, active)
        if t <= contact_ticks:
            feet, _ = sim.contact_summary()
            contacts.append(support_label(*feet))
        if t == 10:
            mj.mj_subtreeVel(sim.model, sim.data)
            prefix_velocity = float(sim.data.subtree_linvel[sim.pelvis,:2] @ axis)
        if t == outcome_tick:
            current = monitor.metrics(t * DT)
            primary = bool(current["terminal_rejoin"])
            fall_by_horizon = bool(current["full_fall"])
        if is_control and (alarm is None or t in (0, 3, 6)):
            state = previous if runner.variant.sensor_delay_ticks else None
            errors_at_t, rms = runner.observation(frame, state)
            groups.append(rms)
            errors.append(errors_at_t)
            if alarm is None and triggers(groups, frame, detector):
                alarm = t
            if t in (0, 3, 6) or t == alarm:
                phase_features[str(t)] = runner.features(frame,errors)
        if frame + 1 < len(sim.ref_q):
            last, pending, previous = runner.step(
                frame, snap.heading, last, pending, previous, offset_ms / 1000.,
                (t-decision) * DT, pulse if active else (0.,0.), monitor)
    metrics = monitor.metrics((len(sim.ref_q)-1-onset)*DT)
    if not trace:
        # Retain the complete clip endpoints and the preregistered fixed-horizon outcome.
        metrics = {name: metrics[name] for name in (
            "terminal_rejoin", "full_fall", "acute_fall", "late_fall", "first_fall_s", "tracking_rmse_deg")}
    return dict(metrics, rejoin_1500=primary, fall_1500=fall_by_horizon,
                first_transition_s=contact_time(contacts, transition, decision+1) if transition != "steady" else None,
                com_heading_velocity_200ms=prefix_velocity,
                alarm_ms=20 * alarm if alarm is not None else None,
                sham_before_onset=first_sham_alarm is not None, features=phase_features),monitor.records


def execution(job):
    clip, scene, assets, lock_hash = job
    index, friction, roll, pitch = scene
    detector = json.loads((RESULTS / "adaptive" / "detector.json").read_text())["detector"]
    runner = TimingRunner(CFG, clip, assets, Variant(), friction, roll, pitch)
    nominal = runner.nominal()
    trials = []
    for tick, event_type, event_tick in anchors(nominal):
        for direction, dose in [(-1,0.)]+list(product(P["directions"], P["doses"])):
            actions = [(0,0)] if direction < 0 else [(0,0)]+list(product(P["decision_ms"],P["offset_ms"]))
            row = {"clip": clip, "scene": index, "tick": tick, "onset_s": tick*DT,
                   "context": event_type, "nominal_event_tick": event_tick,
                   "support": nominal.states[tick].support, "direction": direction, "dose": dose,
                   "friction": friction, "roll": roll, "pitch": pitch, "outcomes": {}}
            for decision, offset in actions:
                value, _ = replay(runner,nominal,tick,direction,dose,decision,offset,detector,event_type)
                if not offset:
                    row["features"] = value.pop("features")
                    row["alarm_ms"] = value.pop("alarm_ms")
                    row["sham_before_onset"] = value.pop("sham_before_onset")
                else:
                    for key in ("features","alarm_ms","sham_before_onset"):
                        value.pop(key)
                row["outcomes"][f"{decision}:{offset}"] = value
            trials.append(row)
    return {"lock_sha256": lock_hash, "clip": clip, "scene": index, "rows": trials}


def run(assets, workers):
    OUT.mkdir(exist_ok=True)
    checkpoints = OUT / "_jobs"
    checkpoints.mkdir(exist_ok=True)
    locked = drift_lock(assets)
    clips = P["clips"]
    descriptions = [(clip,scene) for clip,scene in product(clips,scenes(P["seed"],P["scenes"]))]
    pending = {}
    results = []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as workers:
        for clip, scene in descriptions:
            checkpoint = checkpoints / f"{clip}-{scene[0]}.json"
            if checkpoint.is_file():
                data = json.loads(checkpoint.read_text())
                if data["lock_sha256"] != locked:
                    raise RuntimeError(f"{checkpoint} does not match locked run")
                results.append(data)
            else:
                future = workers.submit(execution,(clip,scene,assets,locked))
                pending[future] = checkpoint
        for future in as_completed(pending):
            data = future.result()
            write_json(pending[future],data)
            results.append(data)
            print(f"{len(results)}/{len(descriptions)} {data['clip']} scene {data['scene']} complete",flush=True)
    rows = [r for g in sorted(results,key=lambda g:(g["clip"],g["scene"])) for r in g["rows"]]
    branches = sum(len(r["outcomes"]) for r in rows)
    assert len(rows) == 864 and branches == 10080
    path = OUT / "development.jsonl.gz"
    tmp = path.with_suffix(".tmp.gz")
    with tmp.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode())
    tmp.replace(path)
    write_json(OUT/"development-run.json", {"pushed":sum(bool(r["dose"]) for r in rows), "sham_branches":96,
                 "simulated_branches": branches, "scene_replays":len(results), "seconds":round(time.monotonic()-start,2),
                 "data_sha256":digest(path), "lock_sha256":locked})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    run(args.assets.resolve(),args.workers)
