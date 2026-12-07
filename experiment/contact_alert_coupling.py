"""Cross fixed phase intervention with an independently evaluated acquisition policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
from pathlib import Path
import time

from adaptive_control import TimingRunner
from contact_alert_verify import PLAN
from contact_analysis import read
from contact_study import OUT, write_json
from run import CFG, DEFAULT_ASSETS, digest, scenes
from sim import Variant

METHODS=("keep","scheduled-60","frozen","raw-recalibrated","pooled-temporal","phase-temporal")
SPLIT={
    "intervention":"+40 ms at each first alarm, including pre-push alarms",
    "primary_endpoint":"1.50 s rejoin on all assigned 240 ms pulse scenarios",
    "primary_contrasts":["phase-temporal minus raw-recalibrated","phase-temporal minus frozen"],
    "secondary":["all pulse scenarios", "end rejoin", "full fall", "keep"],
    "estimates":"paired differences aggregated within fresh scene",
    "warm_start":"retain full integration state and previous action at the earlier of onset and decision",
    "end_guard":"skip an intervention when fewer than 480 ms remain in the motion",
    "scope":"detector scores from independent run are causal and shared with each branch until its first alarm",
}


def branch(runner, nominal, onset, force, world_angle, decision, offset):
    metrics,_,_,trace,first=runner.rollout(nominal,onset,force,world_angle,
                                         decision=decision,offset=offset,trace=True)
    t=onset-first+75
    tolerance=math.degrees(CFG["rejoin_rms_rad"])
    clock_restored = not offset or decision + round(runner.schedule_span / .02) <= onset + 65
    rejoined=(len(trace)>t and clock_restored and (metrics["first_fall_s"] is None or metrics["first_fall_s"]>1.5)
              and all(a[2] <= tolerance and a[3] <= CFG["rejoin_torso_deg"] for a in trace[t-10:t+1]))
    return {"rejoin_1500":rejoined,"terminal_rejoin":metrics["terminal_rejoin"],"full_fall":metrics["full_fall"],
            "first_fall_s":metrics["first_fall_s"],"applied_tick":decision+1 if offset else None}


def execute(row, assets, scene):
    clip,sid=row["clip"],row["scene"]
    _,mu,roll,pitch=scene
    wrappers={}
    outcomes=[]
    for trial in row["pushed"]:
        width=trial["pulse_ms"]
        if width not in wrappers:
            runner=TimingRunner(CFG,clip,assets,Variant(pulse_s=width/1000.),mu,roll,pitch)
            wrappers[width]=(runner,runner.nominal())
        runner,nominal=wrappers[width]
        tick=trial["onset"]
        direction=[0,90,180,270][(sid//5)%4]
        world_angle=math.degrees(nominal.states[tick].force_angle)+direction
        mass=float(runner.sim.model.body_subtreemass[0])
        force=mass*trial["dose"]/(width/1000.)
        base=branch(runner,nominal,tick,force,world_angle,None,0)
        expected=trial["first_fall"]
        if expected is not None:
            assert base["first_fall_s"] is not None and abs(base["first_fall_s"]-expected)<1e-9
        else:
            assert base["first_fall_s"] is None
        decisions={"keep":None,"scheduled-60":tick+3}
        for name in METHODS[2:]:
            event=trial[name]["latency_ms"]
            decision = None if event is None else tick+event//20
            too_late = decision is not None and decision + round(runner.schedule_span / .02) > len(nominal.states)-1
            decisions[name]=None if too_late else decision
        replays={None:base}
        for decision in decisions.values():
            if decision not in replays:
                replays[decision]=branch(runner,nominal,tick,force,world_angle,decision,40)
        outcomes.append({"clip":clip,"scene":sid,"tick":tick,"direction":direction,"pulse_ms":width,
                         "dose":trial["dose"],"acquisition_delay_ticks":row["acquisition_delay_ticks"],
                         "outcomes":{name:replays[decision] for name,decision in decisions.items()},
                         "rollouts":len(replays)})
    return outcomes


def run(assets, workers):
    lock=dict(SPLIT,source_sha256=digest(Path(__file__)),acquisition_lock_sha256=digest(OUT/"alert-verification-lock.json"),
              timing_source_sha256=digest(Path(__file__).with_name("adaptive_control.py")))
    path=OUT/"coupling-lock.json"
    if path.is_file() and json.loads(path.read_text())!=lock:
        raise RuntimeError("Detector-policy coupling protocol drift")
    write_json(path,lock)
    data=read("alert-verification")
    start=time.monotonic()
    contexts={clip:scenes(PLAN["seeds"]["final"]+i,PLAN["final_per_clip"]) for i,clip in enumerate(PLAN["clips"])}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(execute,row,assets,contexts[row["clip"]][row["scene"]]) for row in data]
        cases=[]
        for i,f in enumerate(pending,1):
            cases.extend(f.result())
            if i%30==0:
                print(f"Detector plus fixed intervention: {i}/{len(data)} independent scene groups",flush=True)
    path=OUT/"coupling.jsonl.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped:
        for row in cases:
            zipped.write((json.dumps(row,separators=(",",":"))+"\n").encode())
    write_json(OUT/"coupling-run.json",{"n":len(cases),"runs":sum(r["rollouts"] for r in cases),
                                      "seconds":round(time.monotonic()-start,2),"sha256":digest(path)})
    print(json.loads((OUT/"coupling-run.json").read_text()),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    parser.add_argument("--workers",type=int,default=7)
    args=parser.parse_args()
    run(args.assets.resolve(),args.workers)
