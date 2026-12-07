"""Predeclared landmark-ablation and jitter/physics tests on fresh K1 scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from itertools import product
import json
import math
from pathlib import Path
import time

import numpy as np

from adaptive_control import TimingRunner
from contact_study import OUT, C, DT, anchors, as_ticks, contact_runs, replay, write_json
from run import CFG, DEFAULT_ASSETS, RESULTS, digest, scenes
from sim import Variant, clock_shape

CHECKS = {
    "seed": 2026120787, "scene_count": 8, "clips": ["dance1","dance2"],
    "doses_m_s": [.9,1.3], "directions_deg": [0,90,180,270],
    "jitter_ms": [40,60,80], "offsets_ms": [-40,-20,20,40],
    "variants": ["nominal","fine-dt","long-pulse","low-friction"],
    "landmark_advance_ms": 40, "landmark_decision_ms": 40, "landmark_push_lead_ms": 240,
    "notch_radius_s": .08, "notch_age_s": {"protected":.20,"later-notch":.36},
    "warp": {"ramp_s":.12,"plateau_s":.32},
}


def displacement(age, offset, profile):
    ramp = CHECKS["warp"]["ramp_s"]
    plateau = CHECKS["warp"]["plateau_s"]
    magnitude, rate = clock_shape(age,ramp,plateau)
    center = CHECKS["notch_age_s"].get(profile)
    radius = CHECKS["notch_radius_s"]
    if center is not None and abs(age-center)<radius:
        x = math.pi*(age-center)/radius
        magnitude -= .5*(1.+math.cos(x))
        rate += .5*math.pi/radius*math.sin(x)
    return offset*magnitude,offset*rate


def equivalent_ramp(shift, velocity, ramp, hold):
    """The original controller only reads shift and its derivative from its clock."""
    if abs(shift) < 1e-14:
        assert abs(velocity)<1e-7
        return 0.,0.
    slope = velocity/shift
    angle = math.atan2(math.pi,abs(slope)*ramp)
    age = 2*ramp*angle/math.pi
    scale = shift/(math.sin(angle)**2)
    return scale, age if slope>=0 else 2*ramp+hold-age


class LandmarkRunner(TimingRunner):
    def __init__(self,*args):
        super().__init__(*args)
        self.profile = "full"
        self.schedule_span = 2*CHECKS["warp"]["ramp_s"]+CHECKS["warp"]["plateau_s"]

    def step(self, frame, heading, last, pending, previous, offset, age, wrench, monitor=None):
        shift, velocity = displacement(age,offset,self.profile)
        scale, angle = equivalent_ramp(shift,velocity,self.cfg["ramp_s"],self.cfg["hold_s"])
        return super().step(frame,heading,last,pending,previous,scale,angle,wrench,monitor)


VARIANTS = {
    "nominal":Variant(),
    "fine-dt":Variant("fine-dt",physics_dt_s=.001),
    "long-pulse":Variant("long-pulse",pulse_s=.12),
    "low-friction":Variant("low-friction",friction_multiplier=.75),
}


def representative_anchors(nominal):
    selections = anchors(nominal)
    groups = {kind:[(t,k,e) for t,k,e in selections if k==kind] for kind in ("land","lift","steady")}
    return [groups["land"][1],groups["land"][4],groups["lift"][1],groups["steady"][1]]


def touchdown_before(nominal):
    labels = [s.support if s is not None else None for s in nominal.states]
    step = as_ticks(CHECKS["landmark_push_lead_ms"]/1000.)
    last = len(labels)-1-as_ticks(C["primary_horizon_s"])
    events = [tick for tick,before,after in contact_runs(labels,2)
              if before in ("left","right") and after=="double"
              and as_ticks(.60) <= tick-step <= last]
    if len(events)<2:
        return []
    later = next((tick for tick in events if tick>=events[0]+as_ticks(.55)),None)
    return [(tick-step,tick) for tick in (events[0],later) if tick is not None]


def test_group(stage,clip,scene,variant_name,assets):
    idx,mu,roll,pitch = scene
    variant = VARIANTS[variant_name]
    detector = json.loads((RESULTS/"adaptive"/"detector.json").read_text())["detector"]
    runner_cls = LandmarkRunner if stage=="landmark" else TimingRunner
    nominal_runner = runner_cls(CFG,clip,assets,Variant(),mu,roll,pitch)
    orig = nominal_runner.nominal()
    if stage=="landmark":
        pairs = [(onset,"land",event) for onset,event in touchdown_before(orig)]
        interventions = [(0,0,"keep")]+[(40,40,n) for n in ("full","protected","later-notch")]
    else:
        pairs = representative_anchors(orig)
        interventions = [(0,0,"keep")]+[(t,a,f"{t}:{a}") for t,a in product(CHECKS["jitter_ms"],CHECKS["offsets_ms"])]
    runner = nominal_runner if variant_name=="nominal" else runner_cls(CFG,clip,assets,variant,mu,roll,pitch)
    nominal = orig if runner is nominal_runner else runner.nominal()
    results = []
    for onset,kind,event in pairs:
        for direction,dose in product(CHECKS["directions_deg"],CHECKS["doses_m_s"]):
            row = {"clip":clip,"scene":idx,"tick":onset,"context":kind,"nominal_event_tick":event,
                   "variant":variant_name,"direction":direction,"dose":dose,"friction":mu,"roll":roll,"pitch":pitch,
                   "eligible":nominal.states[onset] is not None,"outcomes":{}}
            if not row["eligible"]:
                # Preserve assigned contexts even if a variant could not reach its branch.
                row["outcomes"] = {n:{"rejoin_1500":False,"fall_1500":True,"terminal_rejoin":False,"full_fall":True}
                                   for _,_,n in interventions}
                results.append(row)
                continue
            for decision,offset,name in interventions:
                if stage=="landmark":
                    runner.profile = name
                out,_ = replay(runner,nominal,onset,direction,dose,decision,offset,detector,kind)
                for key in ("features","alarm_ms","sham_before_onset"):
                    del out[key]
                row["outcomes"][name] = out
            results.append(row)
    return results


def check_mapping():
    ramp,hold=CFG["ramp_s"],CFG["hold_s"]
    for profile in ("protected","later-notch","full"):
        for age in np.linspace(-.1,.8,300):
            d,dv = displacement(age,.04,profile)
            assert 1+dv>0
            equivalent,at=equivalent_ramp(d,dv,ramp,hold)
            g,dg=clock_shape(at,ramp,hold)
            np.testing.assert_allclose([equivalent*g,equivalent*dg],[d,dv],atol=2e-12)


def run(stage,assets,workers):
    check_mapping()
    OUT.mkdir(exist_ok=True)
    file = Path(__file__)
    lock = dict(CHECKS,asset_lock_sha256=digest(OUT/"development-lock.json"),
                source_sha256=digest(file),base_source_sha256=digest(file.with_name("contact_study.py")))
    lock_file=OUT/"checks-lock.json"
    if lock_file.is_file() and json.loads(lock_file.read_text()) != lock:
        raise RuntimeError("Protocol/source drift")
    if not lock_file.exists():
        write_json(lock_file,lock)
    kinds = ["nominal"] if stage=="landmark" else CHECKS["variants"]
    selected_scenes = scenes(CHECKS["seed"],CHECKS["scene_count"])
    all_rows=[]
    start=time.monotonic()
    jobdir=OUT/"_jobs"/stage
    jobdir.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={}
        for clip,scene,kind in product(CHECKS["clips"],selected_scenes,kinds):
            checkpoint = jobdir/f"{clip}-{scene[0]}-{kind}.json"
            if checkpoint.is_file():
                all_rows.extend(json.loads(checkpoint.read_text()))
            else:
                pending[pool.submit(test_group,stage,clip,scene,kind,assets)] = checkpoint
        for f in as_completed(pending):
            rows=f.result()
            write_json(pending[f],rows)
            all_rows.extend(rows)
            print(f"{stage} {pending[f].stem}: {len(all_rows)} total matched contexts including variants",flush=True)
    all_rows.sort(key=lambda r:(r["clip"],r["scene"],r["tick"],r["direction"],r["dose"],r["variant"]))
    path=OUT/(stage+".jsonl.gz")
    with path.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped:
        for row in all_rows:
            zipped.write((json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode())
    write_json(OUT/(stage+"-run.json"),dict(rows=len(all_rows),sha256=digest(path),
               branches=sum(len(r["outcomes"]) for r in all_rows if r["eligible"]),
               runtime_s=round(time.monotonic()-start,2)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("landmark","jitter"))
    parser.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    run(args.stage,args.assets.resolve(),args.workers)
