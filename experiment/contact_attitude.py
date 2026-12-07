"""Compare bounded attitude-reference feedback with clock-only K1 interventions."""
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
from contact_alert_coupling import branch
from contact_study import OUT, write_json
from robotis import matrix, product as quat_product
from run import CFG, DEFAULT_ASSETS, digest, scenes
from sim import Variant, clock_shape, slerp

PLAN = {
    "clips":["dance1","dance2","squat"],"seed":2026120841,"scene_count":4,
    "ticks":[51,102,148,200],"directions":[0,90,180,270],"doses":[.70,1.,1.30],
    "decision_ms":60,"gravity_gain":.65,"angular_rate_gain_s":.10,"max_correction_deg":[4,8],
    "waveform":"same 480 ms clock envelope; no changes to joint reference",
    "comparison":["keep","delay","advance","attitude-4","attitude-8","advance+attitude-4"],
    "endpoints":["rejoin_1500","terminal_rejoin","full_fall"],
}


def roll_pitch_quaternion(rotation):
    size = np.linalg.norm(rotation)
    if size<1e-10:
        return np.array([1.,0.,0.,0.])
    vector = math.sin(size/2.)*rotation/size
    return np.array([math.cos(size/2.),*vector,0.])


class AttitudeRunner(TimingRunner):
    def __init__(self,*args):
        super().__init__(*args)
        self.max_correction_deg=0

    def step(self,frame,heading,last,pending,previous,offset,age,wrench,monitor=None):
        # Rollout supplies age from decision even with a zero clock offset.
        shape,_=clock_shape(age,self.cfg["ramp_s"],self.cfg["hold_s"])
        if not self.max_correction_deg or not shape:
            return super().step(frame,heading,last,pending,previous,offset,age,wrench,monitor)
        ref=float(frame+offset*shape/self.sim.step_dt)
        nearest=round(ref)
        if abs(ref-nearest)<1e-9:
            ref=float(nearest)
        low=int(math.floor(ref))
        high=min(low+1,len(self.sim.ref_q)-1)
        u=ref-low
        indexes=list(dict.fromkeys([low,high]))
        current=self.sensors()
        reference=self.sim.ref_quat
        nominal=slerp(reference[low],reference[high],u)
        g_obs=matrix(current.orientation).T[:,2]
        g_goal=matrix(nominal).T[:,2]
        gyro_ref=(1-u)*self.ref_gyro[low]+u*self.ref_gyro[high]
        roll_pitch=-PLAN["gravity_gain"]*np.cross(g_obs,g_goal)[:2]
        roll_pitch-=PLAN["angular_rate_gain_s"]*(current.gyro-gyro_ref)[:2]
        norm=np.linalg.norm(roll_pitch)
        bound=math.radians(self.max_correction_deg)
        correction=roll_pitch_quaternion(shape * roll_pitch * min(1.,bound/max(norm,1e-12)))
        originals=reference[indexes].copy()
        try:
            for i,q in zip(indexes,originals):
                reference[i]=quat_product(q,correction)
            return super().step(frame,heading,last,pending,previous,offset,age,wrench,monitor)
        finally:
            reference[indexes]=originals


def run_trial(runner,nominal,tick,force,world,decision,offset,tilt):
    runner.max_correction_deg=tilt
    result=branch(runner,nominal,tick,force,world,decision,offset)
    if tilt and not offset:
        result["applied_tick"]=decision+1
        # branch's generic restore rule follows the clock offset; tilt also ends after
        # 480 ms. In this schedule both returns always precede the endpoint by 0.2 s.
        assert decision+24<=tick+65
    return result


def group(clip,scene,assets):
    index,mu,roll,pitch=scene
    r=AttitudeRunner(CFG,clip,assets,Variant(),mu,roll,pitch)
    nominal=r.nominal()
    mass=float(r.sim.model.body_subtreemass[0])
    outcomes=[]
    for tick, direction, dose in product(PLAN["ticks"],PLAN["directions"],PLAN["doses"]):
        force=mass*dose/r.variant.pulse_s
        world=math.degrees(nominal.states[tick].force_angle)+direction
        decision=tick+3
        actions=((None,0,0),(decision,-40,0),(decision,40,0),
                 (decision,0,4),(decision,0,8),(decision,40,4))
        trial={a:run_trial(r,nominal,tick,force,world,*values) for a,values in zip(PLAN["comparison"],actions)}
        outcomes.append({"clip":clip,"scene":index,"tick":tick,"direction":direction,
                         "dose":dose,"outcomes":trial})
    return outcomes


def run(assets,workers):
    lock=dict(PLAN,source_sha256=digest(Path(__file__)),
              baseline_sha256=digest(Path(__file__).with_name("contact_alert_coupling.py")))
    lockfile=OUT/"attitude-lock.json"
    if lockfile.is_file() and json.loads(lockfile.read_text())!=lock:
        raise RuntimeError("Attitude feedback protocol changed")
    write_json(lockfile,lock)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(group,clip,scene,assets) for clip,scene in product(
            PLAN["clips"],scenes(PLAN["seed"],PLAN["scene_count"]))]
        rows=[]
        for i,f in enumerate(as_completed(jobs),1):
            rows.extend(f.result())
            print(f"Reference attitude: {i}/{len(jobs)} scene groups",flush=True)
    rows.sort(key=lambda r:(r["clip"],r["scene"],r["tick"],r["direction"],r["dose"]))
    path=OUT/"attitude.jsonl.gz"
    with path.open("wb") as f, gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row,separators=(",",":"))+"\n").encode())
    write_json(OUT/"attitude-run.json",{"cases":len(rows),"branches":sum(len(r["outcomes"]) for r in rows),
                                       "seconds":round(time.monotonic()-start,2),"data_sha256":digest(path)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    run(args.assets.resolve(),args.workers)
