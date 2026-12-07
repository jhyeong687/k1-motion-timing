"""Test a causal local reference-phase estimator with the original K1 tracking policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from adaptive_control import TimingRunner
from contact_alert_coupling import branch
from contact_study import OUT, DT, write_json
from robotis import matrix
from run import CFG, DEFAULT_ASSETS, digest, scenes
from sim import Variant

PLAN={
    "clips":["dance1","dance2","squat"],"seed":2026120837,"scene_count":8,
    "doses":[.70,1.0,1.30],"directions":[0,90,180,270],"decision_ms":60,
    "offsets_ms":[-80,-60,-40,-20,0,20,40,60,80],
    "lookahead_ticks":[0,3],"causal_history_ticks":6,
    "min_fit_improvement":.12,"outcomes":["rejoin_1500","terminal_rejoin","full_fall"],
    "fixed_comparison_ms":40
}


def pose_match(runner, records, decision, lookahead):
    s=runner.sim
    count=PLAN["causal_history_ticks"]
    prefix=records[-count:]
    t=np.arange(decision-len(prefix)+1,decision+1,dtype=int)
    observed=np.array([r[8][s.qpos_idx] for r in prefix])
    velocity=np.array([r[9][s.qvel_idx] for r in prefix])
    gravity=np.stack([matrix(r[8][3:7]).T[:,2] for r in prefix])
    phase_gravity=runner.gravity
    joint_scale=np.maximum(.30,np.std(s.ref_q,axis=0))
    weights=(np.arange(1,len(t)+1,dtype=float))
    weights /= weights.sum()
    target=observed+lookahead*DT*velocity
    scores=[]
    for shift in PLAN["offsets_ms"]:
        sample=np.clip(t+lookahead+round(shift/20),0,len(s.ref_q)-1)
        qerr=np.mean(((s.ref_q[sample]-target)/joint_scale)**2,axis=1)
        gerr=np.mean(((phase_gravity[np.clip(t+round(shift/20),0,len(s.ref_q)-1)]-gravity)/.30)**2,axis=1)
        scores.append(float(weights @ (qerr+.5*gerr)) + .0008*(shift/40)**2)
    zero=scores[PLAN["offsets_ms"].index(0)]
    best=int(np.argmin(scores))
    margin=(zero-scores[best])/max(zero,1e-8)
    return (PLAN["offsets_ms"][best] if margin>=PLAN["min_fit_improvement"] else 0),float(margin)


def job(clip, scene, assets):
    ix,mu,roll,pitch=scene
    runner=TimingRunner(CFG,clip,assets,Variant(),mu,roll,pitch)
    nominal=runner.nominal()
    result=[]
    for tick,direction,dose in product((51,102,148,200),PLAN["directions"],PLAN["doses"]):
        decision=tick+round(PLAN["decision_ms"]/20)
        mass=float(runner.sim.model.body_subtreemass[0])
        angle=np.degrees(nominal.states[tick].force_angle)+direction
        force=mass*dose/.1
        # Obtain only the unchanged prefix at the chosen decision. Full traces
        # are recorded for endpoint scoring by the paired reference branch.
        _,_,_,trace,start=runner.rollout(nominal,tick,force,angle,trace=True)
        assert start==tick
        # Last three clean states supplement the four post-onset states in the filter.
        prefix=[]
        for t in range(tick-2,tick):
            runner.restore(nominal.states[t])
            prefix.append((None,)*8+(runner.sim.data.qpos.copy(),runner.sim.data.qvel.copy()))
        info=prefix+trace[:decision-tick+1]
        named={"keep":(0,1.),"fixed":(PLAN["fixed_comparison_ms"],1.)}
        for steps in PLAN["lookahead_ticks"]:
            # Prefix indices are local; the matching phase is an absolute reference index.
            named[f"pose-{steps}"]=pose_match(runner,info,decision,steps)
        paired={}
        for shift,_ in named.values():
            if shift not in paired:
                paired[shift]=branch(runner,nominal,tick,force,angle,decision if shift else None,shift)
        result.append(dict(clip=clip,scene=ix,tick=tick,direction=direction,dose=dose,
                           label={name:{"offset_ms":offset,"fit_margin":margin} for name,(offset,margin) in named.items()},
                           outcomes={name:paired[offset] for name,(offset,_) in named.items()},rollouts=len(paired)))
    return result


def run(assets, workers):
    lock=dict(PLAN,source_sha256=digest(Path(__file__)),
              native_control_sha256=digest(Path(__file__).with_name("adaptive_control.py")))
    lockfile=OUT/"pose-timing-lock.json"
    if lockfile.is_file() and json.loads(lockfile.read_text())!=lock:
        raise RuntimeError("Pose-matching protocol changed")
    write_json(lockfile,lock)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        queued=[pool.submit(job,clip,scene,assets) for clip,scene in product(
            PLAN["clips"],scenes(PLAN["seed"],PLAN["scene_count"]))]
        cases=[]
        for i,f in enumerate(queued,1):
            cases.extend(f.result())
            print(f"Pose timing: {i}/{len(queued)} scene groups",flush=True)
    path=OUT/"pose-timing.jsonl.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped:
        for row in cases:
            zipped.write((json.dumps(row,separators=(",",":"))+"\n").encode())
    write_json(OUT/"pose-timing-run.json",{"cases":len(cases),"branches":sum(r["rollouts"] for r in cases),
                 "seconds":round(time.monotonic()-start,2),"data_sha256":digest(path)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    run(args.assets.resolve(),args.workers)
