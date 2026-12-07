"""Estimate timing uplift relative to keeping the clock on the robust K1 grid."""
from collections import defaultdict, deque
import argparse
import json
import math
from pathlib import Path

import numpy as np

from adaptive_control import HISTORY, TimingRunner
from contact_analysis import keyed, read
from contact_checks import CHECKS
from contact_study import OUT, DT, write_json
from robotis import matrix
from run import CFG, DEFAULT_ASSETS, digest
from sim import Variant

ACTIONS=(0,-40,-20,20,40)
PLAN={"training_source":"original K1 jitter/dynamics grid",
      "features":"reference and six causal proprioceptive samples ending at the scheduled 60 ms",
      "targets":"rejoin in every assigned condition minus always keeping the clock",
      "strategy":"fallback to keep unless paired uplift is positive above the threshold",
      "ridge":[10.,35.,100.], "thresholds":[.02,.04,.07,.10,.15,.22],
      "groups":"outer leave-one-motion or physical-scene-number out; hyperparameters chosen within the outer split",
      "safety":"unit equally weighted 60 ms nominal full-clip outcome"}


def causal_features(runner,nominal,tick,direction,dose):
    snap=nominal.states[tick]
    runner.restore(snap)
    mass=float(runner.sim.model.body_subtreemass[0])
    heading=snap.force_angle+math.radians(direction)
    pulse=mass*dose/runner.variant.pulse_s*np.array([math.cos(heading),math.sin(heading)])
    last,pending,previous=snap.last_action,snap.pending_ctrl,snap.previous_sensors
    history=deque(nominal.inputs[max(0,tick-HISTORY+1):tick],maxlen=HISTORY)
    raw=[]
    for rel in range(4):
        i=tick+rel
        sensors=runner.sensors()
        residual,groups=runner.observation(i,sensors)
        history.append(residual)
        direction_error=matrix(sensors.orientation).T[:,2]-runner.gravity[i]
        tangent=runner.sim.ref_dq[i]
        residual_q=sensors.position-runner.sim.ref_q[i]
        estimated_phase_offset=float(residual_q @ tangent)/(float(tangent @ tangent)+.3)
        raw.append(np.r_[groups,direction_error,sensors.gyro,estimated_phase_offset])
        if rel<3:
            last,pending,previous=runner.step(i,snap.heading,last,pending,previous,0.,0.,pulse)
    feature=runner.features(tick+3,history)
    compressed=np.concatenate((feature["phase"],raw[-1],np.mean(raw,axis=0),raw[-1]-raw[0]))
    return {"phase":feature["phase"],"compressed":compressed,"full":feature["sensor"]}


def vectors(assets, rows):
    buckets=defaultdict(list)
    for row in rows:
        buckets[row["clip"],row["scene"]].append(row)

    output=[]
    for batch in buckets.values():
        sample=batch[0]
        runner=TimingRunner(CFG,sample["clip"],assets,Variant(),sample["friction"],sample["roll"],sample["pitch"])
        nominal=runner.nominal()
        output.extend((keyed(row),causal_features(runner,nominal,row["tick"],row["direction"],row["dose"]))
                      for row in batch)
    return dict(output)


def fit(features, rejoin_gain, fall_gain, ridge):
    center=features.mean(axis=0)
    scale=np.maximum(np.std(features,axis=0),.02)
    x=np.clip((features-center)/scale,-6.,6.)
    utility = rejoin_gain - .75*fall_gain
    intercept = utility.mean(axis=0)
    weights=np.linalg.solve(x.T@x+ridge*np.eye(x.shape[1]),x.T@(utility-intercept))
    return center,scale,weights,intercept


def predictions(model, features):
    center,scale,weights,intercept=model
    x=np.clip((features-center)/scale,-6.,6.)
    y=x@weights+intercept
    y[:,0]=0.
    return y


def decide(prediction,threshold):
    index=np.argmax(prediction,axis=1)
    gain=prediction[np.arange(len(index)),index]
    return np.where(gain>threshold,index,0)


def tune(feature, rejoin_gain, fall_gain, cluster):
    best=(-np.inf,100.,.22)
    for reg in PLAN["ridge"]:
        pooled=np.empty_like(rejoin_gain)
        for c in np.unique(cluster):
            train=cluster!=c
            hold=~train
            pooled[hold]=predictions(fit(feature[train],rejoin_gain[train],fall_gain[train],reg),feature[hold])
        for threshold in PLAN["thresholds"]:
            choice=decide(pooled,threshold)
            idx=np.arange(len(choice))
            delta=rejoin_gain[idx,choice].mean()
            harms=fall_gain[idx,choice].mean()
            value=delta-.75*max(0.,harms)
            if (value,reg,threshold)>best:
                best=value,reg,threshold
    return best[1:]


def run(assets):
    result=OUT/"selector-screen.json"
    settings=dict(PLAN,source_sha256=digest(Path(__file__)),grid_sha256=digest(OUT/"jitter.jsonl.gz"))
    write_json(OUT/"selector-screen-lock.json",settings)
    specs=defaultdict(dict)
    nominal=[]
    for row in read("jitter"):
        k=keyed(row)
        specs[k][row["variant"]]=row
        if row["variant"]=="nominal":
            nominal.append(row)
    features=vectors(assets,nominal)
    nominal=sorted(nominal,key=keyed)
    feature_sets={k:np.stack([features[keyed(r)][k] for r in nominal]) for k in ("phase","compressed","full")}
    robust=[]
    falls=[]
    for row in nominal:
        related=specs[keyed(row)]
        robust.append([int(all(item["outcomes"]["keep" if a==0 else f"{t}:{a}"]["rejoin_1500"]
                               for item in related.values() for t in CHECKS["jitter_ms"])) for a in ACTIONS])
        falls.append([int(row["outcomes"]["keep" if a==0 else f"60:{a}"]["full_fall"]) for a in ACTIONS])
    robust=np.asarray(robust)
    falls=np.asarray(falls)
    gain=robust-robust[:,[0]]
    fall_gain=falls-falls[:,[0]]
    groups=np.array([r["scene"] for r in nominal])
    clips=np.array([r["clip"] for r in nominal])
    index=np.arange(len(nominal))
    outputs={"scenarios":len(index),"base":int(robust[:,0].sum()),
             "oracle":int(np.any(robust,axis=1).sum()),"screens":{}}
    for mode,feature in feature_sets.items():
        summaries={}
        for label,outer in (("scene",groups),("motion",clips)):
            selected=np.zeros(len(index),dtype=int)
            choices={}
            for unit in np.unique(outer):
                train=outer!=unit
                test=~train
                reg,threshold=tune(feature[train],gain[train],fall_gain[train],groups[train])
                robust_model=fit(feature[train],gain[train],fall_gain[train],reg)
                selected[test]=decide(predictions(robust_model,feature[test]),threshold)
                choices[str(unit)]=(reg,threshold)
            changes=gain[index,selected]
            fear=fall_gain[index,selected]
            summaries[label]={"gain_pp":float(changes.mean()*100),"fall_pp":float(fear.mean()*100),
                              "rescued":int(np.sum(changes==1)),"lost":int(np.sum(changes==-1)),
                              "applied":int(np.count_nonzero(selected)),"fold_tuning":choices,
                              "clipwise":{m:float(changes[clips==m].mean()*100) for m in np.unique(clips)}}
        outputs["screens"][mode]=summaries
    write_json(result,outputs)
    print(json.dumps(outputs,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    args=p.parse_args()
    run(args.assets.resolve())
