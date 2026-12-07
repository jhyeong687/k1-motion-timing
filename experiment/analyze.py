"""Stage-lock and analyze paired scene-level risk and motion rejoin."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import math

import numpy as np

from run import CFG, DEFAULT_ASSETS, RESULTS, asset_hashes, digest, source_hashes

METRICS=("acute_fall","late_fall","full_fall","terminal_rejoin","stable_unrejoined")


def load(stage):
    with gzip.open(RESULTS/(stage+".csv.gz"),"rt",newline="") as f:
        return list(csv.DictReader(f))


def val(row,key):
    return float(row[key]=="True")


def pairing(rows):
    lookup={}
    for r in rows:
        k=(int(r["scene"]),int(r["onset_tick"]),int(r["direction_deg"]),
           float(r["dose_m_s"]),int(r["clock_offset_ms"]))
        if k in lookup:
            raise ValueError(f"duplicate {k}")
        lookup[k]=r
    return lookup


def scene_effects(rows,offset,metric,select=lambda r:True):
    by_scene=defaultdict(list)
    lookup=pairing(rows)
    for k,r in lookup.items():
        s,t,d,j,a=k
        if a!=0 or d<0 or not select(r):
            continue
        active=lookup[(s,t,d,j,offset)]
        sham=lookup[(s,t,-1,0.,0)]
        active_sham=lookup[(s,t,-1,0.,offset)]
        by_scene[s].append(val(active,metric)-val(r,metric)-val(active_sham,metric)+val(sham,metric))
    return np.array([np.mean(v) for _,v in sorted(by_scene.items())])


def freeze(assets):
    cal=load("calibrate")
    v=scene_effects(cal,-40,"acute_fall")
    expected=CFG["scene_development_n"]
    if len(v)!=expected:
        raise RuntimeError("Calibration scenes missing")
    std=float(v.std(ddof=1))
    need=math.ceil(((1.96+.84)*std/CFG["power_target_effect"])**2)
    pool=CFG["scene_counts"]
    selected=next((n for n in pool if n>=need),pool[-1])
    result={"protocol_revision":CFG["revision"],"primary_comparison":"delay_vs_original_sham_adjusted_acute_fall",
            "calibration_scenes":len(v),"calibration_scene_sd":std,"normal_approximation_target_n":need,
            "confirmation_scenes":selected,"estimation_only_by_power_cap":need>pool[-1],
            "calibration_sha256":digest(RESULTS/"calibrate.csv.gz"),"experiment_hashes":source_hashes(),
            "asset_hashes":asset_hashes(assets)}
    path=RESULTS/"frozen.json"
    data=json.dumps(result,indent=2)+"\n"
    if path.exists() and path.read_text()!=data:
        raise RuntimeError("Existing holdout lock differs")
    path.write_text(data)
    return result


def ci(values,seed_delta=0):
    v=np.array(values)
    rng=np.random.default_rng(CFG["bootstrap_seed"]+seed_delta)
    replicates=v[rng.integers(len(v),size=(12000,len(v)))].mean(axis=1)
    return {"mean":float(v.mean()),"ci95":np.quantile(replicates,[.025,.975]).tolist(),
            "upper_onesided95":float(np.quantile(replicates,.95)),"scene_n":len(v)}


def stats(rows):
    n=len(rows)
    data={key:int(sum(val(r,key) for r in rows)) for key in METRICS}
    assert data["full_fall"]==data["acute_fall"]+data["late_fall"]
    assert n==data["full_fall"]+data["terminal_rejoin"]+data["stable_unrejoined"]
    return {"n":n,**data,"mean_rmse_deg":float(np.mean([float(r["tracking_rmse_deg"]) for r in rows]))}


def sham_cost(rows,offset):
    paired=pairing(rows)
    scenes=defaultdict(list)
    for (s,t,d,j,a),row in paired.items():
        if d==-1 and a==0:
            scenes[s].append(float(paired[(s,t,d,j,offset)]["tracking_rmse_deg"])-float(row["tracking_rmse_deg"]))
    return ci([np.mean(v) for v in scenes.values()])


def analyze():
    main=load("confirm")
    sens=load("sensitivity")
    dev=load("develop")
    offsets=CFG["timing_offsets_ms"]
    arms={a:stats([r for r in main if int(r["clock_offset_ms"])==a and int(r["direction_deg"])>=0]) for a in offsets}
    shams={a:stats([r for r in main if int(r["clock_offset_ms"])==a and int(r["direction_deg"])==-1]) for a in offsets}
    effects={a:{m:ci(scene_effects(main,a,m)) for m in METRICS} for a in (-40,40)}
    per_dir={d:{a:ci(scene_effects(main,a,"acute_fall",lambda r:int(r["direction_deg"])==d))
                for a in (-40,40)} for d in CFG["direction_deg"]}
    variant_rows=defaultdict(list)
    for row in sens:
        variant_rows[row["variant"]].append(row)
    scenarios={int(r["scene"]) for r in sens}
    ticks={int(r["onset_tick"]) for r in sens}
    dose=CFG["sensitivity_dose_m_s"]
    variant_rows["paired_nominal"]=[r for r in main if int(r["scene"]) in scenarios and int(r["onset_tick"]) in ticks
                                     and float(r["dose_m_s"]) in (0.,dose)]
    sensitivity={v:{a:{m:ci(scene_effects(rs,a,m)) for m in ("acute_fall","full_fall","terminal_rejoin")}
                   for a in (-40,40)} for v,rs in variant_rows.items()}
    sham=sham_cost(main,-40)
    primary=effects[-40]["acute_fall"]
    return {
        "frozen":json.loads((RESULTS/"frozen.json").read_text()),
        "development":stats([r for r in dev if int(r["direction_deg"])>=0]),
        "arms":arms,"shams":shams,"effects":effects,"direction_effects":per_dir,"sensitivity":sensitivity,
        "sham_delay_rmse_delta_deg":sham,
        "meets_primary_improvement":primary["mean"]<=-CFG["power_target_effect"] and primary["ci95"][-1]<0
                                   and sham["upper_onesided95"]<=CFG["sham_rmse_tolerance_deg"],
        "runs":{name:json.loads((RESULTS/(name+"_run.json")).read_text())
                for name in ("develop","calibrate","confirm","sensitivity")},
    }


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=["freeze","report"])
    p.add_argument("--assets",type=type(DEFAULT_ASSETS),default=DEFAULT_ASSETS)
    args=p.parse_args()
    result=freeze(args.assets.resolve()) if args.task=="freeze" else analyze()
    if args.task=="report":
        (RESULTS/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result if args.task=="freeze" else
                     {k:result[k] for k in ("arms","shams","effects","sham_delay_rmse_delta_deg",
                                          "meets_primary_improvement","runs")},indent=2))
