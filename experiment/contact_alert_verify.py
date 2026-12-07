"""Independent confirmation of the phase-temporal detector at matched calibration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import lfilter

import contact_alert as development
from contact_study import OUT, write_json
from run import DEFAULT_ASSETS, RESULTS, digest, scenes

PLAN = dict(development.PLAN, seeds={"fit":2026120821,"calibrate":2026120825,"final":2026120829},
            fit_per_clip=16,calibrate_per_clip=40,final_per_clip=60,
            pulse_ms=[120,240],doses_m_s=[.45,.75,1.05,1.35],
            joint_initial_phase_noise_scales=[0.,.5,1.,2.],
            conformal_alpha=.01)
METHODS = ("frozen","raw-recalibrated","pooled-temporal","phase-temporal")


def record_new(part, idx, scene, assets):
    development.PLAN=PLAN
    return development.record_group(part,idx,scene,assets)


def global_model(rows):
    x=np.concatenate([np.array(r["sham"]) for r in rows])
    median=np.median(x,axis=0)
    scale=np.maximum(.002,1.4826*np.median(np.abs(x-median),axis=0))
    return median,scale


def detect_scores(series,clip,phase,normal,old,delay):
    x=np.asarray(series)
    scores=development.scores(x,clip,phase,old)
    z=np.minimum(15.,np.maximum(0.,(x-normal[0])/normal[1]))
    error=np.sqrt(np.mean(z*z,axis=1))
    temporal=np.maximum(lfilter([.45],[1.,-.55],error),lfilter([.15],[1.,-.85],error))[20:]
    profiles={"phase-temporal":scores["phase-temporal"],"pooled-temporal":temporal,
              "raw-recalibrated":scores["old"],"frozen":scores["old"]}
    if delay:
        profiles={k:np.r_[0.,v[:-1]] for k,v in profiles.items()}
    return profiles


def distribution(rows, phase, normal, old):
    return [detect_scores(row["sham"],row["clip"],phase,normal,old,row["scene"]%2)
            for row in rows]


def qualify(score,threshold):
    above=np.flatnonzero(score>threshold)
    return int(above[0]+20) if len(above) else None


def assess(data):
    development.PLAN=PLAN
    old=json.loads((RESULTS/"adaptive"/"detector.json").read_text())["detector"]
    phase=development.phase_model(data["fit"])
    normal=global_model(data["fit"])
    references=distribution(data["calibrate"],phase,normal,old)
    q=min(len(references),int(np.ceil((len(references)+1)*(1-PLAN["conformal_alpha"]))))
    thresholds={name:float(np.sort([c[name].max() for c in references])[q-1]) for name in METHODS}
    thresholds["frozen"]=old["threshold"]
    by_motion=[]
    for row in data["final"]:
        delay=row["scene"]%2
        sham=detect_scores(row["sham"],row["clip"],phase,normal,old,delay)
        result={"clip":row["clip"],"scene":row["scene"],"acquisition_delay_ticks":delay,
                "sham":{name:qualify(val,thresholds[name]) for name,val in sham.items()},"pushed":[]}
        for push in row["pushed"]:
            profile=detect_scores(push["series"],row["clip"],phase,normal,old,delay)
            trial={k:v for k,v in push.items() if k!="series"}
            for name,values in profile.items():
                tick=qualify(values,thresholds[name])
                latency=(tick-push["onset"])*20 if tick is not None else None
                fall=push["first_fall"]
                trial[name]={"latency_ms":latency,"valid":latency is not None and 0<latency<=PLAN["arrival_ms"]
                             and (fall is None or latency/1000.<fall)}
            result["pushed"].append(trial)
        by_motion.append(result)
    return thresholds,by_motion


def run(assets,workers):
    spec=dict(PLAN,comparators=METHODS,primary_population="240 ms pulses pooled over the four assigned magnitudes",
              utility="first alarm within 120 ms and before a fall with no pre-onset alarm",
              lossless_scores="for every comparator, the earliest alarm determines the assigned result",
              source_sha256=digest(Path(__file__)),building_block_sha256=digest(Path(development.__file__)))
    path=OUT/"alert-verification-lock.json"
    spec=json.loads(json.dumps(spec))
    if path.is_file() and json.loads(path.read_text())!=spec:
        raise RuntimeError("Verification protocol changed")
    write_json(path,spec)
    data={}
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in ("fit","calibrate","final"):
            queue=[]
            for idx in range(len(PLAN["clips"])):
                queue.extend(pool.submit(record_new,part,idx,s,assets)
                             for s in scenes(PLAN["seeds"][part]+idx,PLAN[f"{part}_per_clip"]))
            data[part]=[x.result() for x in queue]
            print(f"Verification {part}: {len(data[part])} fresh episodes",flush=True)
    thresholds,results=assess(data)
    file=OUT/"alert-verification.jsonl.gz"
    with file.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped:
        for row in results:
            zipped.write((json.dumps(row,separators=(",",":"))+"\n").encode())
    write_json(OUT/"alert-verification-run.json",dict(sham=len(results),pushes=sum(len(r["pushed"]) for r in results),
          thresholds=thresholds,seconds=round(time.monotonic()-start,2),sha256=digest(file)))
    print(json.loads((OUT/"alert-verification-run.json").read_text()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    run(args.assets.resolve(),args.workers)
