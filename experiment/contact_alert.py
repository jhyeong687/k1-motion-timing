"""Evaluate a phase-normalized online change detector at matched sham risk."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import lfilter

from contact_sensor_audit import SensorAuditRunner
from contact_study import OUT, write_json
from run import CFG, DEFAULT_ASSETS, RESULTS, digest, scenes
from sim import Variant

PLAN = {
    "clips":["dance1","dance2","squat"],"seeds":{"fit":2026120801,"calibrate":2026120805,"final":2026120809},
    "fit_per_clip":12,"calibrate_per_clip":30,"final_per_clip":30,
    "arrival_ms":120,"pulse_ms":[100,220],"doses_m_s":[.3,.6,.9,1.3],
    "joint_initial_phase_noise_scales":[0.,.75,1.5],
    "conformal_alpha":.02,"lowpass_poles":[.55,.85],"phase_smoothing_frames":5,
}


class Recorder(SensorAuditRunner):
    def observation(self,frame,sensor=None):
        summary,groups=super().observation(frame,sensor)
        if self.record is not None:
            self.record[frame]=groups
        return summary,groups


def record_group(part,idx,scene,assets):
    clip=PLAN["clips"][idx]
    sid,mu,roll,pitch=scene
    row = dict(clip=clip,scene=sid,sham=[],pushed=[])
    widths = PLAN["pulse_ms"] if part=="final" else [100]
    profile=PLAN["joint_initial_phase_noise_scales"][sid%len(PLAN["joint_initial_phase_noise_scales"])]
    for width in widths:
        runner=Recorder(CFG,clip,assets,Variant(pulse_s=width/1000.),mu,roll,pitch)
        runner.additive_errors=[x*profile for x in runner.synthetic_errors(PLAN["seeds"][part]+idx*1000+sid)]
        runner.record=None
        nominal=runner.nominal()
        if not row["sham"]:
            row["sham"]=nominal.groups[:-1].tolist()
        if part!="final":
            continue
        phase=[49,77,103,130,165][sid%5]
        direction=[0,90,180,270][(sid//5)%4]
        mass=float(runner.sim.model.body_subtreemass[0])
        import math
        world_angle=math.degrees(nominal.states[phase].force_angle)+direction
        disable_trigger={"threshold":1e6,"scale":[1.,1.,1.,1.],"warmup_ticks":20,"persistence":2}
        for dose in PLAN["doses_m_s"]:
            runner.record=nominal.groups.copy()
            res,*_=runner.rollout(nominal,phase,mass*dose/(width/1000.),world_angle,detector=disable_trigger)
            row["pushed"].append(dict(onset=phase,pulse_ms=width,dose=dose,first_fall=res["first_fall_s"],
                                      series=runner.record[:-1].tolist()))
    return row


def phase_model(rows):
    fit={}
    smooth=np.ones(PLAN["phase_smoothing_frames"])/PLAN["phase_smoothing_frames"]
    for clip in PLAN["clips"]:
        x=np.array([r["sham"] for r in rows if r["clip"]==clip])
        center=np.median(x,axis=0)
        deviation=np.median(np.abs(x-center[None,:,:]),axis=0)*1.4826
        baseline=[]; scale=[]
        for i in range(center.shape[1]):
            for series,target in ((center,baseline),(deviation,scale)):
                padded=np.pad(series[:,i],(2,2),mode="edge")
                target.append(np.convolve(padded,smooth,mode="valid"))
        regularized=np.maximum(np.asarray(scale).T,np.quantile(deviation,.45,axis=0)*.6+.002)
        fit[clip]=(np.asarray(baseline).T,regularized)
    return fit


def scores(series,clip,phase,old):
    x=np.asarray(series)
    center, scale=phase[clip]
    z=np.minimum(15.,np.maximum(0.,(x-center)/scale))
    old_val=np.max(x/old["scale"],axis=1)
    maximum=np.max(z,axis=1)
    # Two consecutive samples match the frozen baseline's persistence rule.
    old_score=np.minimum(old_val,np.r_[0.,old_val[:-1]])
    one=np.minimum(maximum,np.r_[0.,maximum[:-1]])
    low,high=PLAN["lowpass_poles"]
    weak=np.sqrt(np.mean(z*z,axis=1))
    hybrid=np.maximum(lfilter([1.-low],[1.,-low],weak),lfilter([1.-high],[1.,-high],weak))
    return {"old":old_score[20:],"phase-instant":one[20:],"phase-temporal":hybrid[20:]}


def evaluate(fit,calibration,final):
    phase=phase_model(fit)
    old=json.loads((RESULTS/"adaptive"/"detector.json").read_text())["detector"]
    calibration_sets=[scores(r["sham"],r["clip"],phase,old) for r in calibration]
    q=min(len(calibration),int(np.ceil((len(calibration)+1)*(1.-PLAN["conformal_alpha"]))))
    thresholds={name:float(np.sort([c[name].max() for c in calibration_sets])[q-1])
                for name in ("phase-instant","phase-temporal")}
    thresholds["old"]=old["threshold"]
    def event(score,bound):
        eligible=np.flatnonzero(score>bound)
        return int(eligible[0]+20) if eligible.size else None
    outcomes=[]
    for r in final:
        sham=scores(r["sham"],r["clip"],phase,old)
        entry=dict(clip=r["clip"],scene=r["scene"],
                   sham={name:event(score,thresholds[name]) for name,score in sham.items()},pushed=[])
        for episode in r["pushed"]:
            collection=scores(episode["series"],r["clip"],phase,old)
            base={k:v for k,v in episode.items() if k!="series"}
            for name,score in collection.items():
                tick=event(score,thresholds[name])
                latency=(tick-episode["onset"])*20 if tick is not None else None
                fall=episode["first_fall"]
                base[name]=dict(latency_ms=latency,valid=(
                    latency is not None and 0<latency<=PLAN["arrival_ms"] and (fall is None or latency/1000.<fall)))
            entry["pushed"].append(base)
        outcomes.append(entry)
    return thresholds,outcomes


def run(assets,workers):
    lock=dict(PLAN,source_sha256=digest(Path(__file__)),synthetic_sensor_sha256=digest(Path(__file__).with_name("contact_sensor_audit.py")),
              old_detector_sha256=digest(RESULTS/"adaptive"/"detector.json"))
    write_json(OUT/"alert-lock.json",lock)
    start=time.monotonic()
    data={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in ("fit","calibrate","final"):
            queue=[]
            for idx in range(len(PLAN["clips"])):
                queue.extend(pool.submit(record_group,part,idx,s,assets) for s in scenes(PLAN["seeds"][part]+idx,PLAN[f"{part}_per_clip"]))
            data[part]=[f.result() for f in queue]
            print(f"Detector {part}: {len(data[part])} fresh episodes",flush=True)
    thresholds,results=evaluate(data["fit"],data["calibrate"],data["final"])
    path=OUT/"alert.jsonl.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped:
        for row in results:
            zipped.write((json.dumps(row,separators=(",",":"))+"\n").encode())
    write_json(OUT/"alert-run.json",dict(sham=len(results),pushes=sum(len(r["pushed"]) for r in results),thresholds=thresholds,
                secs=round(time.monotonic()-start,2),sha256=digest(path)))
    print(json.loads((OUT/"alert-run.json").read_text()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    run(args.assets.resolve(),args.workers)
