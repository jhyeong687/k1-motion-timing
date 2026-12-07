"""Stress the previous K1 alarm on fresh runs and synthetic measurement noise."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from itertools import product
import json
import math
from pathlib import Path
import time

import numpy as np

from adaptive_control import TimingRunner, alarm_tick
from contact_study import C, OUT, write_json
from robotis import matrix
from run import CFG, DEFAULT_ASSETS, RESULTS, digest, scenes
from sim import Variant

PLAN = {
    "clips":["dance1","dance2"], "scenes_per_clip":30, "seed":2026120789,
    "sensor_seed":2026120791, "pulse_ms":[100,220], "doses_m_s":[.3,.6,.9,1.3],
    "basis":["gyroscope rad/s","gravity direction","joint rad","joint rad/s"],
    "white_std":[.05,.010,.003,.05], "episode_bias_std":[.025,.005,.002,.02],
    "temporal_autocorrelation":.65, "target_detection_ms":120,
}


class SensorAuditRunner(TimingRunner):
    def synthetic_errors(self,seed):
        count,dofs = len(self.sim.ref_q),self.sim.ref_q.shape[1]
        widths = (3,3,dofs,dofs)
        rng = np.random.default_rng(seed)
        rho = PLAN["temporal_autocorrelation"]
        columns = []
        for width, noise, bias in zip(widths,PLAN["white_std"],PLAN["episode_bias_std"]):
            innovations = rng.normal(0.,noise,size=(count,width))
            correlated = innovations.copy()
            for i in range(1,count):
                correlated[i]=rho*correlated[i-1]+math.sqrt(1-rho*rho)*innovations[i]
            columns.append(correlated+rng.normal(0.,bias,size=width))
        return columns

    def observation(self, frame, sensor=None):
        if self.additive_errors is None:
            return super().observation(frame,sensor)
        state=self.sensors() if sensor is None else sensor
        ngx, ng, nq, ndq = (column[frame] for column in self.additive_errors)
        g = matrix(state.orientation).T[:,2] + ng
        g /= np.linalg.norm(g)
        errors=(state.gyro+ngx-self.ref_gyro[frame],g-self.gravity[frame],
                state.position+nq-self.sim.ref_q[frame],state.velocity+ndq-self.sim.ref_dq[frame])
        return np.concatenate(errors),np.array([np.linalg.norm(x)/np.sqrt(x.size) for x in errors])


def get_job(clipidx,scene,assets):
    clip = PLAN["clips"][clipidx]
    i,mu,roll,pitch=scene
    onset=[57,86,129,168][i%4]
    direction=[0,90,180,270][(i//4)%4]
    detector=json.loads((RESULTS/"adaptive"/"detector.json").read_text())["detector"]
    rows=[]
    sham={}
    for pulse, noise in product(PLAN["pulse_ms"],("ideal","synthetic")):
        runner=SensorAuditRunner(CFG,clip,assets,Variant(pulse_s=pulse/1000.),mu,roll,pitch)
        runner.additive_errors=None if noise=="ideal" else runner.synthetic_errors(PLAN["sensor_seed"]+1000*clipidx+i)
        nominal=runner.nominal()
        baseline=alarm_tick(nominal.groups[:-1],detector)
        if pulse==100:
            sham[noise] = baseline
        else:
            assert sham[noise]==baseline
        expected = nominal.states[onset]
        mass=float(runner.sim.model.body_subtreemass[0])
        for dose in PLAN["doses_m_s"]:
            outcome,alarm,_,_,_=runner.rollout(nominal,onset,mass*dose/(pulse/1000.),
                                             math.degrees(expected.force_angle)+direction,detector=detector)
            event_ms=(alarm-onset)*20 if alarm is not None else None
            t_fall=outcome["first_fall_s"]
            before_fall=t_fall is None or event_ms is not None and event_ms/1000.<t_fall-1e-9
            rows.append({"clip":clip,"scene":i,"onset":onset,"direction":direction,
                         "dose":dose,"pulse_ms":pulse,"noise":noise,"alarm_ms":event_ms,
                         "on_time":event_ms is not None and 0<=event_ms<=PLAN["target_detection_ms"] and before_fall,
                         "before_fall":before_fall if event_ms is not None else None,
                         "fall_s":t_fall})
    return {"clip":clip,"scene":i,"clean_nominal_alarm_tick":sham,"pushed":rows}


def run(assets, workers):
    OUT.mkdir(exist_ok=True)
    lock = dict(PLAN,source_sha256=digest(Path(__file__)),
                old_detector_sha256=digest(RESULTS/"adaptive"/"detector.json"),
                asset_lock_sha256=digest(OUT/"development-lock.json"))
    path=OUT/"sensor-lock.json"
    if path.is_file() and json.loads(path.read_text())!=lock:
        raise RuntimeError("Synthetic-sensor test configuration changed")
    write_json(path,lock)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(get_job,c,scene,assets) for c in range(len(PLAN["clips"]))
              for scene in scenes(PLAN["seed"]+c,PLAN["scenes_per_clip"])]
        rows=[f.result() for f in jobs]
    result=OUT/"sensor.jsonl.gz"
    with result.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode())
    write_json(OUT/"sensor-run.json",{"fresh_sham_episodes":len(rows),"pushed_assignments":sum(len(r["pushed"]) for r in rows),
                "seconds":round(time.monotonic()-start,2),"sha256":digest(result)})
    print(json.loads((OUT/"sensor-run.json").read_text()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    run(args.assets.resolve(),args.workers)
