"""Run the pre-specified K1 experiments and resume completed trial groups safely."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict, replace
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import mujoco
import numpy as np
import onnxruntime

from robotis import DEFAULT_ASSETS, ROBOTIS_COMMIT, ROOT
from sim import Runner, Variant

CONFIG_PATH = Path(__file__).with_name("protocol.json")
CFG = json.loads(CONFIG_PATH.read_text())
DT = CFG["control_dt_s"]
RESULTS = ROOT / "results"
VARIANTS = [
    Variant("dt_1ms", physics_dt_s=.001),
    Variant("dt_0p5ms", physics_dt_s=.0005),
    Variant("solver_25", solver_iterations=25),
    Variant("pulse_80ms", pulse_s=.08),
    Variant("pulse_120ms", pulse_s=.12),
    Variant("low_friction", friction_multiplier=.75),
    Variant("command_delay_20ms", command_delay_ticks=1),
    Variant("sensor_delay_20ms", sensor_delay_ticks=1),
]


def phase_ticks(key):
    low,high,count = CFG[key]
    ticks = np.rint(np.linspace(low,high,count)/DT).astype(int).tolist()
    assert len(set(ticks)) == count
    return ticks


def scenes(seed, count):
    rng = np.random.default_rng(seed)
    return [(i,float(f),float(r),float(p)) for i,(f,r,p) in enumerate(
        rng.uniform([.8,-1.,-1.],[1.2,1.,1.],size=(count,3)))]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    folder = Path(__file__).parent
    return {name:digest(folder/name) for name in ("protocol.json","robotis.py","sim.py","run.py","analyze.py")}


def asset_hashes(assets):
    commit = subprocess.check_output(["git","-C",str(assets),"rev-parse","HEAD"],text=True).strip()
    if commit != ROBOTIS_COMMIT:
        raise ValueError(f"Expected upstream {ROBOTIS_COMMIT}, got {commit}")
    paths = ["ai_sapiens_sim2real/config/k1_config.yaml",
             "ai_sapiens_description/mujoco/k1_rev2/scene.xml",
             "ai_sapiens_description/mujoco/k1_rev2/k1.xml"]
    for c in ("dance1","dance2"):
        stem = f"ai_sapiens_sim2real/assets/k1/mimic/{c}/"
        paths.extend([stem+"exported/policy.onnx",stem+"params/sim2real.yaml",stem+f"params/{c}.csv"])
    return {p:digest(assets/p) for p in paths}


def group_spec(stage, n):
    confirmation = phase_ticks("confirmation_anchors_s")
    dev = scenes(CFG["scene_seed_development"], CFG["scene_development_n"])
    nominal = Variant()
    if stage == "develop":
        return "dance1",dev,phase_ticks("development_anchors_s"),[0],CFG["dose_development_m_s"],[nominal]
    if stage == "calibrate":
        return "dance1",dev,confirmation,CFG["timing_offsets_ms"],CFG["dose_confirmation_m_s"],[nominal]
    holdout = scenes(CFG["scene_seed_confirmation"], n)
    if stage == "confirm":
        return "dance2",holdout,confirmation,CFG["timing_offsets_ms"],CFG["dose_confirmation_m_s"],[nominal]
    return ("dance2",[holdout[i] for i in CFG["sensitivity_scene_ids"]],
            [confirmation[i] for i in CFG["sensitivity_anchor_indices"]],
            CFG["timing_offsets_ms"],[CFG["sensitivity_dose_m_s"]],VARIANTS)


def execute_group(job):
    clip,scene,ticks,offsets,doses,variant,assets = job
    i,mu,roll,pitch = scene
    r = Runner(CFG,clip,assets,variant,mu,roll,pitch)
    snaps,effective = r.checkpoints(ticks)
    if not snaps:
        raise RuntimeError(f"No branch starts eligible in {variant.name}, scene {i}")
    mass = float(r.sim.model.body_subtreemass[0])
    cases = [(-1,0.0)] + [(d,j) for d in CFG["direction_deg"] for j in doses]
    records=[]
    for tick, snap in snaps.items():
        for direction,dose in cases:
            force_n = mass*dose/variant.pulse_s
            world = (math.degrees(snap.force_angle)+direction if direction>=0 else 0.)
            for offset in offsets:
                row,_ = r.trial(snap,tick,force_n,world,offset)
                records.append(dict(clip=clip,scene=i,onset_tick=tick,onset_s=tick*DT,
                    variant=variant.name,clock_offset_ms=offset,
                    direction_deg=direction,world_direction_deg=world if direction>=0 else None,
                    dose_m_s=dose,force_n=force_n,pulse_s=variant.pulse_s,
                    scene_friction=mu,effective_friction=effective,initial_roll_deg=roll,
                    initial_pitch_deg=pitch,nominal_support=snap.support,**row))
    return {"eligible":len(snaps),"planned":len(ticks),"rows":records}


def load_frozen(assets):
    lock = json.loads((RESULTS/"frozen.json").read_text())
    if lock["experiment_hashes"]!=source_hashes() or lock["asset_hashes"]!=asset_hashes(assets):
        raise RuntimeError("Execution source or assets differ from the pre-confirmation lock")
    if lock["calibration_sha256"]!=digest(RESULTS/"calibrate.csv.gz"):
        raise RuntimeError("Calibration data differ from the pre-confirmation lock")
    return lock


def write_csv(stage, rows):
    path = RESULTS/(stage+".csv.gz")
    raw = RESULTS/(stage+".tmp.gz")
    # mtime=0 ensures reproducible file hashes if observations are unchanged.
    import io
    with raw.open("wb") as stream, gzip.GzipFile(filename="",mode="wb",fileobj=stream,mtime=0) as binary:
        with io.TextIOWrapper(binary,newline="",write_through=True) as handle:
            writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    raw.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["develop","calibrate","confirm","sensitivity"])
    parser.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    assets = args.assets.resolve()
    RESULTS.mkdir(exist_ok=True)
    n = CFG["scene_counts"][0]
    hashes = asset_hashes(assets)
    if args.stage in ("confirm","sensitivity"):
        n = load_frozen(assets)["confirmation_scenes"]
    clip,scene_rows,ticks,offsets,doses,variants = group_spec(args.stage,n)
    progress = Path(__file__).parent/"_progress"/args.stage
    progress.mkdir(parents=True,exist_ok=True)
    runtime = {"mujoco":mujoco.__version__,"onnxruntime":onnxruntime.__version__}
    stamp = {"source":source_hashes(),"assets":hashes,"runtime":runtime,"n":n,
             "stage":args.stage,"variants":[asdict(v) for v in variants]}
    stamp_path=progress/"stamp.json"
    if stamp_path.exists() and json.loads(stamp_path.read_text())!=stamp:
        raise RuntimeError(f"Resume stamp mismatch in {progress}")
    stamp_path.write_text(json.dumps(stamp,indent=2))
    jobs = [(clip,s,ticks,offsets,doses,v,assets) for v in variants for s in scene_rows]
    grouped = {}
    pending = {}
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j in jobs:
            dest=progress/f"{j[5].name}-{j[1][0]:02}.json"
            if dest.exists():
                grouped[dest.name]=json.loads(dest.read_text())
            else:
                pending[pool.submit(execute_group,j)]=dest
        for future in as_completed(pending):
            dest=pending[future]
            result=future.result()
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,allow_nan=False,separators=(",",":")))
            tmp.replace(dest)
            grouped[dest.name]=result
            print(f"{args.stage}: {len(grouped)}/{len(jobs)} groups",flush=True)
    rows=[r for name in sorted(grouped) for r in grouped[name]["rows"]]
    write_csv(args.stage,rows)
    summary={"stage":args.stage,"planned_checkpoints":sum(v["planned"] for v in grouped.values()),
             "eligible_checkpoints":sum(v["eligible"] for v in grouped.values()),"rows":len(rows),
             "groups":len(jobs),"measured_runtime_s":round(time.perf_counter()-start,2),
             "asset_commit":ROBOTIS_COMMIT,**runtime}
    (RESULTS/(args.stage+"_run.json")).write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
