"""Independently confirm selected K1 attitude correction and check transfer over variants."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from itertools import product
import json
import math
from pathlib import Path
import time

from contact_attitude import AttitudeRunner, run_trial
from contact_study import OUT, write_json
from run import CFG, DEFAULT_ASSETS, digest, scenes
from sim import Variant

P = {
    "clips":["dance1","dance2","squat"],"seed":2026120851,"n_scenes":12,
    "ticks":[58,112,154,206],"doses":[.85,1.15],"directions":[0,90,180,270],
    "variants":["nominal","jitter-20","long-pulse"],
    "candidate":"40 ms advance plus attitude correction bounded by 4 degrees",
    "alternatives":["keep","fixed-advance","fixed-delay","attitude-4"],
    "primary":"at 1.5 s, nominal subset; candidate versus fixed-advance and keep",
    "gate":{"min_improvement_vs_advance_pp":2.0,"min_improvement_vs_keep_pp":3.0,"ci_lower_strictly_positive":True,
            "one_sided_full_fall_increase_max_pp":1.0},
}
VARIANTS={"nominal":(Variant(),3),"jitter-20":(Variant(),4),
          "long-pulse":(Variant("long-pulse",pulse_s=.12),3)}


def group(clip,scene,variation,assets):
    index,mu,roll,pitch=scene
    variant,decision_ticks=VARIANTS[variation]
    runner=AttitudeRunner(CFG,clip,assets,variant,mu,roll,pitch)
    nominal=runner.nominal()
    mass=float(runner.sim.model.body_subtreemass[0])
    outcomes=[]
    for tick,direction,dose in product(P["ticks"],P["directions"],P["doses"]):
        decision=tick+decision_ticks
        if nominal.states[tick] is None:
            raise RuntimeError(f"Nominal {clip} {index} failed before locked anchor {tick}")
        world=math.degrees(nominal.states[tick].force_angle)+direction
        force=mass*dose/variant.pulse_s
        actions={"keep":(None,0,0),"fixed-advance":(decision,40,0),"fixed-delay":(decision,-40,0),
                 "attitude-4":(decision,0,4),"combined":(decision,40,4)}
        pair={arm:run_trial(runner,nominal,tick,force,world,*values) for arm,values in actions.items()}
        outcomes.append({"clip":clip,"scene":index,"variant":variation,"tick":tick,"direction":direction,
                         "dose":dose,"outcomes":pair})
    return outcomes


def run(assets,workers):
    tag=OUT/"attitude-verification-lock.json"
    lock=dict(P,source_sha256=digest(Path(__file__)),pilot_sha256=digest(OUT/"attitude.jsonl.gz"),
              attitude_code_sha256=digest(Path(__file__).with_name("contact_attitude.py")))
    if tag.exists() and json.loads(tag.read_text())!=lock:
        raise RuntimeError("Attitude verification protocol changed")
    write_json(tag,lock)
    checkpoint=OUT/"_jobs"/"attitude-verification"
    checkpoint.mkdir(exist_ok=True)
    start=time.monotonic()
    rows=[]
    specifications=list(product(P["variants"],P["clips"],scenes(P["seed"],P["n_scenes"])))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        remaining={}
        finished=0
        for variant,clip,scene in specifications:
            path=checkpoint/f"{variant}-{clip}-{scene[0]}.json"
            if path.is_file():
                rows.extend(json.loads(path.read_text()))
                finished+=1
            else:
                remaining[pool.submit(group,clip,scene,variant,assets)]=path
        for task in as_completed(remaining):
            local=task.result()
            write_json(remaining[task],local)
            rows.extend(local)
            finished+=1
            if finished%12==0:
                print(f"Independent attitude verification: {finished}/{len(specifications)} scene groups",flush=True)
    rows.sort(key=lambda r:(r["variant"],r["clip"],r["scene"],r["tick"],r["direction"],r["dose"]))
    destination=OUT/"attitude-verification.jsonl.gz"
    with destination.open("wb") as f, gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row,separators=(",",":"))+"\n").encode())
    write_json(OUT/"attitude-verification-run.json",{"scenarios":len(rows),"branches":sum(len(r["outcomes"]) for r in rows),
              "seconds":round(time.monotonic()-start,2),"sha256":digest(destination)})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    parser.add_argument("--workers",type=int,default=9)
    args=parser.parse_args()
    run(args.assets.resolve(),args.workers)
