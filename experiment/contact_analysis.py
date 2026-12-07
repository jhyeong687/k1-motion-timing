"""Compute matched effects from the contact study, including robust headroom."""
from collections import defaultdict
import gzip
import json

import numpy as np
from scipy.stats import beta

from contact_study import C, OUT, write_json

R = "rejoin_1500"
F = "full_fall"
BASE = "0:0"


def read(stage):
    with gzip.open(OUT/(stage+".jsonl.gz"),"rt") as handle:
        return [json.loads(line) for line in handle]


def keyed(row):
    return tuple(row[k] for k in ("clip","scene","tick","direction","dose"))


def bootstrap(values):
    values = np.asarray(values)
    draws = np.random.default_rng(C["paired_bootstrap_seed"]).integers(len(values),size=(12000,len(values)))
    distribution = values[draws].mean(axis=1)
    return dict(pp=float(values.mean()*100),ci=[float(v*100) for v in np.quantile(distribution,[.025,.975])],
                scenes=len(values),one_sided_upper95=float(np.quantile(distribution,.95)*100))


def comparison(rows, left, right, outcome):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scene"]].append(int(row["outcomes"][left][outcome])-int(row["outcomes"][right][outcome]))
    return bootstrap([np.mean(values) for _,values in sorted(groups.items())])


def summarize(rows, base):
    return {"n":len(rows),
            "arms":{a:{metric:sum(row["outcomes"][a][metric] for row in rows)
                       for metric in (R,F,"fall_1500","terminal_rejoin")}
                    for a in rows[0]["outcomes"]},
            "effects":{a:{m:comparison(rows,a,base,m) for m in (R,F,"fall_1500","terminal_rejoin")}
                        for a in rows[0]["outcomes"] if a!=base}}


def subgroup(rows, attribute, base):
    return {value:summarize([r for r in rows if r[attribute]==value],base)
            for value in sorted({r[attribute] for r in rows})}


def count_oracle(rows, keys, metric=R):
    oracle=sum(any(row["outcomes"][a][metric] for a in keys) for row in rows)
    fixed=max(sum(row["outcomes"][a][metric] for row in rows) for a in keys)
    return dict(oracle=oracle,fixed=fixed,headroom_pp=100*(oracle-fixed)/len(rows))


def audit_development():
    new = read("development")
    rows = [r for r in new if r["direction"]>=0]
    shams = [r for r in new if r["direction"]<0]
    assert len(rows)==768 and len(shams)==96 and len({keyed(r) for r in rows})==len(rows)
    aggregate=summarize(rows,BASE)
    by_latency = {}
    for t in (0,60,120):
        arms=[BASE]+[f"{t}:{action}" for action in (-40,-20,20,40)]
        by_latency[str(t)]=count_oracle(rows,arms)
    return dict(aggregate=aggregate,by_clip=subgroup(rows,"clip",BASE),
                by_context=subgroup(rows,"context",BASE),oracle_by_time=by_latency,
                oracle=count_oracle(rows, list(rows[0]["outcomes"])),
                sham_assigned=len(shams))


def audit_landmark():
    rows=read("landmark")
    assert all(row["eligible"] for row in rows)
    result = summarize(rows,"keep")
    medium = "protected"
    late = "later-notch"
    change = {m:comparison(rows,medium,late,m) for m in (R,F,"fall_1500","terminal_rejoin")}
    observed=[]
    for row in rows:
        d = row["outcomes"]
        deadline = (row["nominal_event_tick"]-row["tick"])*.02+.08
        row["outcomes"] = {a:dict(v,touchdown_by_320=(
            v["first_transition_s"] is not None and v["first_transition_s"]<=deadline+1e-9))
                          for a,v in d.items()}
        if all(d[a]["first_transition_s"] is not None for a in (medium,late)):
            observed.append(1000*(d[medium]["first_transition_s"]-d[late]["first_transition_s"]))
    return dict(aggregate=result,protected_vs_later_notch=change,
                by_clip=subgroup(rows,"clip","keep"),
                touchdown_by_320={a:sum(row["outcomes"][a]["touchdown_by_320"] for row in rows)
                                  for a in rows[0]["outcomes"]},
                contact_difference= comparison(rows,medium,late,"touchdown_by_320"),
                touchdown_paired_observed=len(observed),
                paired_touchdown_med_ms=float(np.median(observed)) if observed else None)


def audit_jitter():
    rows=read("jitter")
    variants= sorted({r["variant"] for r in rows})
    scenarios=defaultdict(dict)
    for row in rows:
        scenarios[keyed(row)][row["variant"]]=row
    assert all(len(item)==len(variants) for item in scenarios.values())
    n=len(scenarios)
    profiles=(0,-40,-20,20,40)
    leads=(40,60,80)
    settings={"nominal_60":[("nominal",60)],
              "clock_jitter":[("nominal",t) for t in leads],
              "physics":[(v,60) for v in variants],
              "joint":[(v,t) for v in variants for t in leads]}
    headrooms={}
    for setting,config in settings.items():
        stable = np.array([[all(scenario[v]["outcomes"]["keep" if a==0 else f"{t}:{a}"][R]
                                for v,t in config) for a in profiles] for scenario in scenarios.values()])
        fixed=stable.sum(axis=0)
        ideal=stable.any(axis=1)
        best=int(np.argmax(fixed))
        clusters=defaultdict(list)
        for k, same, target in zip(scenarios,stable,ideal):
            clusters[k[1]].append(int(target)-int(same[best]))
        headrooms[setting]=dict(oracle=int(ideal.sum()),best_fixed=int(fixed[best]),best_fixed_ms=profiles[best],
                                robust_counts_by_offset={str(a):int(v) for a,v in zip(profiles,fixed)},
                                headroom=bootstrap([np.mean(g) for _,g in sorted(clusters.items())]))
    shifts={}
    for settings_id,envs in settings.items():
        # Fixed +40 wins, losses and changed labels compared with the standard clock.
        census=defaultdict(list)
        for scenario in scenarios.values():
            central=scenario["nominal"]["outcomes"]
            nominal=central["60:40"][R]
            for v,t in envs:
                census[f"{v}:{t}"].append((nominal, scenario[v]["outcomes"][f"{t}:40"][R]))
        shifts[settings_id]={a:sum(x!=y for x,y in values) for a,values in census.items()}
    return dict(n=n,variants=variants,headroom=headrooms,label_flip_vs_nominal_60=shifts,
                nominal=summarize([r for r in rows if r["variant"]=="nominal"],"keep"))


def audit_g1():
    rows=read("g1-transfer")
    summaries=subgroup(rows,"clip",BASE)
    effect = {a:{m:comparison(rows,a,BASE,m) for m in (R,F,"terminal_rejoin")}
              for a in rows[0]["outcomes"] if a!=BASE}
    clip_equal_mean={a:float(np.mean([s["effects"][a][R]["pp"] for s in summaries.values()])) for a in effect}
    return dict(aggregate=summarize(rows,BASE),by_clip=summaries,
                fixed_equal_weight_by_motion_pp=clip_equal_mean,conditional_effects=effect,
                model="ProtoMotions Unitree G1; scheduled 60/80 ms decision")


def audit_sensor():
    base=read("sensor")
    shams={}
    for noise in ("ideal","synthetic"):
        unique=sum(r["clean_nominal_alarm_tick"][noise] is not None for r in base)
        shams[noise]=dict(n=len(base),alarms=unique, upper95=float(beta.ppf(
            .95,unique+1,len(base)-unique)) if unique<len(base) else 1.)
    groups=defaultdict(list)
    for row in base:
        for push in row["pushed"]:
            groups[(push["noise"],push["dose"],push["pulse_ms"])].append(push)
    grid=[{"noise":key[0],"dose":key[1],"pulse_ms":key[2],"n":len(rows),
           "detected_in_time":sum(row["on_time"] for row in rows),
           "early":sum(row["alarm_ms"] is not None and row["alarm_ms"]<0 for row in rows),
           "missed":sum(row["alarm_ms"] is None for row in rows)}
          for key,rows in sorted(groups.items())]
    return dict(shams=shams,readiness_grid=grid,distinct_scenes=len(base))



def audit_alert(stage):
    rows=read(stage)
    names=list(rows[0]["sham"])
    n=len(rows)
    pushes=sum(len(row["pushed"]) for row in rows)
    timely={name:sum(p[name]["valid"] for row in rows for p in row["pushed"]) for name in names}
    shams={}
    for name in names:
        k=sum(row["sham"][name] is not None for row in rows)
        shams[name]={"alarms":k,"n":n,"upper95":float(beta.ppf(.95,k+1,n-k)) if k<n else 1.}
    pulse={}
    for width in sorted({p["pulse_ms"] for p in rows[0]["pushed"]}):
        cluster=[{name:[p[name]["valid"] for p in row["pushed"] if p["pulse_ms"]==width]
                  for name in names} for row in rows]
        count=sum(len(row[names[0]]) for row in cluster)
        effects={}
        for comparator in names:
            if comparator=="phase-temporal":
                continue
            effects[comparator]=bootstrap([
                np.mean(row["phase-temporal"])-np.mean(row[comparator]) for row in cluster])
        pulse[str(width)]={"n":count,"counts":{name:sum(sum(row[name]) for row in cluster) for name in names},
                           "phase_vs":effects}
    return dict(shams=shams,pushes=pushes,timely=timely,by_pulse_ms=pulse)


def audit_coupling():
    rows=read("coupling")
    arms=list(rows[0]["outcomes"])
    results={}
    for label in ("120","240","all"):
        selected=[r for r in rows if label=="all" or str(r["pulse_ms"])==label]
        source="phase-temporal"
        evidence={}
        for comparator in ("keep","raw-recalibrated","frozen","scheduled-60"):
            fields={}
            for m in (R,F,"terminal_rejoin"):
                clusters=defaultdict(list)
                for row in selected:
                    k=(row["clip"],row["scene"])
                    left,right=[row["outcomes"][arm][m] for arm in (source,comparator)]
                    clusters[k].append(int(left)-int(right))
                fields[m]=bootstrap([np.mean(g) for _,g in sorted(clusters.items())])
            evidence[comparator]=fields
        results[label]={"n":len(selected),"phase_vs":evidence,
                        "counts":{a:{m:sum(row["outcomes"][a][m] for row in selected)
                                     for m in (R,F,"terminal_rejoin")} for a in arms}}
    return results


def audit_pose():
    rows=read("pose-timing")
    for row in rows:
        for arm in row["outcomes"].values():
            fall=arm["first_fall_s"]
            arm["fall_1500"]=fall is not None and fall<=1.5
    return summarize(rows,"keep")


def main():
    summary={}
    checks={"development":audit_development,"landmark":audit_landmark,
            "jitter":audit_jitter,"g1-transfer":audit_g1,"sensor":audit_sensor}
    for stage,reader in checks.items():
        if (OUT/(stage+".jsonl.gz")).exists():
            summary[stage]=reader()
    for stage in ("alert","alert-verification"):
        if (OUT/(stage+".jsonl.gz")).exists():
            summary[stage]=audit_alert(stage)
    for stage, analysis in (("coupling",audit_coupling),("pose-timing",audit_pose)):
        if (OUT/(stage+".jsonl.gz")).exists():
            summary[stage]=analysis()
    write_json(OUT/"summary.json",summary)
    print("Parsed "+", ".join(summary))


if __name__=="__main__":
    main()
