"""Scene-paired effects and acquisition audit for K1 adaptive timing."""
from collections import Counter, defaultdict
import hashlib
import json

import numpy as np

from adaptive_control import OFFSETS, POLICIES
from adaptive_study import OUT, config, rows_for, save_json
from run import CFG


OUTCOMES = ('terminal_rejoin','full_fall','acute_fall','late_fall')


def interval(numbers, seed=0):
    values=np.array(numbers,dtype=float)
    rng=np.random.default_rng(config()['bootstrap_seed']+seed)
    draws=values[rng.integers(len(values),size=(12000,len(values)))].mean(axis=1)
    return dict(mean=float(values.mean()), ci95=np.quantile(draws,[.025,.975]).tolist(),
                u95=float(np.quantile(draws,.95)),
                sd=float(values.std(ddof=1)) if len(values)>1 else 0., scenes=len(values))


def mean_scene(pushed, left, right, metric):
    groups=defaultdict(list)
    for row in pushed:
        index=(row['clip'],row['scene'])
        groups[index].append(float(row['arms'][left][metric])-float(row['arms'][right][metric]))
    return [float(np.mean(v)) for _,v in sorted(groups.items())]


def assess(rows, fixed):
    pushed=[r for r in rows if r['direction']>=0]
    shams=[r for r in rows if r['direction']==-1]
    arms={}
    for policy in POLICIES:
        values=[r['arms'][policy] for r in pushed]
        counts={m:sum(v[m] for v in values) for m in OUTCOMES}
        assert counts['acute_fall']+counts['late_fall']==counts['full_fall']
        assert counts['full_fall']+counts['terminal_rejoin']+sum(v['stable_unrejoined'] for v in values)==len(values)
        selections=Counter(str(v['offset']) for v in values)
        arms[policy]=dict(n=len(values),**counts,offsets=selections,
                          rejoin_rate=counts['terminal_rejoin']/len(values))
    fixed_name=POLICIES[OFFSETS.index(fixed)]
    compare={'vs_keep':'keep','vs_fixed':fixed_name,'vs_phase':'phase'}
    effects={label:{metric:interval(mean_scene(pushed,'sensor',name,metric))
                    for metric in OUTCOMES} for label,name in compare.items()}
    early,miss,after,valid=0,0,0,[]
    for row in pushed:
        alarm=row['alarm']
        if alarm is None:
            miss+=1
        elif alarm<=row['tick']:
            early+=1
        elif row['arms']['keep']['first_fall_s'] is not None and (
            (alarm-row['tick'])*CFG['control_dt_s']>=row['arms']['keep']['first_fall_s']-1e-10):
            after+=1
        else:
            valid.append(round((alarm-row['tick'])*CFG['control_dt_s']*1000))
    assert early+miss+after+len(valid)==len(pushed)
    unique={(r['clip'],r['scene']):r for r in shams}
    sham_alarms=sum(r['sham_alarm'] is not None for r in unique.values())
    sham_rate=sham_alarms/len(unique) if unique else None
    rejoin_delays={}
    for name in POLICIES:
        supported=[r['arms'][name]['first_rejoin_s'] for r in pushed
                   if r['arms'][name]['terminal_rejoin'] and r['arms'][name]['first_rejoin_s'] is not None]
        rejoin_delays[name]=float(np.median(supported)) if supported else None
    oracle=sum(any(x['terminal_rejoin'] for x in r['results']) for r in pushed)
    opportunity=sum(not r['results'][0]['terminal_rejoin'] and
                    any(x['terminal_rejoin'] for x in r['results'][1:]) for r in pushed)
    lost=sum(r['arms']['keep']['terminal_rejoin'] and not r['arms']['sensor']['terminal_rejoin'] for r in pushed)
    saved=sum(not r['arms']['keep']['terminal_rejoin'] and r['arms']['sensor']['terminal_rejoin'] for r in pushed)
    latency={'correct':len(valid),'prior':early,'missed':miss,'after_fall':after,
             'median_ms':float(np.median(valid)) if valid else None,
             'p90_ms':float(np.quantile(valid,.90)) if valid else None,
             'within_120ms':sum(v<=120 for v in valid),'histogram_ms':dict(sorted(Counter(valid).items()))}
    return dict(arms=arms,effects=effects,oracle=oracle,opportunity=opportunity,
                lost=lost,saved=saved,detector=latency,
                sham=dict(episodes=len(unique), alarms=sham_alarms, rate=sham_rate,
                          branches=len(shams),
                          active={p:sum(r['arms'][p]['offset']!=0 for r in unique.values()) for p in POLICIES},
                          tracking_rmse_delta_deg=(float(np.mean([
                              r['arms']['sensor']['tracking_rmse_deg']-r['arms']['keep']['tracking_rmse_deg']
                              for r in unique.values()])) if unique else None)),
                fixed=fixed_name,rejoin_first_median_s=rejoin_delays)


def main():
    lock=json.loads((OUT/'lock.json').read_text())
    fixed={m:lock['controls']['fit'][m]['best_fixed'] for m in ('clock','sensor')}
    main_rows=rows_for('confirm')
    clock,sensor=(assess([r for r in main_rows if r['mode']==mode],fixed[mode])
                  for mode in ('clock','sensor'))
    raw_rob=rows_for('robustness')
    subset={(r['scene'],r['tick'],r['dose'],r['direction']) for r in raw_rob}
    variants=['nominal']+sorted({r['variant'] for r in raw_rob})
    rob={name:assess(([r for r in main_rows if r['mode']=='sensor' and
                       (r['scene'],r['tick'],r['dose'],r['direction']) in subset]
                      if name=='nominal' else [r for r in raw_rob if r['variant']==name]),fixed['sensor'])
         for name in variants}
    squat=assess(rows_for('squat'),fixed['sensor'])
    gate=dict(rejoin_at_least_3pp=sensor['effects']['vs_keep']['terminal_rejoin']['mean']>=config()['primary_target'],
              CI_above_keep=sensor['effects']['vs_keep']['terminal_rejoin']['ci95'][0]>0,
              CI_above_frozen_fixed=sensor['effects']['vs_fixed']['terminal_rejoin']['ci95'][0]>0,
              fall_margin=sensor['effects']['vs_keep']['full_fall']['u95']<=config()['fall_margin'],
              sham_alarm=sensor['sham']['rate']<=config()['sham_alarm_target'])
    result=dict(clock=clock,sensor=sensor,squat=squat,robustness=rob,
                gate=gate,passed=all(gate.values()),design=lock['development'],
                latency=json.loads((OUT/'latency_summary.json').read_text()),
                survey=json.loads((OUT/'survey_summary.json').read_text()),
                n=lock['n'],desired_n=lock['desired_n'],squat_doses=lock['squat_doses'],
                runs={s:json.loads((OUT/(s+'_run.json')).read_text()) for s in (
                    'detector','survey','latency','train','validate','squat_cal','confirm','robustness','squat')})
    save_json(OUT/'summary.json',result)
    print(json.dumps({m:{'arms':{p:x['terminal_rejoin'] for p,x in result[m]['arms'].items()},
                        'rejoin_vs_keep':result[m]['effects']['vs_keep']['terminal_rejoin'],
                        'detector':{k:v for k,v in result[m]['detector'].items() if k!='histogram_ms'}}
                      for m in ('clock','sensor','squat')},indent=2))


if __name__=='__main__':
    main()
