"""Lock, run, and audit the K1 timing-selection study. Outputs are resumable by scene."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np

from adaptive_control import (OFFSETS, POLICIES, TimingRunner, alarm_tick, logistic,
                              select, train_detector)
from run import CFG, DEFAULT_ASSETS, RESULTS, asset_hashes, digest, load_frozen, scenes
from sim import Variant


OUT = RESULTS/'adaptive'
PROTOCOL = Path(__file__).with_name('adaptive_protocol.json')


def config():
    return json.loads(PROTOCOL.read_text())


def save_json(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def write_rows(stage, rows):
    path = OUT/(stage+'.jsonl.gz')
    temporary = path.with_suffix('.tmp.gz')
    with temporary.open('wb') as stream, gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row,allow_nan=False,separators=(',',':'))+'\n').encode())
    temporary.replace(path)


def rows_for(stage):
    with gzip.open(OUT/(stage+'.jsonl.gz'),'rt') as file:
        return [json.loads(line) for line in file]


def marks():
    return {file.name:digest(file) for file in [PROTOCOL,Path(__file__),
                                                Path(__file__).with_name('adaptive_control.py'),
                                                Path(__file__).with_name('adaptive_analysis.py')]}


def asset_marks(assets):
    data=asset_hashes(assets)
    for extension in ('exported/policy.onnx','params/sim2real.yaml','params/squat.csv'):
        path='ai_sapiens_sim2real/assets/k1/mimic/squat/'+extension
        data[path]=digest(assets/path)
    return data


def verify_lock(assets):
    lock=json.loads((OUT/'lock.json').read_text())
    assert lock['sources']==marks() and lock['assets']==asset_marks(assets)
    for file,checksum in lock['development_artifacts'].items():
        assert digest(OUT/file)==checksum
    return lock


def trials(ticks, doses, variant, runner, nominal):
    mass=float(runner.sim.model.body_subtreemass[0])
    for tick in ticks:
        snap=nominal.states[tick]
        if snap is None:
            continue
        for direction,dose in [(-1,0.)]+[(d,j) for d in CFG['direction_deg'] for j in doses]:
            angle=math.degrees(snap.force_angle)+direction if direction>=0 else 0.
            yield tick,direction,dose,float(mass*dose/variant.pulse_s),angle,snap.support


def run_job(job):
    stage,clip,scene,ticks,doses,variant,assets,controls=job
    i,mu,roll,pitch = scene
    runner=TimingRunner(CFG,clip,assets,variant,mu,roll,pitch)
    nominal=runner.nominal()
    if stage=='detector':
        return {'eligible':1,'planned':1,'simulated':1,'rows':[
            dict(clip=clip,scene=i,groups=nominal.groups.tolist(),
                 nominal_fall=nominal.states[-1] is None,friction=nominal.friction)]}
    detector=controls['detector']
    rows=[]
    simulated=1
    floor=nominal.friction
    last_frame=len(nominal.states)-1
    first_sham_alarm=alarm_tick(nominal.groups[:-1],detector)
    for tick,direction,dose,force,world,support in trials(ticks,doses,variant,runner,nominal):
        base=dict(clip=clip,scene=i,tick=tick,onset_s=tick*CFG['control_dt_s'],direction=direction,
                  dose=dose,force_n=force,world_deg=world,support=support,friction=floor,
                  scene_friction=mu,roll_deg=roll,pitch_deg=pitch,variant=variant.name)
        if stage=='survey':
            outcome,alarm,_,_,_=runner.rollout(nominal,tick,force,world,detector=detector)
            simulated+=1
            rows.append(dict(base,alarm=alarm,first_fall_s=outcome['first_fall_s'],
                             terminal_rejoin=outcome['terminal_rejoin'],sham_alarm=first_sham_alarm))
            continue
        if stage=='squat_cal':
            outcome,*_=runner.rollout(nominal,tick,force,world)
            simulated+=1
            rows.append(dict(base,**outcome))
            continue
        if stage=='latency':
            baseline,*_=runner.rollout(nominal,tick,force,world)
            simulated+=1
            for lead in (0,2,4,6):
                results=[baseline]
                for offset in OFFSETS[1:]:
                    value,*_=runner.rollout(nominal,tick,force,world,decision=tick+lead,offset=offset)
                    simulated+=1
                    results.append(value)
                rows.append(dict(base,lead=lead,results=results))
            continue
        baseline,alarm,vector,_,_=runner.rollout(nominal,tick,force,world,detector=detector)
        simulated+=1
        modes=('clock','sensor') if stage not in ('squat','robustness') else ('sensor',)
        for mode in modes:
            if mode=='clock':
                event=tick+controls['clock_delay_ticks']
                # Sham uses the same scheduled time as its pushed counterpart.
                keep,_,feature,_,_=runner.rollout(nominal,tick,force,world,decision=event)
                simulated+=1
            else:
                event,keep,feature=alarm,baseline,vector
            potential={0:keep}
            # If the first fall precedes the command, include the case and leave the
            # controller unchanged. It cannot improve the no-fall endpoint.
            fell=keep['first_fall_s']
            if event is not None and fell is not None and fell <= (event-tick)*CFG['control_dt_s']+1e-10:
                feature=None
            eligible=feature is not None and event is not None and event<last_frame
            if stage in ('train','validate'):
                choices=OFFSETS
            else:
                models=controls['fit'][mode]
                choices=tuple(dict.fromkeys((*OFFSETS,
                    select(models['models'],feature,'phase',models['thresholds']['phase']),
                    select(models['models'],feature,'sensor',models['thresholds']['sensor']))))
            if eligible:
                for offset in choices[1:]:
                    outcome,*_=runner.rollout(nominal,tick,force,world,decision=event,offset=offset)
                    simulated+=1
                    potential[offset]=outcome
            outcomes=[potential.get(a,keep) for a in OFFSETS]
            common=dict(base,mode=mode,alarm=alarm,event=event,eligible=eligible,
                        sham_alarm=first_sham_alarm,results=outcomes)
            if stage in ('train','validate'):
                rows.append(dict(common,feature=feature))
            else:
                applied=[0,-40 if eligible else 0,40 if eligible else 0,
                         select(models['models'],feature,'phase',models['thresholds']['phase']),
                         select(models['models'],feature,'sensor',models['thresholds']['sensor'])]
                # All five share the same pre-command probe. Identical (state,time,offset)
                # branches share their one simulation. Keep all assigned outcomes.
                rows.append(dict(common,arms={name:dict(offset=a,
                    effective_tick=(event+1+variant.command_delay_ticks
                                    if a and event+1+variant.command_delay_ticks<last_frame else None),
                    **potential.get(a,keep)) for name,a in zip(POLICIES,applied)}))
    return dict(eligible=sum(nominal.states[t] is not None for t in ticks),
                planned=len(ticks),simulated=simulated,rows=rows)


def named_scenes(seed,count,start=0,friction_range=None):
    data=scenes(seed,count)
    if friction_range is not None:
        low,high=friction_range
        data=[(i,low+(mu-.8)/.4*(high-low),r,p) for i,mu,r,p in data]
    return [(i+start,mu,r,p) for i,mu,r,p in data]


def build_jobs(stage, assets):
    c=config()
    nominal=Variant()
    controls={}
    if stage!='detector':
        controls['detector']=json.loads((OUT/'detector.json').read_text())['detector']
    if stage in ('train','validate'):
        controls['clock_delay_ticks']=json.loads((OUT/'survey_summary.json').read_text())['clock_delay_ticks']
    if stage in ('confirm','robustness','squat'):
        lock=verify_lock(assets)
        controls.update(lock['controls'])
    def jobs(clip, draws, ticks, doses, variant=nominal):
        return [(stage,clip,s,ticks,doses,variant,assets,controls) for s in draws]
    if stage in ('detector','survey','latency','train','validate','squat_cal'):
        settings=c[stage]
        clips=['squat'] if stage=='squat_cal' else ['dance1','dance2']
        return [j for index,clip in enumerate(clips) for j in jobs(
            clip, named_scenes(settings['seed']+index,settings['scenes']),
            settings.get('ticks',[]), settings.get('doses',[]))]
    if stage=='confirm':
        spec=c['confirm']
        return jobs('dance2', named_scenes(spec['seed'],lock['n']), spec['ticks'],spec['doses'])
    if stage=='squat':
        spec=c['squat']
        return jobs('squat',named_scenes(spec['seed'],spec['scenes']),spec['ticks'],lock['squat_doses'])
    spec=c['robustness']
    draws=named_scenes(c['confirm']['seed'],spec['scenes'])
    return [j for fn in (dict(name='dt_1ms',physics_dt_s=.001),
                         dict(name='dt_0p5ms',physics_dt_s=.0005),
                         dict(name='pulse_80ms',pulse_s=.08),
                         dict(name='pulse_120ms',pulse_s=.12),
                         dict(name='low_friction',friction_multiplier=.65),
                         dict(name='sensor_latency',sensor_delay_ticks=1),
                         dict(name='command_latency',command_delay_ticks=1))
            for j in jobs('dance2',draws,spec['ticks'],spec['doses'],Variant(**fn))]


def postprocess(stage, rows):
    if stage=='detector':
        histories=[np.array(r['groups']) for r in rows]
        detector=train_detector(histories)
        counts=[alarm_tick(a[:-1],detector) is not None for a in histories]
        assert all(not row['nominal_fall'] for row in rows)
        save_json(OUT/'detector.json',dict(detector=detector,n=len(histories),alarms=sum(counts)))
    if stage=='survey':
        pushed=[r for r in rows if r['direction']>=0]
        usable=[r['alarm']-r['tick'] for r in pushed if r['alarm'] is not None and r['alarm']>r['tick']
                and (r['first_fall_s'] is None or (r['alarm']-r['tick'])*CFG['control_dt_s']<r['first_fall_s'])]
        median=float(np.median(usable)) if usable else 6.0
        selected=min((0,2,4,6),key=lambda j:abs(j-median))
        save_json(OUT/'survey_summary.json',dict(clock_delay_ticks=selected,
            inspected=len(pushed),usable=len(usable),median_ticks=median,
            p90_ticks=float(np.quantile(usable,.9)) if usable else None,
            early=sum(r['alarm'] is not None and r['alarm']<=r['tick'] for r in pushed),
            no_alarm=sum(r['alarm'] is None for r in pushed),
            sham_clips=len({(r['clip'],r['scene']) for r in rows}),
            sham_alarms=len({(r['clip'],r['scene']) for r in rows if r['sham_alarm'] is not None})))
    if stage=='latency':
        measurements={}
        for tick in (0,2,4,6):
            subset=[r for r in rows if r['lead']==tick and r['direction']>=0]
            counts=[sum(r['results'][i]['terminal_rejoin'] for r in subset) for i in range(3)]
            ceiling=sum(any(v['terminal_rejoin'] for v in r['results']) for r in subset)
            measurements[tick]=dict(n=len(subset),arms=counts,ceiling=ceiling,
                room_vs_keep_pp=100*(ceiling-counts[0])/len(subset),
                room_vs_best_pp=100*(ceiling-max(counts))/len(subset))
        save_json(OUT/'latency_summary.json', measurements)


def stage_run(stage,assets,workers):
    jobs=build_jobs(stage,assets)
    scratch=OUT/'_jobs'/stage
    scratch.mkdir(parents=True,exist_ok=True)
    # A completed group is resumable only with the same code, exact grid, and inputs.
    stamp=dict(source=marks(),assets=asset_marks(assets),
               jobs=[(s,c,i,t,d,asdict(v),controls) for s,c,i,t,d,v,path,controls in jobs])
    stamp_path=scratch/'stamp.json'
    encoded=json.dumps(stamp,sort_keys=True)
    if stamp_path.exists() and stamp_path.read_text()!=encoded:
        raise RuntimeError(f'{stage}: partial files do not match the current run')
    if not stamp_path.exists():
        stamp_path.write_text(encoded)
    start=time.perf_counter()
    groups={}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        pending={}
        for job in jobs:
            idx=job[2][0]
            name=f'{job[1]}-{job[5].name}-{idx:02d}'
            path=scratch/(name+'.json')
            if path.exists():
                groups[name]=json.loads(path.read_text())
            else:
                pending[executor.submit(run_job,job)]=(name,path)
        for future in as_completed(pending):
            name,path=pending[future]
            groups[name]=future.result()
            save_json(path,groups[name])
            print(f'{stage}: {len(groups)}/{len(jobs)} groups',flush=True)
    rows=[r for _,g in sorted(groups.items()) for r in g['rows']]
    write_rows(stage,rows)
    summary=dict(stage=stage,groups=len(groups),rows=len(rows),
                 planned=sum(g['planned'] for g in groups.values()),
                 eligible=sum(g['eligible'] for g in groups.values()),
                 simulated=sum(g['simulated'] for g in groups.values()),
                 runtime_s=round(time.perf_counter()-start,2))
    if summary['planned']!=summary['eligible']:
        print(f'Nominal pre-onset ineligibility: {summary}',flush=True)
    save_json(OUT/(stage+'_run.json'),summary)
    postprocess(stage,rows)
    print(json.dumps(summary),flush=True)


def terminal(r,index):
    return bool(r['results'][index]['terminal_rejoin'])


def fit_freeze(assets):
    from adaptive_analysis import assess
    c=config()
    training=rows_for('train')
    validation=rows_for('validate')
    controls={'detector':json.loads((OUT/'detector.json').read_text())['detector'],
              'clock_delay_ticks':json.loads((OUT/'survey_summary.json').read_text())['clock_delay_ticks'],
              'fit':{}}
    design={}
    for mode in ('clock','sensor'):
        raw=[r for r in training if r['mode']==mode and r['eligible'] and r['direction']>=0]
        checked=[r for r in validation if r['mode']==mode and r['direction']>=0]
        primitive={str(offset):sum(terminal(r,idx) for r in checked) for idx,offset in enumerate(OFFSETS)}
        fixed=max(OFFSETS,key=lambda a:primitive[str(a)])
        models={}
        thresholds={}
        for kind in ('phase','sensor'):
            x=np.array([r['feature'][kind] for r in raw])
            models[kind]=[logistic(x,np.array([terminal(r,idx) for r in raw])) for idx in range(3)]
            # Paired tuning only on development scenes and withheld contiguous blocks.
            candidates=[0.,.01,.025,.05,.075,.10,.15,.20,1.]
            def rank(threshold):
                choices=[select(models,r['feature'],kind,threshold) for r in checked]
                return (sum(terminal(r,OFFSETS.index(a)) for r,a in zip(checked,choices)),
                        -sum(a!=0 for a in choices))
            thresholds[kind]=max(candidates,key=rank)
        controls['fit'][mode]=dict(models=models,thresholds=thresholds,best_fixed=fixed)
        held=[dict(r,arms={p:dict(r['results'][OFFSETS.index(a)],offset=a)
                            for p,a in zip(POLICIES,(*OFFSETS,
                            select(models,r['feature'],'phase',thresholds['phase']),
                            select(models,r['feature'],'sensor',thresholds['sensor'])))})
              for r in checked]
        design[mode]=assess(held,fixed)
    dev_sd=design['sensor']['effects']['vs_keep']['terminal_rejoin']['sd']
    fall_sd=design['sensor']['effects']['vs_keep']['full_fall']['sd']
    desired=math.ceil(((1.96+.84)*dev_sd/c['primary_target'])**2)
    n=next((n for n in c['sample_grid'] if n>=desired),max(c['sample_grid']))
    squat=rows_for('squat_cal')
    frac=defaultdict(list)
    for row in squat:
        if row['direction']>=0:
            frac[row['dose']].append(row['terminal_rejoin'])
    ratios=sorted((dose,float(np.mean(v))) for dose,v in frac.items())
    center=min(range(1,len(ratios)-1),key=lambda i:abs(ratios[i][1]-.5))
    doses=[d for d,_ in ratios[center-1:center+2]]
    tracked=['detector.json','survey_summary.json','latency_summary.json','train.jsonl.gz',
             'validate.jsonl.gz','squat_cal.jsonl.gz']
    lock=dict(n=n,desired_n=desired,primary_scene_sd=dev_sd,fall_scene_sd=fall_sd,
              guardrail_aim_precision_n=math.ceil(((1.645+.84)*fall_sd/c['fall_margin'])**2),
              controls=controls,development=design,
              squat_calibration={str(x):p for x,p in ratios},squat_doses=doses,
              sources=marks(),assets=asset_marks(assets),
              development_artifacts={f:digest(OUT/f) for f in tracked},
              pre_evaluation_git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    name=OUT/'lock.json'
    if name.exists() and json.loads(name.read_text())!=lock:
        raise RuntimeError('Existing evaluation lock differs')
    save_json(name,lock)
    print(json.dumps(dict(n=n,desired_n=desired,best_fixed={m:x['best_fixed'] for m,x in controls['fit'].items()},
        clock_delay_ticks=controls['clock_delay_ticks'],squat_doses=doses),indent=2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['detector','survey','latency','train','validate','squat_cal','freeze',
                                    'confirm','robustness','squat'])
    p.add_argument('--assets',type=Path,default=DEFAULT_ASSETS)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    assets=args.assets.resolve()
    load_frozen(assets)
    OUT.mkdir(exist_ok=True)
    if args.stage=='freeze':
        fit_freeze(assets)
    else:
        stage_run(args.stage,assets,args.workers)


if __name__=='__main__':
    main()
