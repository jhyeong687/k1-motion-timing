"""Verify and render outcome-matched demonstrations from locked evaluations."""
import argparse
from pathlib import Path
from pathlib import Path
import subprocess

import numpy as np
from PIL import ImageDraw

from adaptive_control import TimingRunner
from adaptive_study import OUT, rows_for, verify_lock, save_json
from replays import ASSETS, BACK, FPS, H, W, INK, PUSH, font, frames
from run import CFG, DEFAULT_ASSETS, load_frozen
from sim import Variant


DIRECTION={0:'Forward',90:'Leftward',180:'Backward',270:'Rightward'}
POLICY={'keep':'Original clock','delay':'Fixed delay','advance':'Fixed advance',
        'phase':'Phase selector','sensor':'Sensor selector'}
RESULT={'terminal_rejoin':'Terminal rejoin','acute_fall':'Acute fall',
        'late_fall':'Late fall','stable_unrejoined':'Upright, off-reference'}


def outcome(arm):
    return next(display for key,display in RESULT.items() if arm[key])


def pick(rows, left, right, want, used, require_change):
    eligible=[r for r in rows if r['direction']>=0 and r['event'] is not None
              and r['event']>r['tick'] and r['eligible']
              and r['arms'][left]['offset']!=r['arms'][right]['offset']
              and r['arms'][left]['horizon_s']>=2.3
              and (r['clip'],r['scene'],r['tick'],r['direction'],r['dose']) not in used]
    def best(r):
        a,b=(r['arms'][x]['terminal_rejoin'] for x in (left,right))
        fall_diff=abs((r['arms'][left]['first_fall_s'] or 0.)-(r['arms'][right]['first_fall_s'] or 0.))
        # Curate a visible, verified pair. Selection here is illustrative.
        ideal = (a!=b and b==want) if want is not None else a!=b
        shifted = (r['arms'][right]['full_fall'] != r['arms'][left]['full_fall'])
        return ideal,shifted,fall_diff
    if require_change:
        eligible=[r for r in eligible if best(r)[0]]
    if not eligible:
        return None
    row=max(eligible,key=best)
    used.add((row['clip'],row['scene'],row['tick'],row['direction'],row['dose']))
    return row


def render(name,row,left,right,assets,detector):
    runner=TimingRunner(CFG,row['clip'],assets,Variant(),row['scene_friction'],row['roll_deg'],row['pitch_deg'])
    nominal=runner.nominal()
    tick=row['tick']
    force=row['force_n']
    angle=row['world_deg']
    event=row['event']
    controls=(left,right)
    traces=[]
    results=[]
    labels=[]
    _,alarm,_,_,_=runner.rollout(nominal,tick,force,angle,detector=detector)
    assert alarm==row['alarm']
    for policy in controls:
        expected=row['arms'][policy]
        actual,_,_,trace,start=runner.rollout(nominal,tick,force,angle,decision=event,
                                              offset=expected['offset'],trace=True)
        assert start==tick
        for key in ('full_fall','terminal_rejoin','acute_fall','late_fall','first_fall_s',
                    'tracking_rmse_deg','min_pelvis_m'):
            target=expected[key]
            if isinstance(target,bool) or target is None:
                assert actual[key]==target,(name,key)
            else:
                assert np.isclose(actual[key],target,atol=1e-10,rtol=0),(name,key)
        traces.append(trace)
        results.append(dict(expected,world_direction_deg=angle,pulse_s=.10,
                            acute_fall=str(expected['acute_fall']),full_fall=str(expected['full_fall']),
                            terminal_rejoin=str(expected['terminal_rejoin'])))
        labels.append(POLICY[policy]+' / '+f"{expected['offset']:+d} ms")
    for a,b in zip(traces[0][:event-tick+2],traces[1][:event-tick+2]):
        np.testing.assert_array_equal(a[8],b[8])
    clip=row['clip'].capitalize()
    delay=(event-tick)*CFG['control_dt_s']
    subtitle=f"{DIRECTION[row['direction']]} | {row['dose']:.2f} m/s | first alarm +{delay:.2f} s"
    destination=ASSETS/(name+'.mp4')
    temporary=destination.with_suffix('.tmp.mp4')
    ffmpeg=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast',
            '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)]
    moments=[a['first_fall_s'] for a in results if a['first_fall_s'] is not None]
    still=min((min(moments)+.25) if moments else 1.25,traces[0][-1][0]-.10)
    with subprocess.Popen(ffmpeg,stdin=subprocess.PIPE) as proc:
        try:
            for index,image in enumerate(frames(runner,traces,results,labels,clip+' / Causal comparison',subtitle)):
                if abs(index/FPS-delay)<=.15:
                    draw=ImageDraw.Draw(image)
                    draw.rectangle((862,47,1178,72),fill=BACK)
                    draw.text((1170,55),'SENSOR ALARM',font=font(15,True),fill=PUSH,anchor='rt')
                if index==round(still*FPS):
                    image.save(ASSETS/(name+'-poster.jpg'),quality=91)
                proc.stdin.write(image.tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f'Render failed for {name}')
    temporary.replace(destination)
    return dict(clip=clip,scene=row['scene'],direction=row['direction'],dose=row['dose'],
                onset=row['onset_s'],delay_ms=round(1000*delay),
                pair=[dict(policy=policy,offset=row['arms'][policy]['offset'],
                           outcome=outcome(row['arms'][policy]),
                           fall=row['arms'][policy]['first_fall_s']) for policy in controls])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--assets',type=Path,default=DEFAULT_ASSETS)
    assets=ap.parse_args().assets.resolve()
    load_frozen(assets)
    lock=verify_lock(assets)
    main_rows=[r for r in rows_for('confirm') if r['mode']=='sensor']
    squat=rows_for('squat')
    used=set()
    demos={}
    recipes=[('adaptive-dance2-a',main_rows,True),('adaptive-dance2-b',main_rows,False),
             ('adaptive-squat',squat,None)]
    for name,rows,want in recipes:
        conflicts=[('keep','sensor'),('delay','sensor'),('advance','sensor'),('keep','advance')]
        attempts=[(left,right,True) for left,right in conflicts]+[(left,right,False) for left,right in conflicts]
        for left,right,require_change in attempts:
            row=pick(rows,left,right,want,used,require_change)
            if row is not None:
                demos[name]=render(name,row,left,right,assets,lock['controls']['detector'])
                break
        print(name,demos.get(name),flush=True)
    assert demos
    save_json(OUT/'demos.json',demos)

if __name__=='__main__':
    main()
