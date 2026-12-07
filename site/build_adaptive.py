"""Materialize review text and report results from the archived follow-up."""
from html import escape
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/adaptive'
TEMPLATE=Path(__file__).with_name('adaptive.template.html')
POLICIES=['keep','delay','advance','phase','sensor']
KO={'keep':'기준 박자','delay':'항상 지연','advance':'항상 앞당김',
    'phase':'모션 구간 선택기','sensor':'센서 선택기'}
EN={'keep':'keep','delay':'fixed delay','advance':'fixed advance',
    'phase':'phase-only','sensor':'sensor'}
DIRECTION={0:'전방',90:'왼쪽',180:'후방',270:'오른쪽'}
ENDPOINT={'Terminal rejoin':'동작 복귀','Acute fall':'조기 낙상','Late fall':'지연 낙상',
          'Upright, off-reference':'낙상 없음·미복귀'}


def pp(x):
    return f'{100*x:+.2f}'


def bounds(x):
    return ', '.join(pp(v) for v in x['ci95'])


def percent(n,total):
    return f'{100*n/total:.2f}'


def summaries(result):
    n=result['sensor']['arms']['keep']['n']
    k=result['sensor']
    c=result['clock']
    s=result['squat']
    comparisons={
        'Keep':k['effects']['vs_keep']['terminal_rejoin'],
        'Fixed':k['effects']['vs_fixed']['terminal_rejoin'],
        'Phase':k['effects']['vs_phase']['terminal_rejoin'],
        'Fall':k['effects']['vs_keep']['full_fall'],
        'Clock':c['effects']['vs_keep']['terminal_rejoin'],
        'ClockFixed':c['effects']['vs_fixed']['terminal_rejoin'],
        'Squat':s['effects']['vs_keep']['terminal_rejoin']}
    data=dict(Contexts=f'{n:,}',Scenes=str(result['n']),Simulated=f"{sum(r['simulated'] for r in result['runs'].values()):,}",
              TargetN=str(result['desired_n']),
              Gate='met' if result['passed'] else 'unmet',
              KeepCount=f"{k['arms']['keep']['terminal_rejoin']:,}",
              SensorCount=f"{k['arms']['sensor']['terminal_rejoin']:,}",
              Oracle=f"{k['oracle']:,}",FixedName=EN[k['fixed']],
              FixedCount=f"{k['arms'][k['fixed']]['terminal_rejoin']:,}",
              FixedVsKeep=pp(comparisons['Keep']['mean']-comparisons['Fixed']['mean']),
              FallUpper=pp(comparisons['Fall']['u95']),AlarmCount=f"{k['detector']['correct']:,}",
              AlarmMedian=f"{k['detector']['median_ms']:.0f}" if k['detector']['median_ms'] is not None else 'n/a',
              AlarmNinety=f"{k['detector']['p90_ms']:.0f}" if k['detector']['p90_ms'] is not None else 'n/a',
              AlarmPrior=f"{k['detector']['prior']:,}",AlarmMiss=f"{k['detector']['missed']:,}",
              AlarmAfterFall=f"{k['detector']['after_fall']:,}",
              ShamCount=str(k['sham']['alarms']),ShamN=str(k['sham']['episodes']),
              ShamChanges=str(k['sham']['active']['sensor']),
              SquatShamCount=str(s['sham']['alarms']),SquatShamN=str(s['sham']['episodes']),
              SquatCount=f"{s['arms']['keep']['n']:,}",
              SquatDoses=', '.join(f'{x:.2f}' for x in result['squat_doses']),
              Gains=str(k['saved']),Losses=str(k['lost']),
              SquatValid=f"{s['detector']['correct']:,}",
              DevMedian=f"{20*result['survey']['median_ticks']:.0f}",
              ClockDelay=str(20*result['survey']['clock_delay_ticks']))
    for name,stat in comparisons.items():
        data[name+'Change']=pp(stat['mean'])
        data[name+'CI']=bounds(stat)
    lines=[rf'\newcommand{{\Adaptive{k}}}{{{v}}}' for k,v in data.items()]
    lines.append(r'\newcommand{\AdaptiveOutcomeRows}{%')
    for policy in POLICIES:
        values=[]
        for column in (c,k,s):
            row=column['arms'][policy]
            values.append(f"{row['terminal_rejoin']:,} / {row['n']:,}")
        values.extend([f"{k['arms'][policy]['full_fall']:,}",
                       f"{k['arms'][policy]['offsets'].get('-40',0)+k['arms'][policy]['offsets'].get('40',0):,}"])
        lines.append(' & '.join([EN[policy].capitalize(),*values])+' '+chr(92)*2)
    lines.append('}')
    (ROOT/'paper/adaptive-results.tex').write_text('\n'.join(lines)+'\n')
    return data


def render_video(name, example):
    two=[f"{KO[p['policy']]} ({p['offset']:+d} ms) · {ENDPOINT[p['outcome']]}"
         for p in example['pair']]
    intro=(f"{example['clip']} · 장면 {example['scene']} · {example['onset']:.2f}초 외란 · "
           f"{DIRECTION[example['direction']]} · {example['dose']:.2f} m/s")
    caption=f"{intro}. 외란 후 {example['delay_ms']} ms에 감지. 왼쪽은 {two[0]}, 오른쪽은 {two[1]}."
    asset=ROOT/'docs/assets'
    (asset/(name+'.vtt')).write_text('WEBVTT\n\n00:00:00.000 --> 00:00:02.300\n'+'\n'.join(two)+'\n')
    return f'''<figure class="followup-video">
      <video controls muted playsinline preload="none" poster="assets/{name}-poster.jpg" aria-label="{escape(intro)}">
        <source src="assets/{name}.mp4" type="video/mp4">
        <track kind="captions" label="한국어" srclang="ko" src="assets/{name}.vtt">
      </video><figcaption>{escape(caption)}</figcaption></figure>'''


def section(result,demos,values):
    k,c,s=(result[name] for name in ('sensor','clock','squat'))
    n=k['arms']['keep']['n']
    statement=(f"센서 선택기의 복귀율 변화는 기준 박자 대비 {values['KeepChange']}%p"
               f" (95% 구간 {values['KeepCI']}), 개발에서 고른 최선 고정 규칙 대비 "
               f"{values['FixedChange']}%p (95% 구간 {values['FixedCI']})였다. "
               f"같은 센서 검출 시점에서 {KO[k['fixed']]} 규칙은 {values['FixedCount']}개, "
               f"기준 박자는 {values['KeepCount']}개 조건에서 복귀했다.")
    gate=('사전에 고정한 성공 기준을 충족했다.' if result['passed'] else
          '사전에 고정한 복귀율 기준에 미달했다.')
    rows=[]
    for name in POLICIES:
        cells=[]
        for mode in (c,k,s):
            a=mode['arms'][name]
            cells.append(f"{a['terminal_rejoin']:,}/{a['n']:,} ({percent(a['terminal_rejoin'],a['n'])}%)")
        rows.append('<tr><th scope="row">'+KO[name]+'</th>'+''.join(f'<td>{x}</td>' for x in cells)+'</tr>')
    transfer=(f"Squat은 새 정책과 모션으로 옮겨 본 별도 시험이다. 센서 선택기의 기준 박자 대비 변화는 "
              f"{values['SquatChange']}%p였고, 외란 없는 장면 {values['SquatShamN']}개 중 "
              f"{values['SquatShamCount']}개에서 경보가 울렸다.")
    check_labels={
        'rejoin_at_least_3pp':'기준 박자 대비 복귀율 +3%p 이상',
        'CI_above_keep':'기준 박자 대비 복귀율 95% 구간 하한 > 0',
        'CI_above_frozen_fixed':'최선 고정 대비 복귀율 95% 구간 하한 > 0',
        'fall_margin':'전체 낙상 증가의 단측 95% 상한 ≤ +1%p',
        'sham_alarm':'무외란 장면의 관측 경보율 ≤ 5%'}
    gates=''.join(f'<li><span>{escape(check_labels[key])}</span><b>{"충족" if passed else "미충족"}</b></li>'
                  for key,passed in result['gate'].items())
    vals=dict(ADAPTIVE_SUMMARY=statement,ADAPTIVE_GATE=gate,ADAPTIVE_ROWS=''.join(rows),
              ADAPTIVE_CHECKS=gates,
              ADAPTIVE_ALARMS=f"Dance2 외란 {n:,}개 중 {values['AlarmCount']}개를 외란 발생 뒤 낙상 기록 전에 감지했다. "
                              f"검출 지연의 중앙값은 {values['AlarmMedian']} ms, 90번째 백분위수는 {values['AlarmNinety']} ms였다. "
                              f"외란 없는 Dance2 장면 {values['ShamN']}개 중 {values['ShamCount']}개에서 경보가 발생했고, "
                              f"센서 선택기는 그중 {values['ShamChanges']}개에서 실제로 박자를 바꿨다.",
              ADAPTIVE_UPLOAD=''.join(render_video(n,d) for n,d in demos.items() if n!='adaptive-squat'),
              ADAPTIVE_SQUAT_VIDEO=(render_video('adaptive-squat',demos['adaptive-squat'])
                                    if 'adaptive-squat' in demos else ''),
              ADAPTIVE_TRANSFER=transfer,
              ADAPTIVE_CONTEXT=f"{values['Scenes']}개 새 Dance2 장면, {n:,}개 외란 조건. "
                               f"별도의 시뮬레이터 시점 비교는 개발에서 정한 {values['ClockDelay']} ms 뒤에 개입했다.")
    text=TEMPLATE.read_text()
    for key,value in vals.items():
        text=text.replace(f'@@{key}@@',value)
    assert '@@' not in text
    return text


def build():
    result=json.loads((OUT/'summary.json').read_text())
    return section(result,json.loads((OUT/'demos.json').read_text()),summaries(result))


if __name__=='__main__':
    print(build())
