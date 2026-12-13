"""Materialize the project page and paper result macros from the run output."""
from collections import Counter
import csv
import gzip
from html import escape
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DOCS, PAPER = (ROOT / name for name in ('results', 'docs', 'paper'))
TEMPLATE = Path(__file__).with_name('index.template.html')
ARMS = [('-40', '40 ms 지연'), ('0', '기준 시각'), ('40', '40 ms 앞당김')]
PAPER_ARMS = ['40 ms delay', 'Original clock', '40 ms advance']
OUTCOMES = ['acute_fall', 'late_fall', 'stable_unrejoined', 'terminal_rejoin']


def pp(rate):
    return f'{100*rate:+.2f}'


def interval(result):
    low, high = result['ci95']
    return pp(low), pp(high)


def cell_count(row, metric):
    return f"{row[metric]:,} ({100*row[metric]/row['n']:.1f}%)"


def transition_counts():
    with gzip.open(RESULTS/'confirm.csv.gz','rt',newline='') as stream:
        rows = {(r['scene'], r['onset_tick'], r['direction_deg'], r['dose_m_s'], r['clock_offset_ms']):
                next(metric for metric in OUTCOMES if r[metric]=='True')
                for r in csv.DictReader(stream) if int(r['direction_deg']) >= 0}
    return Counter((v, rows[(*k[:-1],'-40')]) for k,v in rows.items() if k[-1]=='0')


def generate_paper(result, delayed, sham, total, pushed):
    macros = {'TotalRuns': f'{total:,}', 'PushRuns': f'{pushed:,}',
              'LateRuns': f"{sum(a['late_fall'] for a in result['arms'].values()):,}",
              'CampSD': f"{100*result['frozen']['calibration_scene_sd']:.2f}",
              'Scenes': str(result['frozen']['confirmation_scenes']),
              'ShamMean': f"{sham['mean']:.3f}", 'ShamUpper': f"{sham['upper_onesided95']:.3f}"}
    for prefix, metric in [('Acute','acute_fall'),('Late','late_fall'),('Full','full_fall'),('Rejoin','terminal_rejoin')]:
        macros[prefix+'Effect'] = pp(delayed[metric]['mean'])
        macros[prefix+'Interval'] = ', '.join(interval(delayed[metric]))
    for prefix, direction in [('Front','0'),('Left','90'),('Back','180'),('Right','270')]:
        macros[prefix+'Effect'] = pp(result['direction_effects'][direction]['-40']['mean'])
    advanced = result['effects']['40']
    macros['AdvanceAcute'] = pp(advanced['acute_fall']['mean'])
    macros['AdvanceFull'] = pp(advanced['full_fall']['mean'])
    macros['AdvanceFullInterval'] = ', '.join(interval(advanced['full_fall']))
    macros['MatchedSubset'] = pp(result['sensitivity']['paired_nominal']['-40']['acute_fall']['mean'])
    macros['StepOne'] = pp(result['sensitivity']['dt_1ms']['-40']['acute_fall']['mean'])
    macros['StepHalf'] = pp(result['sensitivity']['dt_0p5ms']['-40']['acute_fall']['mean'])
    macros['DelayedCommand'] = pp(result['sensitivity']['command_delay_20ms']['-40']['acute_fall']['mean'])
    transitions = transition_counts()
    macros['AcuteToLate'] = str(transitions['acute_fall','late_fall'])
    macros['LateToAcute'] = str(transitions['late_fall','acute_fall'])
    macros['PhaseMinutes'] = f"{sum(run['measured_runtime_s'] for run in result['runs'].values())/60:.2f}"
    lines = [rf'\newcommand{{\{name}}}{{{value}}}' for name,value in macros.items()]
    lines.append(r'\newcommand{\OutcomeRows}{%')
    for (offset, _), label in zip(ARMS, PAPER_ARMS):
        row = result['arms'][offset]
        bins = ' & '.join(f'{row[key]:,}' for key in ['n',*OUTCOMES])
        lines.append(label+' & '+bins+' '+chr(92)*2)
    lines.append('}')
    (PAPER/'results.tex').write_text('\n'.join(lines)+'\n')


CASE_COPY = {
    'holdout': ('지연 뒤 늦은 낙상', '기준 시각에서는 조기 낙상이 발생했다. 40 ms 지연에서는 1.20초까지 버텼지만 이후 넘어졌다.'),
    'rejoin': ('지연 뒤 동작 복귀', '같은 시점에 조금 작은 왼쪽 외란을 줬다. 40 ms 지연을 적용한 실행은 넘어지지 않고 원래 동작으로 돌아왔다.'),
    'delay-failure': ('지연 뒤 조기 낙상', '앞으로 미는 외란에 기준 시각의 실행은 동작에 복귀했다. 40 ms 늦춘 실행은 조기 낙상으로 끝났다.'),
    'advance-rejoin': ('앞당긴 뒤 동작 복귀', '뒤로 미는 외란에서 기준 시각의 실행은 넘어졌다. 40 ms 앞당긴 실행은 원래 동작에 복귀했다.'),
    'onset-window': ('외란 시점 0.20초 차이', 'Dance1에서 같은 크기와 몸 기준 방향의 외란을 두 시점에 줬다. 1.40초에는 조기 낙상, 1.60초에는 동작에 복귀했다.'),
    'push-control': ('무외란과 외란 비교', '같은 자세에서 힘을 주지 않은 실행은 복귀했다. 왼쪽으로 100 ms 동안 힘을 가한 실행은 조기 낙상했다.'),
}
DIRECTIONS = {'-1':'없음', '0':'앞', '90':'왼쪽', '180':'뒤', '270':'오른쪽'}
OUTCOME_COPY = dict(zip(OUTCOMES, ['조기 낙상','지연 낙상','낙상 없음·미복귀','동작 복귀']))


def clip_branches(name, rows):
    labels = {offset: label for offset, label in ARMS}
    if name == 'push-control':
        labels = {'-1':'무외란', '90':'외란 적용'}
    branches = []
    for row in rows:
        label = labels[row['direction_deg'] if name=='push-control' else row['clock_offset_ms']]
        if name=='onset-window':
            label = f'{float(row["onset_s"]):.2f}초에 외란'
        metric = next(metric for metric in OUTCOMES if row[metric]=='True')
        fall = float(row['first_fall_s']) if row['first_fall_s'] else None
        outcome = OUTCOME_COPY[metric] + (f' +{fall:.3f}초' if fall is not None else '')
        branches.append({'label':label, 'outcome':outcome, 'fall':fall,
                         'end':float(row['horizon_s'])})
    return branches


def generate_replays(cases, heights):
    entries, tiles = {}, []
    for name, (title, description) in CASE_COPY.items():
        rows = cases[name]
        applied = rows[-1]
        clip = 'Dance'+applied['clip'][-1]
        stage = '탐색 실험' if clip=='Dance1' else '확인 실험'
        facts = [f'{float(row["onset_s"]):.2f}초' for row in rows]
        onset = facts[0] if facts[0]==facts[1] else ' / '.join(facts)
        impulse = f'{DIRECTIONS[applied["direction_deg"]]} · {float(applied["dose_m_s"]):.2f} m/s · {1000*float(applied["pulse_s"]):.0f} ms'
        branches = clip_branches(name,rows)
        entries[name] = {'title':title, 'description':description, 'stage':f'{clip} / {stage}',
                         'facts':[['외란 시점',onset],['외란 조건',impulse],['조기 낙상 기준','외란 후 1.20초']],
                         'branches':branches, 'height':heights['cases'][name]}
        current = ' aria-current="true"' if name=='holdout' else ''
        tiles.append(f'<a class="case-choice" data-case="{name}" href="assets/{name}.mp4"{current}>'
                     f'<img src="assets/{name}-poster.jpg" loading="lazy" alt="">'
                     f'<span><strong>{escape(title)}</strong><small>{clip} · {onset}</small></span></a>')
        boundary = max(b['end'] for b in branches)
        captions = [f'{b["label"]} · {b["outcome"]}' for b in branches]
        (DOCS/'assets'/f'{name}.vtt').write_text(
            f'WEBVTT\n\n00:00:00.000 --> 00:00:{boundary:06.3f}\n'+ '\n'.join(captions)+'\n')
    result = {'step_s':heights['step_s'], 'acute_s':1.2, 'cases':entries}
    (DOCS/'assets'/'replays.json').write_text(json.dumps(result,ensure_ascii=False,separators=(',',':'))+'\n')
    return ''.join(tiles)


def main():
    result = json.loads((RESULTS/'summary.json').read_text())
    arms = result['arms']
    delayed = result['effects']['-40']
    sham = result['sham_delay_rmse_delta_deg']
    total = sum(run['rows'] for run in result['runs'].values())
    pushed = sum(row['n'] for row in arms.values())
    generate_paper(result, delayed, sham, total, pushed)
    cases = json.loads((RESULTS/'demo.json').read_text())
    height_file = DOCS/'assets'/'replay-heights.json'
    if not height_file.exists():
        print('Paper macros built. Site awaits synchronized replays.')
        return
    heights = json.loads(height_file.read_text())
    table = []
    for offset, label in ARMS:
        row = arms[offset]
        cells = ''.join(f'<td>{escape(cell_count(row,k))}</td>' for k in OUTCOMES)
        table.append(f'<tr><th scope="row">{label}</th><td>{row["n"]:,}</td>{cells}</tr>')
    effect = delayed['acute_fall']
    low, high = interval(effect)
    note = (f'40 ms 지연의 조기 낙상 변화는 {pp(effect["mean"])}%p '
            f'(95% 구간 {low}~{high}%p)로, 사전에 정한 8%p 개선 기준에 못 미쳤다. '
            '무외란 실행 864회는 모두 끝까지 넘어지지 않고 원래 동작에 복귀했다.')
    values = {'TOTAL':f'{total:,}', 'LATECOUNT':f"{sum(a['late_fall'] for a in arms.values()):,}",
              'CONFIRMPUSH':f'{pushed:,}', 'PRIMARY':pp(effect['mean']).replace('-', '−')+'%p',
              'WHOLE':pp(delayed['full_fall']['mean'])+'%p',
              'REJOIN':pp(delayed['terminal_rejoin']['mean']).replace('-', '−')+'%p',
              'CONFIRM_NOTE':escape(note), 'TABLE':''.join(table), 'CASES':generate_replays(cases,heights),
              'DEMO_CAPTION':escape(CASE_COPY['holdout'][1])}
    page = TEMPLATE.read_text()
    from build_contact import REPORT_NAME, REPORT_URL, build as build_contact
    contact = build_contact()
    page = page.replace('@@CONTACT@@', contact)
    page = page.replace('@@CONTACT_NAV@@', '<a href="#contact-study">실험과 결과</a><a href="#featured-replays">비교 영상</a><a href="#interpretation">해석</a>' if contact else '')
    report_name = REPORT_NAME if contact else 'Reference-Timing-Under-Pushes.pdf'
    report_url = REPORT_URL if contact else report_name+'?v=author-20261207'
    page = page.replace('@@REPORT_URL@@', report_url).replace('@@REPORT_NAME@@', report_name)
    from build_adaptive import build
    adaptive = RESULTS/'adaptive'
    followup = (adaptive/'summary.json').exists() and (adaptive/'demos.json').exists()
    extra = ('<details class="fold extension"><summary>추가 실험 · 센서로 동작 타이밍 선택하기</summary>'
             + build() + '</details>') if followup else ''
    page = page.replace('@@ADAPTIVE@@', extra)
    curve = heights["cases"]["holdout"][1][:101]
    assert len(curve) == 101 and heights["step_s"] == .02
    values["HEIGHTS"] = json.dumps(curve)
    values["WAVE"] = " ".join(f"{4*i},{37-z*43:.3f}" for i,z in enumerate(curve))
    from recovery import strip
    values["STRIP"] = strip(json.loads((RESULTS/'contact/summary.json').read_text())) if contact else ''
    values["REPORT_ITEM"] = (f'<li><a href="{report_url}" download>{report_name[:-4].replace("-", " ")} <span>PDF</span></a></li>'
                             '<li><a href="#contact-data">검출과 복귀 실험 실행별 기록 <span>JSONL.GZ ↑</span></a></li>') if contact else ''
    target = "#featured-replays" if contact else "#replays"
    values["FOCUS_LINK"] = f'<a class="button primary" href="{target}">▶ &nbsp;비교 영상 보기</a>'
    values["LEDE"] = ('K1이 춤을 추거나 스쿼트를 할 때 몸통을 밀어 봤다. 동작 구간별로 센서 오차를 해석하자 120&nbsp;ms 안에 밀림을 감지한 횟수는 늘었지만, 대응 방식을 고정하면 복귀율은 거의 달라지지 않았다.'
                      if contact else '같은 자세에서 같은 힘으로 밀었을 때, 기준 동작을 40&nbsp;ms 늦추면 로봇은 균형을 되찾을까?')
    for key, value in values.items():
        page = page.replace(f'@@{key}@@', value)
    assert '@@' not in page
    (DOCS/'index.html').write_text(page)
    for stage in ('confirm','sensitivity'):
        name = stage+'.csv.gz'
        shutil.copyfile(RESULTS/name,DOCS/'assets'/name)
    (DOCS/'assets'/'pilot.vtt').write_text('WEBVTT\n\n00:00:00.000 --> 00:00:04.000\n'
        'Dance1 탐색 영상. 같은 560 N 왼쪽 외란을 1.36초에 주면 완주했고, 1.32초에 주면 넘어졌다.\n')


if __name__ == '__main__':
    main()
