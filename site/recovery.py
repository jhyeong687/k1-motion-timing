"""Render the K1 detector comparison from paired outcomes, without rerunning MuJoCo."""
from collections import Counter
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'results' / 'contact'
BASE, PHASE = 'raw-recalibrated', 'phase-temporal'
REJOIN = 'rejoin_1500'


def records(stem):
    with gzip.open(ARCHIVE / (stem + '.jsonl.gz'), 'rt') as stream:
        yield from map(json.loads, stream)


def summarize(summary, pulse):
    alerts = Counter((case[BASE]['valid'], case[PHASE]['valid'])
                     for run in records('alert-verification')
                     for case in run['pushed'] if case['pulse_ms'] == pulse)
    returns = Counter((run['outcomes'][BASE][REJOIN], run['outcomes'][PHASE][REJOIN])
                      for run in records('coupling') if run['pulse_ms'] == pulse)
    detection = summary['alert-verification']['by_pulse_ms'][str(pulse)]
    recovery = summary['coupling'][str(pulse)]
    n = detection['n']
    assert n == recovery['n'] == sum(alerts.values()) == sum(returns.values())
    for i, name in enumerate((BASE, PHASE)):
        assert sum(v for k, v in alerts.items() if k[i]) == detection['counts'][name]
        assert sum(v for k, v in returns.items() if k[i]) == recovery['counts'][name][REJOIN]
    return n, alerts, returns, detection['phase_vs'][BASE], recovery['phase_vs'][BASE][REJOIN]


def pct(value):
    return f'{value:+.2f}'.replace('-', '−')


def chart(title, n, pairs, change):
    a = pairs[True, True] + pairs[True, False]
    b = pairs[True, True] + pairs[False, True]
    low, high = change['ci']
    bars = ''.join(
        f'<div class="comparison-row"><span>{label}</span>'
        f'<i aria-hidden="true"><i style="width:{100 * total/n:.4f}%"></i></i><b>{total}건</b></div>'
        for label, total in [('기준', a), ('구간별', b)])
    return f'''<figure class="comparison">
      <figcaption>{title} <strong>{pct(change['pp'])}%p</strong></figcaption>
      {bars}
      <p class="interval">차이의 95% 신뢰구간 &nbsp; {pct(low)} ~ {pct(high)}%p</p>
    </figure>'''


def paired_plot(n, cases):
    # Group by paired result. Each mark represents one experimental condition.
    labels = [('gain', '구간별 검출기에서만 복귀', cases[False, True]),
              ('loss', '기준 검출기에서만 복귀', cases[True, False]),
              ('both', '둘 다 복귀', cases[True, True]),
              ('neither', '둘 다 미복귀', cases[False, False])]
    cols = 40
    rows = (n + cols - 1) // cols
    start, marks, legend = 0, [], []
    for group, label, size in labels:
        # One compound path per group, in reading order.
        points = ''.join(f'M{(i%cols)*10+1} {(i//cols)*10+1}h7v7h-7z'
                         for i in range(start, start + size))
        marks.append(f'<path class="{group}" d="{points}"/>')
        legend.append(f'<li class="{group}"><span>{label}</span><b>{size}건</b></li>')
        start += size
    return f'''<figure class="pairs">
      <svg viewBox="0 0 {cols * 10} {rows * 10}" aria-hidden="true">{''.join(marks)}</svg>
      <figcaption>한 칸은 외란 한 건을 뜻한다. 같은 결과끼리 모았다.</figcaption>
    </figure><div class="breakdown">
      <h3>복귀 여부가 바뀐 {cases[False, True] + cases[True, False]}건</h3>
      <p>검출기를 바꾸자 {cases[False, True]}건은 새로 복귀했고, 반대로 {cases[True, False]}건은 복귀하지 못했다.</p>
      <ul>{''.join(legend)}</ul>
    </div>'''


def panel(summary, pulse):
    n, alerts, returns, alarm_effect, return_effect = summarize(summary, pulse)
    return f'''<div class="pulse-panel" id="pulse-{pulse}">
      <div class="comparison-grid">
        {chart("120 ms 안에 감지", n, alerts, alarm_effect)}
        {chart("1.5초 시점에 복귀", n, returns, return_effect)}
      </div>
      <div class="pair-layout">{paired_plot(n, returns)}</div>
    </div>'''


def results(summary):
    return f'''<div class="comparison-block">
      <fieldset class="pulse-switch">
        <legend>몸통을 민 시간</legend>
        <label><input type="radio" name="pulse" value="240" checked><span>240 ms</span></label>
        <label><input type="radio" name="pulse" value="120"><span>120 ms</span></label>
      </fieldset>
      <span class="denominator">각 검출기 720건 · 경보가 없던 경우 포함</span>
      {panel(summary, 240)}{panel(summary, 120)}
    </div>'''


def strip(summary):
    verify = summary['alert-verification']['by_pulse_ms']['240']
    post = summary['coupling']['240']
    def metric(title, a, b, effect):
        return f'''<div><dt>{title}</dt><dd>{a}<span aria-hidden="true"> → </span><span class="sr-only">건에서 </span><b>{b}</b>건 <small>{pct(effect['pp'])}%p</small></dd></div>'''
    return f'''<div class="result-strip">
      <div class="wrap summary-inner">
        <p><strong>같은 외란 {post['n']}건</strong> <span>240 ms 동안 밀었을 때</span><br>기준 검출기 → 구간별 검출기</p>
        <dl>
        {metric('120 ms 안에 감지', verify['counts'][BASE], verify['counts'][PHASE], verify['phase_vs'][BASE])}
        {metric('1.5초 시점에 복귀', post['counts'][BASE][REJOIN], post['counts'][PHASE][REJOIN], post['phase_vs'][BASE][REJOIN])}
        </dl>
      </div></div>'''
