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
ARMS = [('-40', '40 ms delay'), ('0', 'Original clock'), ('40', '40 ms advance')]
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
    for offset, label in ARMS:
        row = result['arms'][offset]
        bins = ' & '.join(f'{row[key]:,}' for key in ['n',*OUTCOMES])
        lines.append(label+' & '+bins+' '+chr(92)*2)
    lines.append('}')
    (PAPER/'results.tex').write_text('\n'.join(lines)+'\n')


def main():
    result = json.loads((RESULTS/'summary.json').read_text())
    arms = result['arms']
    delayed = result['effects']['-40']
    sham = result['sham_delay_rmse_delta_deg']
    total = sum(run['rows'] for run in result['runs'].values())
    pushed = sum(row['n'] for row in arms.values())
    generate_paper(result, delayed, sham, total, pushed)
    replay = RESULTS/'demo.json'
    if not replay.exists():
        print('Paper macros built; site awaits verified replays.')
        return
    cases = json.loads(replay.read_text())
    test, rejoin = (cases[k] for k in ('holdout','rejoin'))
    effect = delayed['acute_fall']
    low, high = interval(effect)
    table = []
    for offset, label in ARMS:
        row = arms[offset]
        cells = ''.join(f'<td>{escape(cell_count(row,k))}</td>' for k in OUTCOMES)
        table.append(f'<tr><th scope="row">{label}</th><td>{row["n"]:,}</td>{cells}</tr>')
    verdict = ('A 40 ms delay reduced acute falls by '
               f'{abs(100*effect["mean"]):.2f} percentage points, below the 8-point target. '
               f'Full-clip falls rose by {100*delayed["full_fall"]["mean"]:.2f} points '
               f'and terminal rejoin declined by {abs(100*delayed["terminal_rejoin"]["mean"]):.2f} points.')
    note = (f'The sham-adjusted acute difference for delay was {pp(effect["mean"])} points '
            f'(95% interval {low} to {high}). All 864 sham branches stayed upright and rejoined the motion. '
            'The intervention shows how the evaluation horizon changes the answer on this tracker.')
    demo = (f'The same {1000*float(test[0]["pulse_s"]):.0f} ms leftward push at {float(test[0]["onset_s"]):.2f} s gives an acute fall '
            f'at +{float(test[0]["first_fall_s"]):.3f} s and a late fall '
            f'at +{float(test[1]["first_fall_s"]):.3f} s under delay.')
    rejoin_text = (f'At {float(rejoin[0]["dose_m_s"]):.2f} m/s, the original clock falls at +'
                   f'{float(rejoin[0]["first_fall_s"]):.3f} s, while the delayed branch clears the fall '
                   'criterion and rejoins the reference at the end of the clip. This is an illustrative pair.')
    values = {'TOTAL': f'{total:,}', 'LATECOUNT': f"{sum(a['late_fall'] for a in arms.values()):,}",
              'CONFIRMPUSH': f'{pushed:,}', 'PRIMARY': pp(effect['mean']).replace('-', '−')+' pp',
              'WHOLE': pp(delayed['full_fall']['mean'])+' pp', 'VERDICT': escape(verdict), 'CONFIRM_NOTE': escape(note), 'TABLE': ''.join(table),
              'DEMO_CAPTION': escape(demo), 'REJOIN_CAPTION': escape(rejoin_text)}
    page = TEMPLATE.read_text()
    for key, value in values.items():
        page = page.replace(f'@@{key}@@', value)
    assert '@@' not in page
    (DOCS/'index.html').write_text(page)
    for stage in ('confirm','sensitivity'):
        name = stage+'.csv.gz'
        shutil.copyfile(RESULTS/name,DOCS/'assets'/name)
    for name, description in [('holdout', demo), ('rejoin', rejoin_text),
                              ('pilot','Dance1 pilot. A 560 N leftward pulse at 1.36 seconds completes the clip. The same pulse at 1.32 seconds causes a fall.')]:
        text = 'WEBVTT\n\n00:00:00.000 --> 00:00:04.000\n'+description+'\n'
        (DOCS/'assets'/f'{name}.vtt').write_text(text)


if __name__ == '__main__':
    main()
