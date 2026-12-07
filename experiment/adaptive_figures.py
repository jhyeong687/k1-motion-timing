"""Generate scientific plots and the public trial tables from the locked follow-up."""
import csv
import gzip
import io
import json
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).parent/'_progress/mpl'))

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from adaptive_study import OUT, rows_for
from adaptive_control import POLICIES


ROOT=OUT.parents[1]
ASSETS=ROOT/'docs/assets'
PAPER=ROOT/'paper/figures'
NAVY,BLUE,TEAL,GREY='#2d5475','#2f80b0','#26817d','#637684'
RUST='#b76040'
NAMES=['Keep','Delay','Advance','Phase','Sensor']
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','axes.linewidth':.65,
 'font.size':10,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
 'pdf.fonttype':42,'ps.fonttype':42})


def save(fig,name):
    fig.savefig(PAPER/(name+'.pdf'),bbox_inches='tight',pad_inches=.045,facecolor='white')
    fig.savefig(ASSETS/(name+'.png'),dpi=260,bbox_inches='tight',pad_inches=.065,facecolor='white')
    plt.close(fig)


def paired_fig(data):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.7,2.85),gridspec_kw={'width_ratios':[1,1.02]})
    fig.subplots_adjust(left=.09,right=.97,top=.79,bottom=.20,wspace=.55)
    x=np.arange(len(NAMES))
    for mode,delta,color,label in [('clock',-.17,GREY,'Simulator onset'),('sensor',.17,BLUE,'Sensor alarm')]:
        vals=[100*data[mode]['arms'][p]['rejoin_rate'] for p in POLICIES]
        a.bar(x+delta,vals,.34,label=label,color=color)
    a.set(ylabel='Terminal rejoin (%)', xticks=x, xticklabels=NAMES,title='(A) Same assigned disturbances')
    a.set_axisbelow(True)
    a.grid(axis='y',color='#e5ebf0',lw=.5)
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.98),
               ncol=2,frameon=False)
    contrasts=[('vs_keep','Sensor vs. keep','terminal_rejoin'),
               ('vs_fixed','Sensor vs. fixed','terminal_rejoin'),
               ('vs_phase','Sensor vs. phase','terminal_rejoin'),
               ('vs_keep','Fall vs. keep','full_fall')]
    b.axvline(0,color=GREY,ls=':',lw=.8)
    for index,(contrast,_,metric) in enumerate(contrasts):
        for mode,shift,color in [('clock',-.13,GREY),('sensor',.13,BLUE)]:
            d=data[mode]['effects'][contrast][metric]
            b.hlines(index+shift,*[100*x for x in d['ci95']],color=color,lw=1.3)
            b.plot(100*d['mean'],index+shift,'o',color=color,ms=4.3)
    b.set(yticks=range(len(contrasts)),yticklabels=[label for _,label,_ in contrasts],
          xlabel='Paired change (percentage points)',title='(B) Scene-bootstrap 95% intervals')
    b.invert_yaxis()
    save(fig,'adaptive-comparison')


def timing_fig(data):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.55,2.8))
    fig.subplots_adjust(left=.09,right=.96,top=.78,bottom=.23,wspace=.40)
    timings=sorted(int(k) for k in data['latency'])
    source=[data['latency'][str(t)] for t in timings]
    x=[20*t for t in timings]
    a.plot(x,[100*r['ceiling']/r['n'] for r in source],'o-',color=TEAL,label='Hindsight ceiling')
    a.plot(x,[100*max(r['arms'])/r['n'] for r in source],'s-',color=NAVY,label='Best fixed on this grid')
    a.axhline(100*source[0]['arms'][0]/source[0]['n'],color=GREY,lw=.85,ls=':',label='Keep')
    a.set(title='(A) Development timing grid',ylabel='Terminal rejoin (%)',
          xlabel='Command onset after push (ms)',xticks=x)
    a.legend(frameon=False,fontsize=8.5,loc='best')
    latency=data['sensor']['detector']
    if latency['histogram_ms']:
        ticks,counts=zip(*sorted((int(t),n) for t,n in latency['histogram_ms'].items()))
        b.bar(ticks,counts,14,color=BLUE)
        b.axvline(latency['median_ms'],ls=':',lw=1,color=NAVY)
        b.set(xlim=(0,max(ticks)+20))
    b.set(title='(B) First valid Dance2 alarm',ylabel='Pushed conditions',
          xlabel='Time since push (ms)')
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e5ebf0',lw=.5)
    save(fig,'adaptive-latency')


def robustness_fig(data):
    variants={'nominal':'Matched 2 ms','dt_1ms':'1 ms step','dt_0p5ms':'0.5 ms step',
              'pulse_80ms':'80 ms pulse','pulse_120ms':'120 ms pulse',
              'low_friction':'0.65× friction','sensor_latency':'20 ms sensor delay',
              'command_latency':'20 ms command delay'}
    fig,axs=plt.subplots(1,2,figsize=(7.45,3.1),sharey=True)
    fig.subplots_adjust(left=.24,right=.965,top=.84,bottom=.20,wspace=.22)
    for a,metric,title,color in zip(axs,['terminal_rejoin','full_fall'],
                        ['(A) Terminal rejoin','(B) Any fall'],[TEAL,RUST]):
        for i,k in enumerate(variants):
            r=data['robustness'][k]['effects']['vs_keep'][metric]
            a.hlines(i,*[100*x for x in r['ci95']],color=color,lw=1.3)
            a.plot(100*r['mean'],i,'o',color=color,ms=3.8)
        a.axvline(0,color=GREY,ls=':',lw=.8)
        a.set(title=title, yticks=range(len(variants)),yticklabels=variants.values(),
              ylim=(len(variants)-.5,-.5),xlabel='Sensor vs. keep (percentage points)')
        a.grid(axis='y',color='#e5ebf0',lw=.5)
    save(fig,'adaptive-robustness')


def transfer_fig(data):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.6,2.8))
    fig.subplots_adjust(left=.08,right=.96,top=.79,bottom=.20,wspace=.43)
    x=np.arange(len(NAMES))
    for axis,metric,title in [(a,'terminal_rejoin','(A) Terminal rejoin'),(b,'full_fall','(B) Any fall')]:
        for group,offset,color,label in [('sensor',-.16,BLUE,'Dance2'),('squat',.16,TEAL,'Squat')]:
            values=[100*data[group]['arms'][p][metric]/data[group]['arms'][p]['n'] for p in POLICIES]
            axis.bar(x+offset,values,.32,color=color,label=label)
        axis.set(title=title,xticks=x,xticklabels=NAMES,ylabel='Pushed conditions (%)')
        axis.set_axisbelow(True)
        axis.grid(axis='y',color='#e5ebf0',lw=.5)
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,.985),
               ncol=2,frameon=False)
    save(fig,'adaptive-squat')


def archive(stage):
    data=rows_for(stage)
    with (ASSETS/f'adaptive-{stage}.csv.gz').open('wb') as stream, gzip.GzipFile(
            filename='',mode='wb',fileobj=stream,mtime=0) as compressed:
        with io.TextIOWrapper(compressed,newline='',write_through=True) as output:
            writer=None
            for row in data:
                for arm, values in row['arms'].items():
                    record={k:v for k,v in row.items() if k not in ('results','arms')}
                    record.update(arm=arm,**values)
                    if writer is None:
                        writer=csv.DictWriter(output,fieldnames=record.keys())
                        writer.writeheader()
                    writer.writerow(record)


def main():
    result=json.loads((OUT/'summary.json').read_text())
    paired_fig(result)
    timing_fig(result)
    robustness_fig(result)
    transfer_fig(result)
    for stage in ('confirm','robustness','squat'):
        archive(stage)


if __name__=='__main__':
    main()
