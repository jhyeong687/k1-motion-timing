"""Draw manuscript figures and export the project page's observed outcome grid."""
from collections import defaultdict
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/"experiment/_progress/mpl"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from analyze import load, val
from run import CFG, DEFAULT_ASSETS, RESULTS, phase_ticks
from robotis import ROOT
from sim import Runner, Variant

OUT = ROOT/"docs/assets"
PAPER = ROOT/"paper/figures"
BLUE="#0074AD"
GREY="#666666"
ORANGE="#BC5A1F"
AMBER="#D7A439"
TEAL="#267A78"
PALE="#E7EDF1"
INK="#182634"
METHOD_COLORS={-40:BLUE,0:GREY,40:ORANGE}
NAMES={0:"Original", -40:"40 ms delay",40:"40 ms advance"}
DIR={0:"Forward",90:"Left",180:"Backward",270:"Right"}
plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","axes.linewidth":.6,
                     "font.size":9,"xtick.direction":"in","ytick.direction":"in",
                     "xtick.top":True,"ytick.right":True,"xtick.major.width":.6,
                     "ytick.major.width":.6,"xtick.major.size":2.6,"ytick.major.size":2.6,
                     "pdf.fonttype":42,"ps.fonttype":42})


def save(fig,name):
    fig.savefig(PAPER/(name+".pdf"),bbox_inches="tight",pad_inches=.035,facecolor="white")
    fig.savefig(OUT/(name+".png"),dpi=264,bbox_inches="tight",pad_inches=.06,facecolor="white")
    plt.close(fig)


def pilot():
    styles=[(2.,-.04,BLUE,"-","2 ms · delay"),(1.,-.04,ORANGE,"-.","1 ms · delay"),(2.,0,GREY,"--","2 ms · original")]
    # Render the two physical measures using independent axes.
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.55))
    fig.subplots_adjust(wspace=.33,top=.74,bottom=.23)
    illustration=[]
    for dt,offset,color,style,label in styles:
        runner=Runner(CFG,"dance1",DEFAULT_ASSETS,Variant(physics_dt_s=dt/1000),1.,0.,0.)
        checkpoints,_=runner.checkpoints([66])
        metrics,trace=runner.trial(checkpoints[66],66,560,90,round(offset*1000),trace=True)
        t=np.array([item[0] for item in trace])
        for index,axis in enumerate(axs):
            values = [item[index+1] for item in trace]
            axis.plot(t,values,color=color,ls=style,lw=1.13,label=label)
            event=metrics["first_fall_s"]
            if event is not None:
                axis.plot(event,np.interp(event,t,values),"o",color=color,ms=3.7,mec="white",mew=.5)
        illustration.append({"physics_step_ms":dt,"offset_ms":round(offset*1000),**metrics})
    for ax in axs:
        ax.axvspan(0,.10,color=PALE,lw=0,zorder=0)
        ax.axvline(1.20,color="#9A9A9A",ls=":",lw=.85,zorder=1)
        ax.grid(axis="y",color="#E6E6E6",lw=.42)
        ax.set(xlim=(0,4.66),xlabel="Time since push (s)")
    axs[0].set(title="(A) Pelvis height",ylabel="Height (m)",ylim=(.10,.87))
    axs[1].set(title="(B) Joint tracking to original clock",ylabel="Joint RMS error (deg)")
    axs[1].axhline(np.degrees(.2),color="#999999",ls=":",lw=.65)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles+[Patch(facecolor=PALE)],labels+["Push interval"],loc="upper center",
               bbox_to_anchor=(.53,.98),ncol=4,frameon=False,fontsize=8.4)
    (RESULTS/"illustration.json").write_text(json.dumps(illustration,indent=2)+"\n")
    save(fig,"pilot")


def heatmap(rows):
    values=defaultdict(list)
    for r in rows:
        if int(r["direction_deg"])>=0:
            values[(int(r["direction_deg"]),float(r["dose_m_s"]),int(r["onset_tick"]))].append(val(r,"acute_fall"))
    ticks=phase_ticks("development_anchors_s")
    doses=CFG["dose_development_m_s"]
    fig,axes=plt.subplots(2,2,figsize=(7.05,4.15),sharex=True,sharey=True)
    fig.subplots_adjust(wspace=.12,hspace=.34,bottom=.16,right=.865,left=.125,top=.92)
    pal=LinearSegmentedColormap.from_list("paperblue",["#F6F9FB","#96BDD2","#00699F"])
    for panel,(ax,d) in enumerate(zip(axes.flat,CFG["direction_deg"])):
        arr=np.array([[np.mean(values[(d,j,t)]) if values[(d,j,t)] else np.nan for t in ticks] for j in doses])
        using=ax.imshow(arr,origin="lower",vmin=0,vmax=1,aspect="auto",cmap=pal,interpolation="nearest",
                        extent=[ticks[0]*.02-.05,ticks[-1]*.02+.05,-.5,len(doses)-.5])
        ax.set_title(f"({chr(65+panel)}) {DIR[d]}",fontsize=9.6)
        ax.set_yticks(range(len(doses)),[f"{j:.1f}" for j in doses])
    for ax in axes[1,:]:
        ax.set_xlabel("Push onset (s)")
    fig.supylabel("Impulse / mass (m/s)",x=.031)
    bar=fig.colorbar(using,cax=fig.add_axes([.893,.26,.017,.56]),ticks=[0,.5,1])
    bar.set_label("Acute fall fraction")
    save(fig,"development-map")


def confirmation(summary):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.63),gridspec_kw={"width_ratios":[1.04,1]})
    fig.subplots_adjust(wspace=.52,bottom=.25,top=.76)
    codes=[-40,0,40]
    categories=[("acute_fall","Acute fall",ORANGE),("late_fall","Late fall",AMBER),
                ("stable_unrejoined","No fall, no rejoin",PALE),("terminal_rejoin","Terminal rejoin",TEAL)]
    total=np.zeros(3)
    for k,title,c in categories:
        y=np.array([100*summary["arms"][str(x)][k]/summary["arms"][str(x)]["n"] for x in codes])
        a.bar(range(3),y,bottom=total,color=c,label=title,width=.60,linewidth=0)
        total += y
    a.set(ylim=(0,100),ylabel="Trials (%)",xticks=range(3),xticklabels=["Delay","Original","Advance"],
          title="(A) Dance2 trial outcomes")
    a.grid(axis="y",color="#E4E8EB",lw=.5)
    a.set_axisbelow(True)
    handles,labels=a.get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.53,.98),ncol=4,frameon=False,fontsize=8.6)
    metrics=[("acute_fall","Acute fall"),("full_fall","Any fall"),("terminal_rejoin","Terminal rejoin")]
    for arm,yoff in [(-40,-.10),(40,.10)]:
        for idx,(key,_) in enumerate(metrics):
            dd=summary["effects"][str(arm)][key]
            lo,hi=np.array(dd["ci95"])*100
            b.hlines(idx+yoff,lo,hi,color=METHOD_COLORS[arm],linewidth=1.15)
            b.plot(dd["mean"]*100,idx+yoff,"o" if arm==-40 else "s",color=METHOD_COLORS[arm],ms=4.2)
    b.axvline(0,color="#999999",ls="--",lw=.8)
    b.set(yticks=range(3),yticklabels=[s for _,s in metrics],xlabel="Sham-adjusted change (pp)",
          title="(B) Paired change from original")
    b.invert_yaxis()
    b.legend([Line2D([0],[0],color=BLUE,marker="o",lw=0),Line2D([0],[0],color=ORANGE,marker="s",lw=0)],
             ["Delay","Advance"],ncol=2,frameon=False,bbox_to_anchor=(.48,-.26),loc="upper center",fontsize=8)
    save(fig,"confirmation")


def sensplot(summary):
    labels={"paired_nominal":"Matched 2 ms","dt_1ms":"1 ms step","dt_0p5ms":"0.5 ms step","solver_25":"25 solver iterations",
            "pulse_80ms":"80 ms pulse","pulse_120ms":"120 ms pulse","low_friction":"Lower friction",
            "command_delay_20ms":"20 ms command delay","sensor_delay_20ms":"20 ms sensor delay"}
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.0),sharey=True)
    fig.subplots_adjust(left=.25,right=.97,bottom=.2,top=.87,wspace=.23)
    for pane,(ax,k,title) in enumerate(zip(axs,["acute_fall","full_fall"],["Acute fall","Any fall"])):
        for i,name in enumerate(labels):
            dd=summary["sensitivity"][name]["-40"][k]
            lo,hi=np.array(dd["ci95"])*100
            ax.hlines(i,lo,hi,color=BLUE,lw=1.15)
            ax.plot(dd["mean"]*100,i,"o",color=BLUE,ms=3.5)
        ax.axvline(0,color="#999999",ls=":",lw=.8)
        ax.set(title=f"({chr(65+pane)}) {title}",xlabel="Delay effect (pp)",ylim=(len(labels)-.5,-.5),
               yticks=range(len(labels)),yticklabels=labels.values())
        ax.grid(axis="y",color="#E6E6E6",lw=.45)
    save(fig,"sensitivity")


def export_explorer(rows):
    cells=defaultdict(lambda: [0,0,0,0,0])
    for r in rows:
        if int(r["direction_deg"])<0:
            continue
        k=(int(r["direction_deg"]),int(r["clock_offset_ms"]),int(r["onset_tick"]),float(r["dose_m_s"]))
        cell=cells[k]
        cell[0]+=1
        for i,metric in enumerate(("acute_fall","late_fall","stable_unrejoined","terminal_rejoin"),1):
            cell[i]+=int(val(r,metric))
    out={"times":[t*.02 for t in phase_ticks("confirmation_anchors_s")],
         "ticks":phase_ticks("confirmation_anchors_s"),"doses":CFG["dose_confirmation_m_s"],
         "cells":{"|".join(str(v) for v in key):value for key,value in cells.items()}}
    (OUT/"explorer.json").write_text(json.dumps(out,separators=(",",":"))+"\n")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    PAPER.mkdir(exist_ok=True,parents=True)
    pilot()
    heatmap(load("develop"))
    summary=json.loads((RESULTS/"summary.json").read_text())
    confirmation(summary)
    sensplot(summary)
    export_explorer(load("confirm"))
