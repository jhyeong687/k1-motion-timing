"""Publication figures for timing, contact intervention and transfer."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from contact_checks import displacement
from contact_study import OUT, RESULTS

ROOT = RESULTS.parent
IMAGES = ROOT/"docs/assets"
PAPER = ROOT/"paper/figures"
SUMMARY = json.loads((OUT/"summary.json").read_text())
BLUE, LT, DARK, RED, GRAY = "#306986","#8FAEBE","#132A3A","#AA5848","#536D7D"
R = "rejoin_1500"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.0,
                     "axes.labelcolor":DARK,"axes.titlecolor":DARK,"text.color":DARK,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#A3B3BD","ytick.color":DARK,"xtick.color":GRAY,
                     "legend.fontsize":8.0,"figure.facecolor":"white","pdf.fonttype":42})


def title(ax,text):
    ax.set_title(text,loc="left",fontweight="bold",pad=11)


def output(fig,name):
    for path in (IMAGES/(name+".png"),PAPER/(name+".pdf")):
        fig.savefig(path,dpi=180,facecolor="white",bbox_inches="tight",pad_inches=.14)
    plt.close(fig)


def atlas():
    dev=SUMMARY["development"]
    atlas=dev["aggregate"]["effects"]
    g1=SUMMARY["g1-transfer"]
    fig,(a,b)=plt.subplots(1,2,figsize=(10.4,3.05),gridspec_kw={"width_ratios":[1,1.04]})
    fig.subplots_adjust(wspace=.43,bottom=.23,top=.85,left=.08,right=.97)
    for i,offset in enumerate((-40,-20,20,40)):
        sh=np.array([0,60,120]) + (i-1.5)*4.
        entries=[atlas[f"{lag}:{offset}"][R] for lag in (0,60,120)]
        vals=[v["pp"] for v in entries]
        err=np.array([[v["pp"]-v["ci"][0],v["ci"][1]-v["pp"]] for v in entries]).T
        a.errorbar(sh,vals,yerr=err,fmt=("o","s","D","^")[i],lw=1.0,ms=4.8,capsize=1.8,
                   color=(RED,"#B98477",LT,BLUE)[i],label=f"{offset:+d} ms",zorder=4)
    a.axhline(0,color=GRAY,lw=.8)
    a.set_xticks([0,60,120])
    a.set_xlim(-17,137)
    a.set_xlabel("Scheduled decision latency (ms)")
    a.set_ylabel("1.50 s rejoin change (pp)")
    a.grid(axis="y",color="#DBE4E9",lw=.5)
    a.legend(loc="upper center", bbox_to_anchor=(.51,-.30),ncol=4,frameon=False,
             handletextpad=.35,columnspacing=1.15)
    title(a,"A   K1 timing atlas")
    labels={"high5":"High five","jumpjack":"Jumping jack","library-2":"Mocap #2",
            "library-4":"Mocap #4","library-7":"Mocap #7","wave":"Wave"}
    series=list(g1["by_clip"].items())+[("all",g1["aggregate"])]
    for i,(clip,subgroup) in enumerate(series):
        entry=subgroup["effects"]["60:40"][R]
        v=entry["pp"]
        b.errorbar(v,i,xerr=[[v-entry["ci"][0]],[entry["ci"][1]-v]],fmt="o",ms=5.5 if clip=="all" else 4.5,
                   color=DARK if clip=="all" else BLUE,capsize=2,lw=1.)
    b.axvline(0,color=GRAY,lw=.8)
    b.grid(axis="x",color="#DBE4E9",lw=.5)
    b.set_yticks(range(len(series)),[labels.get(clip,"All (pooled)") for clip,_ in series])
    b.set_ylim(len(series)-.45,-.55)
    b.set_xlabel("+40 ms advance − keep (pp)")
    title(b,"B   Fixed-rule transfer to G1")
    output(fig,"contact-atlas")


def landmark():
    fig,(a,b)=plt.subplots(1,2,figsize=(10.4,3.03),gridspec_kw={"width_ratios":[1.07,1]})
    fig.subplots_adjust(wspace=.46,bottom=.22,top=.84,left=.085,right=.97)
    time=np.linspace(0,.60,240)
    for profile,name,c,pattern in [("full","Full advance",LT,":"),
                                  ("protected","Landmark protected",DARK,"-"),
                                  ("later-notch","Later notch",BLUE,"--")]:
        magnitude=[1000*displacement(x,.04,profile)[0] for x in time]
        a.plot(time*1000,magnitude,label=name,color=c,ls=pattern,lw=1.8)
    a.axvline(200,color=RED,lw=.8)
    a.text(208,5,"Nominal touchdown",color=RED,fontsize=8)
    a.set_ylabel("Reference advance (ms)")
    a.set_xlabel("Time from decision (ms)")
    a.legend(loc="upper center",bbox_to_anchor=(.52,-.30),ncol=3,frameon=False,
             columnspacing=1.1,handlelength=1.55)
    a.set_ylim(-2,49)
    a.set_xlim(0,600)
    title(a,"A   Matched clock profiles")
    result=SUMMARY["landmark"]
    metrics=[("Touchdown by +320 ms",result["contact_difference"]),
             ("Rejoin at +1.50 s",result["protected_vs_later_notch"][R]),
             ("Terminal rejoin",result["protected_vs_later_notch"]["terminal_rejoin"]),
             ("Full-clip fall",result["protected_vs_later_notch"]["full_fall"])]
    b.axvline(0,color=GRAY,lw=.8)
    for i,(_,effect) in enumerate(metrics):
        mean=effect["pp"]
        b.errorbar(mean,i,xerr=[[mean-effect["ci"][0]],[effect["ci"][1]-mean]],
                   fmt="o",color=BLUE,lw=1.15,ms=5.,capsize=2)
    b.set_yticks(range(len(metrics)),[name for name,_ in metrics])
    b.invert_yaxis()
    b.set_xlabel("Protected − later notch (pp)")
    b.grid(axis="x",color="#DBE4E9",lw=.55)
    title(b,"B   Contact and outcome effects")
    output(fig,"contact-landmark")


def robustness():
    jitter=SUMMARY["jitter"]["headroom"]
    sensor=SUMMARY["sensor"]
    fig,(a,b)=plt.subplots(1,2,figsize=(10.4,3.05),gridspec_kw={"width_ratios":[1.,1.10]})
    fig.subplots_adjust(wspace=.48,bottom=.23,top=.85,left=.13,right=.97)
    quant=[("Nominal 60 ms","nominal_60"),("±20 ms jitter","clock_jitter"),
           ("Four physics settings","physics"),("Jitter and physics","joint")]
    nums=[jitter[key]["headroom"] for _,key in quant]
    a.barh(range(4),[n["pp"] for n in nums],height=.4,color=[BLUE,BLUE,LT,DARK])
    for i,n in enumerate(nums):
        a.errorbar(n["pp"],i,xerr=[[n["pp"]-n["ci"][0]],[n["ci"][1]-n["pp"]]],
                   color=DARK,linewidth=1.0,capsize=2)
    a.axvline(4.,color=RED,lw=.8,ls="--",label="4 pp progression target")
    a.set_yticks(range(4),[name for name,_ in quant])
    a.invert_yaxis()
    a.set_xlabel("Robust hindsight headroom (pp)")
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.25),frameon=False)
    title(a,"A   Stable improvement opportunity")
    cells=[]
    for noise,pulse in [("ideal",100),("ideal",220),("synthetic",100),("synthetic",220)]:
        counts=[r for r in sensor["readiness_grid"] if r["noise"]==noise and r["pulse_ms"]==pulse]
        cells.append([r["detected_in_time"] for r in counts])
    arr=np.asarray(cells)
    colors=LinearSegmentedColormap.from_list("w",["#F4F7F9","#9CBED0","#275C79"])
    b.imshow(arr,vmin=0,vmax=60,aspect="auto",cmap=colors)
    for (i,j),n in np.ndenumerate(arr):
        b.text(j,i,f"{n}/60",ha="center",va="center",fontsize=8.8,color="white" if n>=45 else DARK)
    b.set_xticks(range(4),["0.30","0.60","0.90","1.30"])
    b.set_yticks(range(4),["Ideal / 100 ms","Ideal / 220 ms","Noise / 100 ms","Noise / 220 ms"])
    b.set_xlabel("Mass-normalized impulse (m/s)")
    title(b,"B   Detected within 120 ms")
    output(fig,"contact-robustness")


def acquisition():
    verification=SUMMARY["alert-verification"]
    fig,(a,b)=plt.subplots(1,2,figsize=(10.4,3.05),gridspec_kw={"width_ratios":[1.10,1.]})
    fig.subplots_adjust(wspace=.46,bottom=.21,top=.85,left=.10,right=.97)
    methods=[("raw-recalibrated","Raw, recalibrated",LT),("pooled-temporal","Pooled temporal","#7291A1"),
             ("phase-temporal","Phase-normalized temporal",BLUE)]
    for group,width in enumerate(("120","240")):
        item=verification["by_pulse_ms"][width]
        for index,(key,label,color) in enumerate(methods):
            x=group+(index-1)*.23
            value=item["counts"][key]
            height=100*value/item["n"]
            a.bar(x,height,width=.205,color=color,label=label if group==0 else None,zorder=2)
            a.text(x,height+1.5,str(value),ha="center",fontsize=8)
    a.set_ylim(0,89)
    a.set_ylabel("Detected within 120 ms (%)")
    a.set_xticks([0,1],["120 ms pulse","240 ms pulse"])
    a.grid(axis="y",color="#DBE4E9",lw=.5,zorder=0)
    a.legend(loc="upper center",bbox_to_anchor=(.49,-.26),ncol=2,frameon=False)
    title(a,"A   Independent detector test")
    for row,(key,label,color) in enumerate(methods):
        item=verification["shams"][key]
        observed=item["alarms"]/item["n"]*100
        upper=item["upper95"]*100
        b.plot([observed,upper],[row,row],color=color,lw=2.4)
        b.plot([observed],[row],"o",color=color,ms=5.5)
        b.text(upper+.16,row,f"{item['alarms']}/{item['n']}",ha="left",va="center",fontsize=8.8)
    b.axvline(5,color=RED,lw=.95,ls="--")
    b.set_yticks(range(3),[x[1] for x in methods])
    b.set_xlim(-.1,6.)
    b.set_ylim(2.55,-.55)
    b.set_xlabel("Sham alarms (%) and upper 95% limits")
    b.grid(axis="x",color="#DBE4E9",lw=.5)
    title(b,"B   False alarms on clean motion")
    output(fig,"contact-detector")


def detection_and_recovery():
    slow = SUMMARY["alert-verification"]["by_pulse_ms"]["240"]
    clock = SUMMARY["coupling"]["240"]["phase_vs"]["raw-recalibrated"][R]
    attitude = SUMMARY["attitude-alert"]["attitude_only_vs_advance_by_pulse"]["240"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 2.75),
                              gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(left=.085, right=.96, top=.81, bottom=.24, wspace=.47)
    scores = ("raw-recalibrated", "pooled-temporal", "phase-temporal")
    counts = [slow["counts"][score] for score in scores]
    a.bar(range(3), counts, width=.54, color=["#B6C6CF", "#7997A9", BLUE], zorder=3)
    for index, count in enumerate(counts):
        a.text(index, count + 7, str(count), va="bottom", ha="center", fontweight="bold")
    a.set_xticks(range(3), ["Raw\nrecalibrated", "Pooled\ntemporal", "Phase-normalized\ntemporal"])
    a.set_ylim(0, 300)
    a.set_yticks([0, 100, 200, 300])
    a.set_ylabel(f"Timely alarms (of {slow['n']})")
    a.grid(axis="y", color="#DBE4E9", lw=.6)
    title(a, "A   Detection within 120 ms")

    points = [("Change detector\nSame +40 ms action", clock, GRAY, "o"),
              ("Change action\nSame phase detector", attitude[R], BLUE, "s")]
    b.axvline(0, color=GRAY, lw=.8, ls="--")
    for index, (label, item, color, marker) in enumerate(points):
        value = item["pp"]
        low, high = item["ci"]
        b.errorbar(value, index, xerr=[[value-low], [high-value]], fmt=marker,
                   color=color, ms=5.5, lw=1.4, capsize=2.5, zorder=3)
        b.text(value, index-.22, f"{value:+.2f}", ha="center", va="center", color=color)
    b.set_yticks(range(2), [name for name, *_ in points])
    b.set_ylim(1.5, -.5)
    b.set_xlim(-4, 6)
    b.set_xticks([-4, -2, 0, 2, 4, 6])
    b.set_xlabel("1.50 s rejoin change (pp)")
    b.grid(axis="x", color="#DBE4E9", lw=.6)
    title(b, "B   Recovery in matched rollouts")
    output(fig, "contact-summary")


def attitude_check():
    check=SUMMARY["attitude-verification"]
    conditions=(("Nominal","nominal"),("20 ms extra delay","jitter-20"),("120 ms pulse","long-pulse"))
    baselines=(("Reference unchanged","keep",BLUE),("Fixed 40 ms advance","fixed-advance",RED))
    fig,(a,b)=plt.subplots(1,2,figsize=(10.4,2.83))
    fig.subplots_adjust(wspace=.41,bottom=.26,top=.82,left=.16,right=.96)
    for axis,metric in ((a,R),(b,"full_fall")):
        for i,(_,variant) in enumerate(conditions):
            for j,(label,baseline,color) in enumerate(baselines):
                e=check["variants"][variant]["paired"][baseline][metric]
                mean=e["pp"]
                y=i+.13*(2*j-1)
                axis.errorbar(mean,y,xerr=[[mean-e["ci"][0]],[e["ci"][1]-mean]],fmt="o",ms=4.7,
                              color=color,lw=1.1,capsize=2,label=label if i==0 and axis==a else None)
                if axis==b:
                    axis.plot(e["one_sided_upper95"],y,"|",ms=5.5,color=color,mew=1.4)
        axis.set_yticks(range(len(conditions)),[label for label,_ in conditions])
        axis.set_ylim(len(conditions)-.62,-.38)
        axis.axvline(0,color=GRAY,lw=.8)
        axis.grid(axis="x",color="#DBE4E9",lw=.55)
    b.axvline(check["thresholds"]["one_sided_full_fall_increase_max_pp"],color=GRAY,lw=.8,ls="--")
    title(a,"A   Rejoin by 1.50 s")
    title(b,"B   Falls through clip end")
    a.set_xlabel("Combined control minus comparator (pp)")
    b.set_xlabel("Combined control minus comparator (pp)")
    fig.legend(loc="lower center",bbox_to_anchor=(.54,-.01),ncol=2,frameon=False)
    output(fig,"contact-attitude-verification")


def attitude_after_alarm():
    data=SUMMARY["attitude-alert"]
    subset=data["primary"]
    groups=[("Reference unchanged","keep"), ("Phase detector + advance","phase-temporal-advance"),
            ("Raw detector + combined","raw-recalibrated-combined"),
            ("Phase detector + attitude","phase-temporal-attitude"),
            ("Phase detector + combined","phase-temporal-combined")]
    fig,(a,b)=plt.subplots(1,2,figsize=(10.4,3.03),gridspec_kw={"width_ratios":[1.05,1.0]})
    fig.subplots_adjust(left=.25,right=.96,bottom=.19,top=.84,wspace=.75)
    for i,(label,arm) in enumerate(groups):
        count=subset["counts"][arm][R]
        percent=100*count/subset["n"]
        color=BLUE if i==len(groups)-1 else LT
        a.barh(i,percent,color=color,height=.56)
        a.text(percent+1.0,i,f"{count}/{subset['n']}",ha="left",va="center",fontsize=8.1)
    a.set_yticks(range(len(groups)),[label for label,_ in groups])
    a.set_ylim(len(groups)-.48,-.54)
    a.set_xlim(0,100)
    a.set_xlabel("Rejoin by 1.50 s (%)")
    for i,(label,arm) in enumerate(groups[:-1]):
        e=subset["paired"][arm][R]
        x=e["pp"]
        b.errorbar(x,i,xerr=[[x-e["ci"][0]],[e["ci"][1]-x]],fmt="o",ms=4.6,color=BLUE,lw=1.1,capsize=2)
    b.axvline(0,color=GRAY,lw=.8)
    b.set_yticks(range(len(groups)-1),[label for label,_ in groups[:-1]])
    b.set_ylim(len(groups)-1.5,-.54)
    b.set_xlabel("Phase detector + combined minus comparator (pp)")
    b.grid(axis="x",color="#DBE4E9",lw=.55)
    title(a,"A   Closed-loop rejoin on long pulses")
    title(b,"B   Paired 95% intervals")
    output(fig,"contact-attitude-alert")


def shadow_comparison():
    study=SUMMARY["shadow"]
    controls=(("keep","Keep"),("advance","Advance"),("delay","Delay"),
              ("attitude","Attitude"),("combined","Both"),("worst-320","Shadow"))
    fig,(a,b)=plt.subplots(1,2,figsize=(10.4,3.01),gridspec_kw={"width_ratios":[1.,1.12]})
    fig.subplots_adjust(wspace=.42,bottom=.24,top=.84,left=.10,right=.97)
    for mode,label,color,delta in (("single","One model",LT,-7),("worst","Two models, worst case",BLUE,7)):
        for i,horizon in enumerate((160,320,480)):
            item=study["behavior"][f"{mode}-{horizon}"]["vs_keep"][R]
            x=horizon+delta
            mean=item["pp"]
            a.errorbar(x,mean,yerr=[[mean-item["ci"][0]],[item["ci"][1]-mean]],fmt="o",
                       color=color,ms=4.8,lw=1.15,capsize=2,label=label if i==0 else None)
    a.axhline(0,color=GRAY,lw=.8)
    a.set_xticks([160,320,480])
    a.set_xlabel("Forecast horizon (ms)")
    a.set_ylabel("1.50 s rejoin change vs. keep (pp)")
    a.grid(axis="y",color="#DBE4E9",lw=.55)
    a.legend(loc="upper center",bbox_to_anchor=(.5,-.27),frameon=False,ncol=2)
    counts=study["primary"]["counts"]
    n=study["primary"]["n"]
    for i,(key,label) in enumerate(controls):
        face=BLUE if key=="worst-320" else LT
        b.bar(i-.17,100*counts[key][R]/n,.31,color=face,edgecolor=BLUE,linewidth=.5,
              label="Rejoin at 1.50 s" if i==0 else None)
        b.bar(i+.17,100*counts[key]["full_fall"]/n,.31,color=RED if key=="worst-320" else "#D1AA9E",
              edgecolor=RED,linewidth=.5,label="Full-clip fall" if i==0 else None)
    b.set_xticks(range(len(controls)),[name for _,name in controls])
    b.set_ylabel("Assigned scenarios (%)")
    b.grid(axis="y",color="#DBE4E9",lw=.55)
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.27),frameon=False,ncol=2)
    title(a,"A   Shadow prediction and horizon")
    title(b,"B   Primary 320 ms shadow and fixed arms")
    output(fig,"contact-shadow")


if __name__=="__main__":
    atlas()
    landmark()
    if {"jitter","sensor"}<=SUMMARY.keys():
        robustness()
    if "alert-verification" in SUMMARY:
        acquisition()
    if "attitude-verification" in SUMMARY:
        attitude_check()
    if "attitude-alert" in SUMMARY:
        attitude_after_alarm()
        if "attitude_only_vs_advance_by_pulse" in SUMMARY["attitude-alert"]:
            detection_and_recovery()
    if "shadow" in SUMMARY:
        shadow_comparison()
