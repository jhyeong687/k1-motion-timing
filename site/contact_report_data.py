"""Refresh the numerical macros for the follow-up experiment report."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/"results/contact"
R = "rejoin_1500"
F = "full_fall"


def signed(value):
    return f"{value:+.2f}".replace("-",r"\ensuremath{-}")


def interval(item):
    return f"[{signed(item['ci'][0])}, {signed(item['ci'][1])}]"


def run():
    d = json.loads((RESULTS/"summary.json").read_text())
    dev=d["development"]["aggregate"]
    land=d["landmark"]
    g1=d["g1-transfer"]["aggregate"]
    noise=d["sensor"]["shams"]["synthetic"]
    jitter=d["jitter"]["headroom"]
    alert=d["alert"]
    verified=d["alert-verification"]
    coupled=d["coupling"]
    main_coupling=coupled["240"]
    slow=verified["by_pulse_ms"]["240"]
    differential=slow["phase_vs"]["raw-recalibrated"]
    checked_sham=verified["shams"]["phase-temporal"]
    readiness={row["pulse_ms"]:row["detected_in_time"] for row in d["sensor"]["readiness_grid"]
               if row["dose"]==1.3 and row["noise"]=="synthetic"}
    dev_run=json.loads((RESULTS/"development-run.json").read_text())
    jit_run=json.loads((RESULTS/"jitter-run.json").read_text())
    head=lambda name:f"{jitter[name]['headroom']['pp']:.2f}"
    dev_effect=dev["effects"]["60:40"][R]
    land_effect=land["protected_vs_later_notch"][R]
    macro={
        "DevN":dev["n"],"DevEffect":signed(dev_effect["pp"]),"DevCI":interval(dev_effect),
        "DevKeep":dev["arms"]["0:0"][R],"DevFixed":dev["arms"]["60:40"][R],
        "DevKeepFall":dev["arms"]["0:0"][F],"DevFixedFall":dev["arms"]["60:40"][F],
        "DevBranches":f"{dev_run['simulated_branches']:,}",
        "HeadZero":f"{d['development']['oracle_by_time']['0']['headroom_pp']:.2f}",
        "HeadSixty":f"{d['development']['oracle_by_time']['60']['headroom_pp']:.2f}",
        "HeadLate":f"{d['development']['oracle_by_time']['120']['headroom_pp']:.2f}",
        "LandN":land["aggregate"]["n"],"LandEffect":signed(land_effect["pp"]),"LandCI":interval(land_effect),
        "LandProtected":land["aggregate"]["arms"]["protected"][R],
        "LandLater":land["aggregate"]["arms"]["later-notch"][R],
        "LandProtectedFall":land["aggregate"]["arms"]["protected"][F],
        "LandLaterFall":land["aggregate"]["arms"]["later-notch"][F],
        "LandContactProtected":land["touchdown_by_320"]["protected"],"LandContactLater":land["touchdown_by_320"]["later-notch"],
        "JitterN":d["jitter"]["n"],"NominalHead":head("nominal_60"),"ClockHead":head("clock_jitter"),
        "PhysicsHead":head("physics"),"JointHead":head("joint"),"JointCI":interval(jitter["joint"]["headroom"]),
        "JitterBranches":f"{jit_run['branches']:,}",
        "GOneN":g1["n"],"GOneKeep":g1["arms"]["0:0"][R],"GOneFixed":g1["arms"]["60:40"][R],
        "GOneKeepFall":g1["arms"]["0:0"][F],"GOneFixedFall":g1["arms"]["60:40"][F],
        "SensorShams":noise["alarms"],"SensorN":noise["n"],"SensorUpper":f"{noise['upper95']*100.:.2f}",
        "FastDetect":readiness[100],"SlowDetect":readiness[220],
        "AlertN":alert["pushes"],"AlertOld":alert["timely"]["old"],"AlertNew":alert["timely"]["phase-temporal"],
        "CoupN":coupled["all"]["n"],"CoupSlowN":main_coupling["n"],
        "CoupSlowPhase":main_coupling["counts"]["phase-temporal"][R],
        "CoupSlowRaw":main_coupling["counts"]["raw-recalibrated"][R],
        "CoupSlowDiff":signed(main_coupling["phase_vs"]["raw-recalibrated"][R]["pp"]),
        "CoupSlowCI":interval(main_coupling["phase_vs"]["raw-recalibrated"][R]),
        "CoupAllDiff":signed(coupled["all"]["phase_vs"]["keep"][R]["pp"]),
        "CoupAllCI":interval(coupled["all"]["phase_vs"]["keep"][R]),
        "ConfirmGain":signed(differential["pp"]),"ConfirmCI":interval(differential),
        "ConfirmRaw":slow["counts"]["raw-recalibrated"],"ConfirmPool":slow["counts"]["pooled-temporal"],
        "ConfirmPhase":slow["counts"]["phase-temporal"],"ConfirmSlowN":slow["n"],
        "ConfirmSham":checked_sham["alarms"],"ConfirmShamN":checked_sham["n"],
        "ConfirmUpper":f"{100*checked_sham['upper95']:.2f}",
        "AlertOldSham":alert["shams"]["old"]["alarms"],"AlertNewSham":alert["shams"]["phase-temporal"]["alarms"],
    }
    path=ROOT/"paper/contact-results.tex"
    path.write_text("\n".join("\\newcommand{\\"+name+"}{"+str(value)+"}" for name,value in macro.items())+"\n")


if __name__=="__main__":
    run()
