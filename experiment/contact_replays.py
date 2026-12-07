"""Render representative paired cases and verify the recorded endpoints."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from adaptive_control import TimingRunner
from contact_analysis import read
from contact_study import replay, OUT, write_json
from replays import W,H,FPS,ASSETS,frames
from run import CFG,DEFAULT_ASSETS,RESULTS
from sim import Variant


def select(rows, improved):
    want=bool(improved)
    filtered=[row for row in rows if row["direction"]>=0 and row["context"]=="land"
              and row["outcomes"]["60:40"]["rejoin_1500"]==want
              and row["outcomes"]["0:0"]["rejoin_1500"]!=want]
    def rank(r):
        baseline,arm=(r["outcomes"][k] for k in ("0:0","60:40"))
        full_contrast=(baseline["terminal_rejoin"]!=arm["terminal_rejoin"] and
                       baseline["full_fall"]!=arm["full_fall"])
        t=baseline["first_fall_s"] if want else arm["first_fall_s"]
        return (full_contrast, t is not None and t <=1.5, -(t or 10), -r["scene"], -r["tick"])
    return max(filtered,key=rank)


def make(row,name,assets):
    detector=json.loads((RESULTS/"adaptive"/"detector.json").read_text())["detector"]
    runner=TimingRunner(CFG,row["clip"],assets,Variant(),row["friction"],row["roll"],row["pitch"])
    nominal=runner.nominal()
    tick=row["tick"]
    theta=math.degrees(nominal.states[tick].force_angle)+row["direction"]
    traces,render_rows=[],[]
    labels=("Original motion clock","Advance by 40 ms at +60 ms")
    for decision,offset in ((0,0),(60,40)):
        arm=f"{decision}:{offset}"
        output,trace=replay(runner,nominal,tick,row["direction"],row["dose"],decision,offset,
                            detector,row["context"],trace=True)
        for key,value in row["outcomes"][arm].items():
            assert output[key]==value,(name,arm,key,output[key],value)
        traces.append(trace)
        render_rows.append(dict(output,world_direction_deg=theta,
                                full_fall=str(output["full_fall"]),acute_fall=str(output["acute_fall"]),
                                terminal_rejoin=str(output["terminal_rejoin"])))
    for a,b in zip(traces[0][:5],traces[1][:5]):
        np.testing.assert_array_equal(a[8],b[8])
    command=["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}",
             "-r",str(FPS),"-i","-","-an","-c:v","libx264","-preset","fast","-crf","19",
             "-pix_fmt","yuv420p","-movflags","+faststart",str(ASSETS/(name+".mp4"))]
    heading=f"{row['clip'].capitalize()} / Paired touchdown trial"
    subtitle=(f"Push at {row['onset_s']:.2f} s | {row['dose']:.2f} m/s  |  Decision at +60 ms")
    current=0
    falls=[r["first_fall_s"] for r in render_rows if r["first_fall_s"] is not None]
    poster=min(1.35,(min(falls)+.25) if falls else .7)
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
        try:
            for i,image in enumerate(frames(runner,traces,render_rows,labels,heading,subtitle)):
                process.stdin.write(image.tobytes())
                if current==0 and i/FPS>=poster:
                    image.save(ASSETS/(name+"-poster.jpg"),quality=88,optimize=True)
                    current=i
        finally:
            process.stdin.close()
        if process.wait()!=0:
            raise RuntimeError(f"ffmpeg failed: {name}")
    return {k:v for k,v in row.items() if k!="features"}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,default=DEFAULT_ASSETS)
    args=parser.parse_args()
    rows=read("development")
    outputs={}
    for flag,name in ((True,"contact-timing-saved"),(False,"contact-timing-lost")):
        outputs[name]=make(select(rows,flag),name,args.assets)
        print(f"Rendered {name}",flush=True)
    write_json(OUT/"replays.json",outputs)
