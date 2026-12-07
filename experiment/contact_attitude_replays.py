"""Regenerate two contrasting nominal holdout clips from matched initial states."""
import argparse
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import ImageDraw

from contact_analysis import read
from contact_attitude import AttitudeRunner, run_trial
from contact_attitude_verify import P, VARIANTS
from contact_study import DT, OUT, write_json
from replays import ASSETS, BACK, FALL, FPS, H, INK, MUTED, PANEL_W, REJOIN, W, font, frames
from run import CFG, DEFAULT_ASSETS, scenes


def select(rows, favorable):
    arms = ("fixed-advance", "combined")
    candidates = [r for r in rows if (r["outcomes"][arms[0]]["rejoin_1500"] != favorable and
                                      r["outcomes"][arms[1]]["rejoin_1500"] == favorable)]

    def rank(row):
        base, change = (row["outcomes"][a] for a in arms)
        visually_different = base["full_fall"] != change["full_fall"]
        primary_fall = (base if favorable else change)["first_fall_s"]
        return (not visually_different, primary_fall is None or primary_fall > 1.5,
                row["clip"], row["scene"], row["tick"], row["direction"], row["dose"])

    return min(candidates, key=rank)


def annotated_frame(image, time_s, horizon, labels):
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 464, W, H), fill=BACK)
    for i, recovered in enumerate(labels):
        x = 24 + 588 * i
        color = REJOIN if recovered else FALL
        if time_s < 1.5:
            draw.text((x, 469), "Evaluating 1.50 s rejoin", font=font(16), fill=MUTED)
        else:
            draw.text((x, 469), "Rejoined by 1.50 s" if recovered else "No rejoin by 1.50 s",
                      font=font(16, True), fill=color)
        span = PANEL_W - 12
        draw.line((x, 500, x + span, 500), fill="#4e687d", width=2)
        draw.line((x, 500, x + round(span * min(time_s / horizon, 1)), 500), fill=INK, width=3)
        cut = x + round(span * 1.5 / horizon)
        draw.line((cut, 494, cut, 506), fill=REJOIN, width=2)
        draw.text((cut, 510), "1.50 s score", anchor="mt", font=font(12), fill=MUTED)
    return image


def make(row, target, assets):
    _, mu, roll, pitch = scenes(P["seed"], P["n_scenes"])[row["scene"]]
    variant, wait = VARIANTS[row["variant"]]
    runner = AttitudeRunner(CFG, row["clip"], assets, variant, mu, roll, pitch)
    nominal = runner.nominal()
    tick = row["tick"]
    direction = math.degrees(nominal.states[tick].force_angle) + row["direction"]
    mass = float(runner.sim.model.body_subtreemass[0])
    force = mass * row["dose"] / variant.pulse_s
    traces, descriptions, dispositions = [], [], []
    names = ("fixed-advance", "combined")
    for arm, tilt in zip(names, (0, 4)):
        assert run_trial(runner, nominal, tick, force, direction, tick + wait, 40, tilt) == row["outcomes"][arm]
        metrics, _, _, trace, _ = runner.rollout(nominal, tick, force, direction,
                                                 decision=tick + wait, offset=40, trace=True)
        traces.append(trace)
        dispositions.append(row["outcomes"][arm]["rejoin_1500"])
        descriptions.append(dict(metrics, world_direction_deg=direction, full_fall=str(metrics["full_fall"]),
                                 acute_fall=str(metrics["acute_fall"]), terminal_rejoin=str(metrics["terminal_rejoin"])))
    for baseline, candidate in zip(traces[0][:wait + 2], traces[1][:wait + 2]):
        np.testing.assert_array_equal(baseline[8], candidate[8])
    horizon = traces[0][-1][0]
    destination = ASSETS / (target + ".mp4")
    temporary = destination.with_suffix(".tmp.mp4")
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    labels = ("40 ms advance", "40 ms advance + 4 deg attitude")
    heading = f"{row['clip'].capitalize()} / Independent verification"
    subtitle = f"Scene {row['scene']} | onset {tick * DT:.2f} s | {row['dose']:.2f} m/s | same push and start state"
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for frame, image in enumerate(frames(runner, traces, descriptions, labels, heading, subtitle)):
                rendered = annotated_frame(image, min(frame / FPS, horizon), horizon, dispositions)
                if frame == round(1.56 * FPS):
                    rendered.save(ASSETS / (target + "-poster.jpg"), quality=88, optimize=True)
                encoder.stdin.write(rendered.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f"Replay encoding failed for {target}")
    temporary.replace(destination)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    args = parser.parse_args()
    rows = [row for row in read("attitude-verification") if row["variant"] == "nominal"]
    cases = {}
    for favorable, label in ((True, "contact-attitude-rejoined"), (False, "contact-attitude-missed")):
        cases[label] = make(select(rows, favorable), label, args.assets)
        print(f"Verified and rendered {label}", flush=True)
    write_json(OUT / "attitude-replays.json", cases)
