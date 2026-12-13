"""Replay the existing Dance2 holdout trial for the two-second cover clip."""
import json
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiment"))
from replays import ASSETS, CFG, DEFAULT_ASSETS, Runner, render_pose
from sim import Variant


def main():
    row = json.loads((ROOT / "results/demo.json").read_text())["holdout"][1]
    runner = Runner(CFG, row["clip"], DEFAULT_ASSETS, Variant(),
                    float(row["scene_friction"]), float(row["initial_roll_deg"]), float(row["initial_pitch_deg"]))
    tick = int(row["onset_tick"])
    snaps, _ = runner.checkpoints([tick])
    direction = float(row["world_direction_deg"])
    metrics, trace = runner.trial(snaps[tick], tick, float(row["force_n"]), direction,
                                  int(row["clock_offset_ms"]), trace=True)
    expected = json.loads((ASSETS / "replays.json").read_text())["cases"]["holdout"]
    assert np.isclose(metrics["first_fall_s"], expected["branches"][1]["fall"])
    np.testing.assert_allclose([p[1] for p in trace], expected["height"][1], atol=5.1e-5)
    width, height = 1280, 760
    model = runner.sim.model
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth, camera.elevation = 128, -6
    target = ASSETS / "dance2-holdout.mp4"
    temp = target.with_suffix(".tmp.mp4")
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", "50", "-i", "-", "-an", "-c:v", "libx264",
               "-crf", "17", "-g", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)]
    with mj.Renderer(model, height=height, width=width) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
        with enc.stdin:
            for i, sample in enumerate(trace[:101]):
                # Follow the pelvis, then lower the camera to keep the fallen robot in view.
                drop = np.clip((.55 - sample[1]) / .42, 0, 1)
                camera.distance = 2.29 + .10 * drop
                camera.lookat[:] = [*sample[8][:2], .54 - .30 * drop]
                frame = render_pose(runner, sample, renderer, camera, options, np.deg2rad(direction))
                if i == 22:
                    frame.save(ASSETS / "dance2-cover.jpg", quality=93, optimize=True)
                enc.stdin.write(frame.tobytes())
        if enc.wait():
            raise RuntimeError("Could not encode the cover")
    temp.replace(target)


if __name__ == "__main__":
    main()
