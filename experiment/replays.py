"""Render and verify two matched Dance2 examples directly from pinned assets."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
import subprocess

import matplotlib
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze import load, pairing
from run import CFG, DEFAULT_ASSETS, RESULTS, group_spec, load_frozen
from sim import Runner

ASSETS = RESULTS.parent / 'docs' / 'assets'
PANEL_W, PANEL_H, FPS = 576, 372, 25
W, H = 1200, 540
INK, MUTED, BACK = '#182631', '#4a5c68', '#f6f8f9'
PUSH, FALL, REJOIN = '#ad5020', '#9b302d', '#1a6557'


@lru_cache
def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    path = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf' / name
    return ImageFont.truetype(str(path), size)


def render_pose(runner, trace, renderer, camera, options, world):
    sim = runner.sim
    sim.data.qpos[:] = trace[8]
    sim.data.qvel[:] = trace[9]
    mj.mj_forward(sim.model, sim.data)
    renderer.update_scene(sim.data, camera, options)
    if trace[6]:
        scene = renderer.scene
        arrow = scene.geoms[scene.ngeom]
        base = sim.data.xpos[sim.torso].copy() + [0, 0, .05]
        direction = np.array([np.cos(world), np.sin(world), 0])
        mj.mjv_initGeom(arrow, mj.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                        np.eye(3).ravel(), np.array([.95, .43, .14, 1], dtype=np.float32))
        mj.mjv_connector(arrow, mj.mjtGeom.mjGEOM_ARROW, .033, base-.41*direction, base)
        scene.ngeom += 1
    return Image.fromarray(renderer.render())


def clock_text(draw, x, elapsed, horizon):
    x0, x1, y = x + 6, x + PANEL_W - 6, 501
    def coord(time_s):
        return round(x0+(x1-x0)*min(time_s/horizon, 1))
    draw.line((x0, y, x1, y), fill='#a3b2b9', width=2)
    draw.line((x0, y, coord(elapsed), y), fill=INK, width=3)
    early = coord(CFG['acute_horizon_s'])
    draw.line((early, y-6, early, y+6), fill=FALL, width=2)
    draw.text((early, y+9), '1.20 s cutoff', anchor='mt', font=font(13), fill=MUTED)


def frames(runner, traces, rows, subtitle):
    sim = runner.sim
    sim.model.vis.global_.offwidth = PANEL_W
    sim.model.vis.global_.offheight = PANEL_H
    opts = mj.MjvOption()
    opts.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 131
    camera.elevation = -13
    camera.distance = 3.04
    camera.lookat[:] = [*traces[0][0][8][:2], .54]
    horizon = traces[0][-1][0]
    direction = np.deg2rad(float(rows[0]['world_direction_deg']))
    count = len(traces[0])
    with mj.Renderer(sim.model, height=PANEL_H, width=PANEL_W) as renderer:
        for frame in range(0, count + 1, 2):
            i = min(frame, count-1)
            elapsed = traces[0][i][0]
            canvas = Image.new('RGB', (W, H), BACK)
            draw = ImageDraw.Draw(canvas)
            draw.text((18, 10), 'Dance2 / Matched push replay', font=font(27, True), fill=INK)
            draw.text((19, 45), subtitle, font=font(16), fill=MUTED)
            draw.text((1182, 21), f'+{elapsed:.2f} s', anchor='rt', font=font(22, True), fill=INK)
            for index, (title, trace, row) in enumerate(zip(('Original clock', '40 ms delay'), traces, rows)):
                x = 18 + 588*index
                sample = trace[i]
                canvas.paste(render_pose(runner, sample, renderer, camera, opts, direction), (x, 85))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((x, 85, x + PANEL_W - 1, 118), fill=BACK)
                draw.text((x + 8, 90), title, font=font(19, True), fill=INK)
                event, color = 'Tracking', MUTED
                if float(row['pulse_s']) > elapsed:
                    event, color = 'Push on', PUSH
                if sample[7]:
                    outcome = 'Acute fall' if row['acute_fall']=='True' else 'Late fall'
                    event, color = f"{outcome} at +{float(row['first_fall_s']):.3f} s", FALL
                if i == count - 1 and row['terminal_rejoin']=='True':
                    event, color = 'Terminal rejoin at clip end', REJOIN
                draw.text((x+6, 468), event, font=font(17, True), fill=color)
                clock_text(draw, x, elapsed, horizon)
            yield canvas
        # Hold the terminal poses and recorded outcomes for readability.
        for _ in range(FPS):
            yield canvas


def replay(runner, snap, tick, rows, name, subtitle):
    traces = []
    for row in rows:
        metrics, trace = runner.trial(snap, tick, float(row['force_n']),
                                      float(row['world_direction_deg']),
                                      int(row['clock_offset_ms']), trace=True)
        for key, value in metrics.items():
            expected = row[key]
            if isinstance(value, bool) or value is None:
                assert (str(value) if value is not None else '') == expected, key
            else:
                assert np.isclose(value, float(expected), rtol=1e-10, atol=1e-10), key
        traces.append(trace)
    destination = ASSETS / f'{name}.mp4'
    temporary = destination.with_suffix('.tmp.mp4')
    command = ['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
               '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast',
               '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for index, image in enumerate(frames(runner, traces, rows, subtitle)):
                if index == 0:
                    image.save(ASSETS / f'{name}-poster.jpg', quality=91)
                encoder.stdin.write(image.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f'ffmpeg failed for {name}')
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=DEFAULT_ASSETS)
    args = parser.parse_args()
    lock = load_frozen(args.assets)
    clip, scenes, _, _, _, variants = group_spec('confirm', lock['confirmation_scenes'])
    i, friction, roll, pitch = scenes[0]
    runner = Runner(CFG, clip, args.assets, variants[0], friction, roll, pitch)
    tick, direction = 82, 90
    snaps, _ = runner.checkpoints([tick])
    data = pairing(load('confirm'))
    cases = {}
    for name, impulse, outcomes in [('holdout', 1.7, ('acute_fall', 'late_fall')),
                                    ('rejoin', 1.5, ('acute_fall', 'terminal_rejoin'))]:
        rows = [data[(i, tick, direction, impulse, a)] for a in (0, -40)]
        assert all(row[outcome]=='True' for row,outcome in zip(rows,outcomes))
        replay(runner, snaps[tick], tick, rows, name,
               f'Scene {i}  |  onset {tick*CFG["control_dt_s"]:.2f} s  |  left  |  {impulse:.2f} m/s  |  100 ms')
        cases[name] = rows
        print(f'Verified {name} and saved its video', flush=True)
    (RESULTS/'demo.json').write_text(json.dumps(cases, indent=2)+'\n')


if __name__ == '__main__':
    main()
