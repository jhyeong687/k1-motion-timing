"""Render matched demonstrations and synchronized traces from published K1 trials."""
import argparse
from functools import lru_cache
import json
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
INK, MUTED, BACK = '#eff6fc', '#a9c0d3', '#11212e'
PUSH, FALL, REJOIN = '#91dfff', '#ffc0c1', '#a9efd8'
CLOCKS = {0:'Original clock', -40:'40 ms delay', 40:'40 ms advance'}
DIRECTIONS = {0:'Forward', 90:'Leftward', 180:'Backward', 270:'Rightward'}
# Each key locates a published row by scene, onset tick, direction, dose and clock.
CASES = {
    'holdout': ('confirm', [(0,82,90,1.7,0), (0,82,90,1.7,-40)], ('acute_fall','late_fall')),
    'rejoin': ('confirm', [(0,82,90,1.5,0), (0,82,90,1.5,-40)], ('acute_fall','terminal_rejoin')),
    'delay-failure': ('confirm', [(0,90,0,1.5,0), (0,90,0,1.5,-40)], ('terminal_rejoin','acute_fall')),
    'advance-rejoin': ('confirm', [(2,107,180,1.3,0), (2,107,180,1.3,40)], ('acute_fall','terminal_rejoin')),
    'onset-window': ('develop', [(0,70,90,1.7,0), (0,80,90,1.7,0)], ('acute_fall','terminal_rejoin')),
    'push-control': ('confirm', [(0,82,-1,0.,0), (0,82,90,1.7,0)], ('terminal_rejoin','acute_fall')),
}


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
                        np.eye(3).ravel(), np.array([.30, .80, 1., 1], dtype=np.float32))
        mj.mjv_connector(arrow, mj.mjtGeom.mjGEOM_ARROW, .033, base-.41*direction, base)
        scene.ngeom += 1
    return Image.fromarray(renderer.render())


def clock_text(draw, x, elapsed, horizon):
    x0, x1, y = x + 6, x + PANEL_W - 6, 501
    def coord(time_s):
        return round(x0+(x1-x0)*min(time_s/horizon, 1))
    draw.line((x0, y, x1, y), fill='#4e687d', width=2)
    draw.line((x0, y, coord(elapsed), y), fill=INK, width=3)
    early = coord(CFG['acute_horizon_s'])
    draw.line((early, y-6, early, y+6), fill=FALL, width=2)
    draw.text((early, y+9), '1.20 s cutoff', anchor='mt', font=font(13), fill=MUTED)


def outcome_label(row):
    if row['full_fall']=='True':
        return 'Acute fall' if row['acute_fall']=='True' else 'Late fall'
    return 'Terminal rejoin' if row['terminal_rejoin']=='True' else 'Upright, off-reference'


def frames(runner, traces, rows, labels, heading, subtitle):
    sim = runner.sim
    sim.model.vis.global_.offwidth = PANEL_W
    sim.model.vis.global_.offheight = PANEL_H
    opts = mj.MjvOption()
    opts.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 131
    camera.elevation = -13
    camera.distance = 2.86
    counts = [len(trace) for trace in traces]
    horizon = max(trace[-1][0] for trace in traces)
    with mj.Renderer(sim.model, height=PANEL_H, width=PANEL_W) as renderer:
        for frame in range(0, max(counts) + 1, 2):
            elapsed = min(frame*CFG['control_dt_s'], horizon)
            canvas = Image.new('RGB', (W, H), BACK)
            draw = ImageDraw.Draw(canvas)
            draw.text((18, 10), heading, font=font(27, True), fill=INK)
            draw.text((19, 45), subtitle, font=font(16), fill=MUTED)
            draw.text((1182, 21), f'+{elapsed:.2f} s', anchor='rt', font=font(22, True), fill=INK)
            for index, (title, trace, row) in enumerate(zip(labels, traces, rows)):
                i = min(frame, counts[index]-1)
                x = 18 + 588*index
                sample = trace[i]
                camera.lookat[:] = [*trace[0][8][:2], .54]
                world = np.deg2rad(float(row['world_direction_deg'] or 0))
                canvas.paste(render_pose(runner, sample, renderer, camera, opts, world), (x, 85))
                draw.rectangle((x, 85, x + PANEL_W - 1, 118), fill=BACK)
                draw.text((x + 8, 90), title, font=font(19, True), fill=INK)
                event, color = 'Tracking', MUTED
                if sample[6]:
                    event, color = 'Push on', PUSH
                if sample[7]:
                    event = f"{outcome_label(row)} at +{float(row['first_fall_s']):.3f} s"
                    color = FALL
                elif i == counts[index]-1:
                    event, color = outcome_label(row)+' at clip end', REJOIN
                draw.text((x+6, 468), event, font=font(17, True), fill=color)
                clock_text(draw, x, sample[0], horizon)
            yield canvas
        for _ in range(FPS):
            yield canvas


def render_hero(runner, trace):
    """Save a larger camera view of the delayed branch for the project cover."""
    sim = runner.sim
    width, height = 1600, 950
    sim.model.vis.global_.offwidth = width
    sim.model.vis.global_.offheight = height
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.azimuth = 128
    camera.elevation = -6
    camera.distance = 1.84
    sample = trace[round(.44 / CFG['control_dt_s'])]
    camera.lookat[:] = [*sample[8][:2], .53]
    with mj.Renderer(sim.model, height=height, width=width) as renderer:
        frame = render_pose(runner, sample, renderer, camera, options, 0)
        frame.save(ASSETS/'hero.jpg', quality=90, optimize=True)


def replay(runner, snaps, rows, name, labels, heading, subtitle):
    traces = []
    for row in rows:
        tick = int(row['onset_tick'])
        metrics, trace = runner.trial(snaps[tick], tick, float(row['force_n']),
                                      float(row['world_direction_deg'] or 0),
                                      int(row['clock_offset_ms']), trace=True)
        for key, value in metrics.items():
            expected = row[key]
            if isinstance(value, bool) or value is None:
                assert (str(value) if value is not None else '') == expected, key
            else:
                assert np.isclose(value, float(expected), rtol=1e-10, atol=1e-10), key
        traces.append(trace)
    if name == 'holdout':
        render_hero(runner, traces[1])
    destination = ASSETS / f'{name}.mp4'
    temporary = destination.with_suffix('.tmp.mp4')
    command = ['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
               '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast',
               '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)]
    poster_s = min(min(float(r['first_fall_s']) for r in rows if r['first_fall_s'])+.32, 1.4)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for index, image in enumerate(frames(runner, traces, rows, labels, heading, subtitle)):
                if index == round(poster_s*FPS):
                    image.save(ASSETS / f'{name}-poster.jpg', quality=88)
                encoder.stdin.write(image.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f'ffmpeg failed for {name}')
    temporary.replace(destination)
    return [[round(sample[1],4) for sample in trace] for trace in traces]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=DEFAULT_ASSETS)
    args = parser.parse_args()
    lock = load_frozen(args.assets)
    specs = {stage:group_spec(stage, lock['confirmation_scenes']) for stage in ('confirm','develop')}
    tables = {stage:pairing(load(stage)) for stage in specs}
    cases, heights = {}, {}
    for name, (stage, keys, outcomes) in CASES.items():
        clip, scenes, _, _, _, variants = specs[stage]
        scene_id, friction, roll, pitch = scenes[keys[0][0]]
        runner = Runner(CFG, clip, args.assets, variants[0], friction, roll, pitch)
        rows = [tables[stage][key] for key in keys]
        assert all(row[outcome]=='True' for row,outcome in zip(rows,outcomes))
        snaps, _ = runner.checkpoints(sorted({key[1] for key in keys}))
        _, onset_tick, direction, dose, _ = keys[-1]
        heading = f'Dance{clip[-1]} / Matched push'
        labels = [CLOCKS[key[-1]] for key in keys]
        onset = f'{onset_tick*CFG["control_dt_s"]:.2f} s onset'
        if name=='onset-window':
            labels = [f'Push at {float(row["onset_s"]):.2f} s' for row in rows]
            onset = 'Onset comparison'
            heading = 'Dance1 / Same push at two motion phases'
        if name=='push-control':
            labels = ['Sham / no push', 'Applied push']
            heading = 'Dance2 / Push against sham control'
        subtitle = f'Scene {scene_id}  |  {onset}  |  {DIRECTIONS[direction]}  |  {dose:.2f} m/s  |  100 ms'
        heights[name] = replay(runner, snaps, rows, name, labels, heading, subtitle)
        cases[name] = rows
        print(f'Verified {name} metrics and saved video', flush=True)
    (RESULTS/'demo.json').write_text(json.dumps(cases, indent=2)+'\n')
    (ASSETS/'replay-heights.json').write_text(json.dumps({'step_s': CFG['control_dt_s'], 'cases':heights})+'\n')


if __name__ == '__main__':
    main()
