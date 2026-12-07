# Reference Timing Under Pushes

**Lee Jin Hyeong (이진형)** · Independent simulation experiment report

[Project page](https://jhyeong687.github.io/k1-motion-timing/) · [Latest experiment report (PDF)](docs/Push-Detection-and-Motion-Recovery-on-K1.pdf) · [Earlier timing report (PDF)](docs/Reference-Timing-Under-Pushes.pdf) · [Trial data](results/)

The latest report separates alarm quality from the recovery action in matched K1 simulations. For 240 ms pushes, phase-normalized detection produced 255 timely alarms versus 22 with a recalibrated raw score, while the shared 40 ms advance produced 486 versus 489 rejoins. A secondary comparison at the same alarm found a 2.64 percentage-point rejoin gain for attitude-only versus advance. The locked combined controller missed its primary gate. The detector and attitude results are limited to the tested K1 simulations. See the [follow-up protocol](experiment/CONTACT_STUDY.md) for the independent verification and the limited G1 clock comparison.

A temporary 40 ms delay in the reference clock reduced acute falls by **2.89 percentage points** on the held-out Dance2 grid. The 95% scene-bootstrap interval was −3.79 to −1.91 pp. The prespecified improvement threshold was 8 pp. Through the remainder of the clip, the delay increased overall fall risk by **2.17 pp** and reduced terminal rejoin by **2.31 pp**. In all arms, 2,640 of 10,368 pushed Dance2 branches registered a first fall after the 1.20 s acute horizon.

The initial fixed-clock results use two frozen public ROBOTIS K1 trackers in MuJoCo. The 23,808 rollouts include paired repeat simulations and shared no-push controls. The statistical units for confirmation are the 12 independent scene draws. The onset is known to the clock intervention. The paper describes the simulation and policy scope.

## Published record

| File | Contents |
| --- | --- |
| `results/develop.csv.gz` | Dance1 onset, direction and impulse map, including sham |
| `results/calibrate.csv.gz` | Dance1 calibration, all three clock conditions |
| `results/frozen.json` | Data, asset and source hashes locked before Dance2 |
| `results/confirm.csv.gz` | Held-out Dance2 grid, including matched sham trials |
| `results/sensitivity.csv.gz` | Eight fixed-grid one-at-a-time variants |
| `results/summary.json` | Outcome counts, paired bootstrap effects and runtime |
| `results/demo.json` | Identity and outcomes of each verified paired replay |
| `paper/` | RSS-format LaTeX source, generated results and vector figures |
| `docs/` | GitHub Pages files, including the original seven MP4 replays and the follow-up comparisons |

Within a stage and variant, pair trials by `scene`, `onset_tick`, `direction_deg` and `dose_m_s`. `clock_offset_ms` identifies the treatment arm. An impulse divided by simulated mass is given in `dose_m_s`. Direction `-1` is the matched no-push branch. Angles are body-relative at branching unless the column is labeled `world_direction_deg`. Event times `first_fall_s` and `first_rejoin_s` are relative to checkpoint onset. An empty event means it was not recorded through `horizon_s`. `first_rejoin_s` describes the first qualifying dwell, whereas `terminal_rejoin` requires the final dwell and no fall. Full fidelity, eligibility and counting rules are in [`experiment/PROTOCOL.md`](experiment/PROTOCOL.md).

## Replay and analysis

The reported run used Python 3.11, MuJoCo 3.3.7 and ONNX Runtime 1.32.0 on an Apple M5 Pro with eight worker processes. The total worker-stage wall time was 6.20 minutes. The simulation and ONNX inference use CPU. MuJoCo's offscreen graphics context and ffmpeg with `libx264` are needed to regenerate the videos. On headless Linux, configure a supported MuJoCo backend such as EGL or OSMesa.

Clone both repositories as siblings. `run.py`, `analyze.py freeze`, and `replays.py` also accept `--assets PATH`.

```sh
git clone https://github.com/jhyeong687/k1-motion-timing.git
git clone https://github.com/ROBOTIS-GIT/ai_sapiens.git
git -C ai_sapiens checkout --detach 30631037c58b9bfdb20044bfb5670f1c754c600e
cd k1-motion-timing
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python tests/check_experiment.py
python experiment/analyze.py report
python experiment/figures.py
python experiment/replays.py
python site/build.py
```

For a fresh simulation check with the shipped lock, run `python experiment/run.py confirm --workers 8` and `python experiment/run.py sensitivity --workers 8` in a disposable clone. The source, assets and archived Dance1 calibration must match the lock. Use `develop`, `calibrate`, `freeze`, `confirm`, `sensitivity`, then `report` in that order for a separately locked reproduction. Start that reproduction in a separate copy with an empty results directory and no saved worker groups. Contact trajectories and exact replay outcomes can change with numerical platform or runtime, especially near the threshold. We measured that sensitivity directly for selected MuJoCo settings.

Build the experimental report with `cd paper && tectonic main.tex`. The LaTeX class is the official [RSS template](https://roboticsconference.org/information/cfp/). To preview the existing site, run `python -m http.server --directory docs` and open `http://localhost:8000`. The early Dance1 onset-pair clip is an archived pilot and uses a separate pelvis-height fall criterion. The six paired Dance1 and Dance2 examples are regenerated and checked against their recorded trial metrics by `experiment/replays.py`. The site player plots their archived pelvis height traces against replay time.

## Follow-up on the first sensor alarm

The locked follow-up pairs five arms (keep, fixed delay, fixed advance, phase-only selection, and sensor selection) on new Dance2 conditions. It includes a separately trained Squat tracker as a transfer test and matched settings for timestep, force-pulse duration, friction and observation/actuation delays. Read the [follow-up protocol](experiment/ADAPTIVE_PROTOCOL.md) and [frozen model and manifest](results/adaptive/lock.json).

- Follow-up development histories and comparison labels are archived under `results/adaptive/`. The detector and scenario survey consume causal reference-aligned errors from pelvis IMU and joints. Each result records the trial's planned onset, first alarm, eligibility and the actual command.
- The held-out records contain grouped outcomes for the five assigned arms and the three clock alternatives used for the hindsight ceiling. The CSVs served from `docs/assets/` expand them to one row per arm. Repeated sham rows at different checkpoints share a no-force scene. The published alarm fractions count each physical scene once.
- The analysis applies paired scene-level bootstrap intervals. `*_run.json` counts executions including nominal traces and probes. Identical controller assignments reuse the same simulation.

In a new checkout, verify the existing assets and wave locks, then reproduce the follow-up analyses and media:

```sh
python tests/check_adaptive.py
python experiment/adaptive_analysis.py
python experiment/adaptive_figures.py
python experiment/adaptive_replays.py
python site/build.py
```

To simulate the held-out wave using the shipped lock, rerun `python experiment/adaptive_study.py confirm --workers 8`, then the same command with `robustness` and `squat`. Use a disposable checkout to avoid replacing the archival outputs. To reconstruct the lock with matching software and CPU behavior, run `detector`, `survey`, `latency`, `train`, `validate`, `squat_cal` and then `freeze` in an independent reproduction. See the JSON protocol for explicit scene seeds and grids.

## Attribution

Model, policy checkpoints and reference clips are from the [pinned ROBOTIS release](https://github.com/ROBOTIS-GIT/ai_sapiens/tree/30631037c58b9bfdb20044bfb5670f1c754c600e) under its upstream terms. The upstream asset repository is fetched separately. [Contact-UAN](https://contact-uan.csail.mit.edu/) informed the presentation of the results.
