# Contact timing follow-up

This study pairs interventions within a saved MuJoCo state. It separates the outcome immediately after the disturbance from the whole-clip outcome. Every claim conditions on the frozen tracking policies, assigned motion clips, simulated contact model and imposed forces.

| Stage | Entry point | Primary comparison |
| --- | --- | --- |
| K1 development | contact_study.py | Offset and scheduled decision time around baseline support transitions |
| Contact landmark | contact_checks.py landmark | Touchdown landmark protected versus an equal-area later notch |
| Jitter and physics | contact_checks.py jitter | Same chosen offset across assigned decision ticks and altered dynamics |
| Unitree G1 | g1_contact.py | Fixed offset versus keep with a common scheduled start time |
| Frozen detector | contact_sensor_audit.py | Equal-impulse short versus long pulses and synthetic acquisition noise |
| New detector | contact_alert.py | Original alarm versus causal phase-normalized temporal residual score |
| Independent detector test | contact_alert_verify.py | Phase-temporal detector versus raw recalibrated and pooled-temporal comparisons |
| Attitude feedback pilot | contact_attitude.py | Bounded torso orientation correction, a clock shift, and the combination |
| Independent attitude confirmation | contact_attitude_verify.py | Locked combination versus fixed advance and keep, with two timing and dynamics checks |
| Attitude after causal alarm | contact_attitude_alert.py | Replay with control and detector crossed, including no-push replays |
| Shadow controller selection | contact_shadow.py | Short force-blind forecasts versus fixed interventions using a privileged simulator snapshot |

The results directory preserves each stage's compressed outcomes, hashes and summary. The contact study's synthetic noise is applied to the alarm's readout while the tracker receives the unperturbed simulated observation. “G1 transfer” concerns the timing intervention applied to a public tracker. The tracker may have trained on motion-library families used in that evaluation.

Run the experiment scripts from their repository root. The contact experiment adds SciPy for interval calculation and signal filtering, and uses the existing Matplotlib and rendering dependencies. For G1, use the official ProtoMotions source at commit ad3be4df7d0841c30d2cb1e26d2a60262ce43b6d and fetch the G1 ONNX bundle and motion-library object via Git LFS. ProtoMotions also needs CPU PyTorch. No experiment retrains a tracking policy or requires a GPU.

Rebuild the figures and the experiment report after running the stages:

```sh
python experiment/contact_analysis.py
python experiment/contact_figures.py
python experiment/contact_replays.py
python experiment/contact_attitude_replays.py
python site/contact_report_data.py
(cd paper && tectonic contact.tex)
cp paper/contact.pdf docs/Contact-Timing-Under-Pushes.pdf
python site/build.py
```

The paired replay videos are illustrative successes and failures. The selecting script checks the original pose trajectory prefix and reproduces the recorded outcomes before rendering.
