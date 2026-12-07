"""One-shot causal reference timing on the frozen K1 tracker."""
from dataclasses import dataclass
from collections import deque
import math

import mujoco as mj
import numpy as np

from robotis import conjugate, matrix, product, support_label
from sim import Runner, Snapshot, STATE, TrialMonitor, yaw


OFFSETS = (0, -40, 40)
POLICIES = ('keep', 'delay', 'advance', 'phase', 'sensor')
HISTORY = 6


@dataclass
class Nominal:
    states: list
    inputs: np.ndarray
    groups: np.ndarray
    friction: float | None


class TimingRunner(Runner):
    def __init__(self, *args):
        super().__init__(*args)
        self.gravity = np.stack([matrix(q).T[:, 2] for q in self.sim.ref_quat])
        self.ref_gyro = np.zeros((len(self.gravity), 3))
        for t in range(1, len(self.ref_gyro)):
            delta = product(conjugate(self.sim.ref_quat[t-1]), self.sim.ref_quat[t])
            self.ref_gyro[t] = 2*np.sign(delta[0])*delta[1:]/self.sim.step_dt
        # Only reference data. Compact left/right knee and ankle velocities stand in
        # for support-transition cues without observing simulator contact forces.
        legs = [i for i, name in enumerate(self.sim.names) if 'ankle' in name or 'knee' in name]
        self.phase = np.column_stack((self.gravity, self.ref_gyro,
            self.sim.ref_q[:, legs], self.sim.ref_dq[:, legs],
            np.sqrt(np.mean(self.sim.ref_dq**2, axis=1))))
        self.schedule_span = 2*self.cfg['ramp_s']+self.cfg['hold_s']

    def observation(self, frame, sensor=None):
        obs = self.sensors() if sensor is None else sensor
        errors = (obs.gyro-self.ref_gyro[frame], matrix(obs.orientation).T[:,2]-self.gravity[frame],
                  obs.position-self.sim.ref_q[frame], obs.velocity-self.sim.ref_dq[frame])
        return np.concatenate(errors), np.array([np.linalg.norm(x)/np.sqrt(x.size) for x in errors])

    def nominal(self):
        self.return_time = self.schedule_span
        sim = self.sim
        heading,last,pending,previous = self.reset()
        monitor = TrialMonitor(self)
        n_state = mj.mj_stateSize(sim.model, STATE)
        states, inputs, groups = [], [], []
        effective = None
        for frame in range(len(sim.ref_q)):
            current = self.sensors()
            measured = previous if self.variant.sensor_delay_ticks else current
            obs, rms = self.observation(frame, measured)
            inputs.append(obs)
            groups.append(rms)
            if effective is None:
                effective = self.contact_friction()
            if monitor.first_fall_s is None:
                state = np.empty(n_state)
                mj.mj_getState(sim.model, sim.data, state, STATE)
                feet,_ = sim.contact_summary()
                states.append(Snapshot(state,heading,last.copy(),pending.copy(),previous,
                                       yaw(current.orientation), support_label(*feet)))
            else:
                states.append(None)
            if frame+1 < len(sim.ref_q):
                last,pending,previous = self.step(frame,heading,last,pending,previous,0.,0.,(0.,0.),monitor)
        if effective is not None and not np.isclose(effective, self.friction_expected):
            raise RuntimeError(f'Effective friction {effective} does not match {self.friction_expected}')
        return Nominal(states,np.array(inputs),np.array(groups),effective)

    def restore(self, snap):
        sim = self.sim
        mj.mj_resetData(sim.model,sim.data)
        mj.mj_setState(sim.model,sim.data,snap.integration,STATE)
        mj.mj_forward(sim.model,sim.data)
        mj.mj_setState(sim.model,sim.data,snap.integration,STATE)

    def features(self, frame, history):
        tail = np.array(history)
        return {'phase':self.phase[frame].tolist(),
                'sensor':np.concatenate([self.phase[frame],tail[-1],
                                  tail.mean(axis=0),tail[-1]-tail[0]]).tolist()}

    def rollout(self, nominal, onset, force, world_deg, *, detector=None, decision=None,
                offset=0, trace=False):
        """Run one clip or probe the first alarm with the original clock.

        The detector observes the unchanged prefix before the first command, so
        its first alarm and features can be reused for the paired command branches.
        Force direction is prescribed from the unperturbed onset heading.
        """
        first = onset
        if detector is not None:
            early = alarm_tick(nominal.groups[:onset+1],detector)
            first = onset if early is None else early
        elif decision is not None:
            first = min(onset,decision)
        snap = nominal.states[first]
        if snap is None:
            raise ValueError('A nominal fall preceded the branch')
        self.restore(snap)
        sim = self.sim
        dt = sim.step_dt
        decision_origin = onset if decision is None or not offset else decision
        self.return_time = max((onset-first)*dt,
                               self.schedule_span+(decision_origin-first)*dt)
        monitor = TrialMonitor(self, trace)
        end = len(sim.ref_q)-1
        theta = math.radians(world_deg)
        pulse = force*np.array([math.cos(theta),math.sin(theta)])
        previous = snap.previous_sensors
        last,pending = snap.last_action,snap.pending_ctrl
        begin = max(0,first-HISTORY+1)
        history = deque(nominal.inputs[begin:first],maxlen=HISTORY)
        scores = deque(nominal.groups[begin:first],maxlen=HISTORY)
        alarm, vector, prescribed = None,None,decision
        for frame in range(first,end+1):
            j = frame-first
            active = force != 0 and onset <= frame < onset+round(self.variant.pulse_s/dt)
            monitor.sample(frame,j,snap.heading,active)
            need_input = detector is not None and alarm is None or prescribed is not None and frame <= prescribed
            if need_input:
                measured = previous if self.variant.sensor_delay_ticks else None
                obs, rms = self.observation(frame,measured)
                history.append(obs)
                scores.append(rms)
                if detector is not None and alarm is None and frame < end:
                    if triggers(scores, frame, detector):
                        alarm = frame
                        vector = self.features(frame, history)
                if prescribed == frame:
                    vector = self.features(frame, history)
            if frame < end:
                age = (frame-prescribed)*dt if prescribed is not None else 0.
                last,pending,previous = self.step(frame,snap.heading,last,pending,previous,
                    offset/1000.,age,pulse if active else (0.,0.),monitor)
        metrics = monitor.metrics((end-first)*dt)
        fall = metrics['first_fall_s']
        t_fall = None if fall is None else fall-(onset-first)*dt
        metrics['first_fall_s'] = t_fall
        metrics['acute_fall'] = t_fall is not None and t_fall <= self.cfg['acute_horizon_s']+1e-10
        metrics['late_fall'] = t_fall is not None and not metrics['acute_fall']
        if metrics['first_rejoin_s'] is not None:
            metrics['first_rejoin_s'] -= (onset-first)*dt
        metrics['horizon_s'] = (end-onset)*dt
        return metrics,alarm,vector,monitor.records,first


def scores(values, detector):
    return np.max(np.asarray(values)/np.asarray(detector['scale']),axis=-1)


def triggers(history, frame, detector):
    persistence = detector['persistence']
    return (frame >= detector['warmup_ticks'] and len(history)>=persistence
            and bool(np.all(scores(list(history)[-persistence:],detector)>detector['threshold'])))


def alarm_tick(values, detector):
    if len(values)<detector['persistence']:
        return None
    a = scores(values,detector)
    filtered = np.min(np.lib.stride_tricks.sliding_window_view(a,detector['persistence']),axis=1)
    ticks = np.flatnonzero(filtered>detector['threshold'])+detector['persistence']-1
    eligible = ticks[ticks>=detector['warmup_ticks']]
    return int(eligible[0]) if eligible.size else None


def train_detector(histories):
    warmup = 20
    scale = np.maximum(np.quantile(np.vstack([a[warmup:] for a in histories]),.90,axis=0),
                       [.09,.012,.018,.13])
    detector = dict(scale=scale.tolist(),persistence=2,warmup_ticks=warmup)
    maxima = [float(np.min(np.lib.stride_tricks.sliding_window_view(scores(x,detector),2),
                           axis=1)[warmup-1:].max()) for x in histories]
    detector['threshold'] = float(np.quantile(maxima,.97,method='higher'))
    return detector


def logistic(x, y, ridge=12.):
    """Small deterministic ridge-regularized Bernoulli model."""
    mean = x.mean(axis=0)
    spread = np.maximum(x.std(axis=0),1e-5)
    z = np.column_stack((np.ones(len(x)),np.clip((x-mean)/spread,-8,8)))
    params = np.zeros(z.shape[1])
    penalty = np.diag([.02]+[ridge]*(z.shape[1]-1))
    for _ in range(18):
        p = 1/(1+np.exp(-np.clip(z@params,-35,35)))
        step = np.linalg.solve(z.T@((p*(1-p))[:,None]*z)+penalty,
                              z.T@(y-p)-penalty@params)
        params += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return dict(mean=mean.tolist(),spread=spread.tolist(),parameter=params.tolist())


def predict(model, x):
    z=np.clip((np.asarray(x)-model['mean'])/model['spread'],-8,8)
    linear=np.asarray(model['parameter'])
    return float(1/(1+np.exp(-np.clip(linear[0]+z@linear[1:],-35,35))))


def select(models, vector, kind, threshold):
    if vector is None:
        return 0
    probabilities = [predict(model,vector[kind]) for model in models[kind]]
    best = int(np.argmax(probabilities))
    return OFFSETS[best] if probabilities[best]-probabilities[0]>=threshold else 0
