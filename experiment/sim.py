"""Restore a K1 trajectory state and apply an external force and/or reference clock offset."""
from collections import deque
from dataclasses import dataclass
import math

import mujoco as mj
import numpy as np

from robotis import Experiment, best_yaw, conjugate, matrix, product, support_label, yaw_quat

STATE = int(mj.mjtState.mjSTATE_INTEGRATION)


@dataclass
class Sensors:
    position: np.ndarray
    velocity: np.ndarray
    gyro: np.ndarray
    orientation: np.ndarray


@dataclass
class Snapshot:
    integration: np.ndarray
    heading: np.ndarray
    last_action: np.ndarray
    pending_ctrl: np.ndarray
    previous_sensors: Sensors
    force_angle: float
    support: str


@dataclass(frozen=True)
class Variant:
    name: str = "nominal"
    physics_dt_s: float = 0.002
    solver_iterations: int | None = None
    pulse_s: float = 0.10
    friction_multiplier: float = 1.0
    command_delay_ticks: int = 0
    sensor_delay_ticks: int = 0


def clock_shape(age, ramp, hold):
    if age <= 0 or age >= 2*ramp + hold:
        return 0.0, 0.0
    if age < ramp:
        angle = math.pi * age / ramp
        return .5*(1-math.cos(angle)), .5*math.pi/ramp*math.sin(angle)
    if age <= ramp+hold:
        return 1.0, 0.0
    angle = math.pi * (age-ramp-hold) / ramp
    return .5*(1+math.cos(angle)), -.5*math.pi/ramp*math.sin(angle)


def slerp(q0, q1, fraction):
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > .99995:
        q = q0 + fraction*(q1-q0)
        return q/np.linalg.norm(q)
    angle = math.acos(dot)
    return (math.sin((1-fraction)*angle)*q0+math.sin(fraction*angle)*q1)/math.sin(angle)


def yaw(q):
    return math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))


class TrialMonitor:
    def __init__(self, runner, trace=False):
        self.runner = runner
        dt = runner.sim.physics_dt
        cfg = runner.cfg
        self.recent = deque()
        self.window = round(cfg["trunk_window_s"]/dt)
        self.adverse_dwell = round(cfg["trunk_dwell_s"]/dt)
        self.force_n = cfg["trunk_force_threshold_n"]
        self.acute = cfg["acute_horizon_s"]
        self.acute_step = round(self.acute/dt)
        self.recent_count = 0
        self.floor_dwell_steps = 0
        self.steps = 0
        self.first_fall_s = None
        self.peak_force = 0.0
        self.wrench = np.empty(6)
        self.rejoin_run = 0
        self.first_rejoin_s = None
        self.min_height = math.inf
        self.squared_joint_error = 0.0
        self.samples = 0
        self.saturation = 0
        self.track_ticks = round(cfg["rejoin_hold_s"]/runner.sim.step_dt)+1
        self.records = [] if trace else None

    def substep(self):
        r = self.runner
        actual = 0.0
        d = r.sim.data
        self.steps += 1
        for k in range(d.ncon):
            c = d.contact[k]
            if c.efc_address < 0:
                continue
            hit = c.geom2 if c.geom1 == r.sim.floor else (c.geom1 if c.geom2 == r.sim.floor else -1)
            if hit >= 0 and r.trunk_geoms[hit]:
                mj.mj_contactForce(r.sim.model, d, k, self.wrench)
                actual = max(actual, float(self.wrench[0]))
        self.peak_force = max(self.peak_force, actual)
        over = actual >= self.force_n
        self.floor_dwell_steps += over
        if len(self.recent) == self.window:
            self.recent_count -= self.recent.popleft()
        self.recent.append(over)
        self.recent_count += over
        if self.first_fall_s is None and self.recent_count >= self.adverse_dwell:
            self.first_fall_s = self.steps*r.sim.physics_dt

    def sample(self, frame, relative_tick, heading, pulse_on):
        r = self.runner
        d = r.sim.data
        observed = r.sensors()
        qerr = observed.position - r.sim.ref_q[frame]
        qrmse = float(np.linalg.norm(qerr)/math.sqrt(len(qerr)))
        qt = product(observed.orientation, yaw_quat(observed.position[r.sim.waist_idx]))
        ref_torso = product(heading, r.sim.ref_torso[frame])
        torso_err = math.degrees(2*math.acos(min(1.0, abs(float(np.dot(qt, ref_torso))))))
        height = float(d.qpos[2])
        self.min_height = min(self.min_height, height)
        self.squared_joint_error += qrmse*qrmse
        self.samples += 1
        self.saturation += bool(np.any(np.abs(d.actuator_force[r.sim.actuators]) >= r.force_limits - 1e-4))
        elapsed = relative_tick*r.sim.step_dt
        if elapsed+1e-10 >= r.return_time and self.first_fall_s is None and (
            qrmse <= r.cfg["rejoin_rms_rad"] and torso_err <= r.cfg["rejoin_torso_deg"]
        ):
            self.rejoin_run += 1
            if self.first_rejoin_s is None and self.rejoin_run >= self.track_ticks:
                self.first_rejoin_s = elapsed
        else:
            self.rejoin_run = 0
        if self.records is not None:
            feet, _ = r.sim.contact_summary()
            self.records.append((elapsed, height, math.degrees(qrmse), torso_err, *feet,
                                 pulse_on, self.first_fall_s is not None, d.qpos.copy(), d.qvel.copy()))

    def metrics(self, horizon):
        acute_fall = self.first_fall_s is not None and self.first_fall_s <= self.acute+1e-10
        late = self.first_fall_s is not None and not acute_fall
        recovered = self.first_fall_s is None and self.rejoin_run >= self.track_ticks
        return {
            "horizon_s": horizon, "acute_fall": acute_fall, "late_fall": late,
            "full_fall": self.first_fall_s is not None, "first_fall_s": self.first_fall_s,
            "first_rejoin_s": self.first_rejoin_s, "terminal_rejoin": recovered,
            "stable_unrejoined": self.first_fall_s is None and not recovered,
            "tracking_rmse_deg": math.degrees(math.sqrt(self.squared_joint_error/self.samples)),
            "min_pelvis_m": self.min_height, "peak_trunk_contact_n": self.peak_force,
            "trunk_contact_dwell_s": self.floor_dwell_steps*self.runner.sim.physics_dt,
            "torque_limit_tick_fraction": self.saturation/self.samples,
        }


class Runner:
    def __init__(self, cfg, clip, assets, variant, friction, roll_deg, pitch_deg):
        self.sim = Experiment("k1_rev2", clip, assets)
        self.cfg = cfg
        self.variant = variant
        self.return_time = 2*cfg["ramp_s"]+cfg["hold_s"]
        s = self.sim
        s.physics_dt = variant.physics_dt_s
        s.model.opt.timestep = variant.physics_dt_s
        s.substeps = round(s.step_dt/s.physics_dt)
        assert np.isclose(s.substeps*s.physics_dt, s.step_dt)
        if variant.solver_iterations is not None:
            s.model.opt.iterations = variant.solver_iterations
        self.trunk_geoms = np.isin(s.model.geom_bodyid, list(s.fall_bodies))
        soles = np.isin(s.model.geom_bodyid, s.feet) & (s.model.geom_contype != 0)
        s.model.geom_friction[soles, 0] = friction*variant.friction_multiplier
        s.model.geom_friction[s.floor, 0] = friction*variant.friction_multiplier
        self.foot_mask = soles
        # Explicit floor/sole contact pairs, if the scene uses any, take priority.
        for k in range(s.model.npair):
            g1, g2 = int(s.model.pair_geom1[k]), int(s.model.pair_geom2[k])
            if (g1 == s.floor and soles[g2]) or (g2 == s.floor and soles[g1]):
                s.model.pair_friction[k, :2] = friction*variant.friction_multiplier
        self.friction_expected = friction*variant.friction_multiplier
        self.force_limits = s.model.actuator_forcerange[s.actuators,1]
        self.tilt = product(self.axis_rotation(0, roll_deg), self.axis_rotation(1, pitch_deg))

    @staticmethod
    def axis_rotation(axis, degrees):
        angle = math.radians(degrees)/2
        q = np.zeros(4)
        q[0], q[axis+1] = math.cos(angle), math.sin(angle)
        return q

    def sensors(self):
        s, d = self.sim, self.sim.data
        return Sensors(d.qpos[s.qpos_idx], d.qvel[s.qvel_idx],
                       d.sensordata[s.gyro].copy(), d.sensordata[s.imu_quat].copy())

    def contact_friction(self):
        s, d = self.sim, self.sim.data
        for i in range(d.ncon):
            c = d.contact[i]
            foot = c.geom2 if c.geom1 == s.floor else (c.geom1 if c.geom2 == s.floor else -1)
            if foot >= 0 and self.foot_mask[foot] and c.efc_address >= 0:
                return float(c.friction[0])
        return None

    def reset(self):
        s = self.sim
        s.reset("reference")
        s.data.qpos[3:7] = product(self.tilt, s.data.qpos[3:7])
        mj.mj_forward(s.model, s.data)
        current = self.sensors()
        torso = product(current.orientation, yaw_quat(current.position[s.waist_idx]))
        heading = best_yaw(product(torso, conjugate(s.ref_torso[0])))
        return heading, np.zeros(len(s.names)), s.kp*current.position, current

    def step(self, frame, heading, last, pending, previous, offset, age, wrench, monitor=None):
        s, d = self.sim, self.sim.data
        g, gdot = clock_shape(age, self.cfg["ramp_s"], self.cfg["hold_s"])
        ref_frame = frame+offset*g/s.step_dt
        nearest = round(ref_frame)
        if abs(ref_frame-nearest) < 1e-9:
            ref_frame = nearest
        lo = int(math.floor(ref_frame))
        hi = min(lo+1, len(s.ref_q)-1)
        u = ref_frame-lo
        rq = (1-u)*s.ref_q[lo]+u*s.ref_q[hi]
        rdq = ((1-u)*s.ref_dq[lo]+u*s.ref_dq[hi])*(1+offset*gdot)
        rr = slerp(s.ref_quat[lo], s.ref_quat[hi], u)
        target_torso = product(heading, product(rr, yaw_quat(rq[s.waist_idx])))
        current = self.sensors()
        obs = previous if self.variant.sensor_delay_ticks else current
        real_torso = product(obs.orientation, yaw_quat(obs.position[s.waist_idx]))
        anchor = matrix(product(conjugate(target_torso),real_torso)).T[:,:2].ravel()
        vec = np.concatenate((rq, rdq, anchor, obs.gyro, obs.position-s.nominal, obs.velocity, last))
        raw = s.session.run(["actions"],{"obs":vec[None].astype(np.float32)})[0][0]
        target = s.kp*(s.action_offset+s.action_scale*raw)
        d.ctrl[s.actuators] = pending if self.variant.command_delay_ticks else target
        d.xfrc_applied[s.torso,:2] = wrench
        for _ in range(s.substeps):
            mj.mj_step(s.model,d)
            if monitor is not None:
                monitor.substep()
        mj.mj_forward(s.model,d)
        return raw, target, current

    def checkpoints(self, ticks):
        s = self.sim
        heading, last, pending, previous = self.reset()
        wanted = set(ticks)
        state_n = mj.mj_stateSize(s.model, STATE)
        checkpoints = {}
        monitor = TrialMonitor(self)
        effective_contact_friction = None
        for t in range(max(ticks)+1):
            feet, _ = s.contact_summary()
            if effective_contact_friction is None:
                effective_contact_friction = self.contact_friction()
            if t in wanted and monitor.first_fall_s is None:
                q = np.empty(state_n)
                mj.mj_getState(s.model, s.data, q, STATE)
                checkpoints[t] = Snapshot(q,heading,last.copy(),pending.copy(),previous,
                                          yaw(self.sensors().orientation),support_label(*feet))
            if t < max(ticks):
                last,pending,previous = self.step(t,heading,last,pending,previous,0.,0.,(0.,0.),monitor)
        if effective_contact_friction is not None and not np.isclose(effective_contact_friction,self.friction_expected):
            raise ValueError(f"Effective friction {effective_contact_friction} != {self.friction_expected}")
        return checkpoints, effective_contact_friction

    def trial(self, snap, tick, force_n, world_deg, offset_ms, trace=False, horizon_tick=None):
        s = self.sim
        mj.mj_resetData(s.model,s.data)
        mj.mj_setState(s.model,s.data,snap.integration,STATE)
        mj.mj_forward(s.model,s.data)
        # Restore integration/warm-start fields after building the derived observation fields.
        mj.mj_setState(s.model,s.data,snap.integration,STATE)
        monitor = TrialMonitor(self, trace)
        last,pending,previous = snap.last_action,snap.pending_ctrl,snap.previous_sensors
        end = len(s.ref_q)-1 if horizon_tick is None else min(horizon_tick,len(s.ref_q)-1)
        direction = math.radians(world_deg)
        pulse = force_n*np.array([math.cos(direction),math.sin(direction)])
        for frame in range(tick,end+1):
            j = frame-tick
            elapsed = j*s.step_dt
            active = force_n != 0 and j < round(self.variant.pulse_s/s.step_dt)
            monitor.sample(frame,j,snap.heading,active)
            if frame < end:
                last,pending,previous = self.step(frame,snap.heading,last,pending,previous,
                        offset_ms/1000,elapsed,pulse if active else (0.,0.),monitor)
        return monitor.metrics((end-tick)*s.step_dt), monitor.records
