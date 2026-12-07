"""CPU replay of ROBOTIS K1 Dance1 and deterministic force-pulse experiments."""
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = ROOT.parent / "ai_sapiens"
ROBOTIS_COMMIT = "30631037c58b9bfdb20044bfb5670f1c754c600e"
PULSE_SEC = 0.10
FOLLOWUP_SEC = 1.20
SUPPORT_N = 10.0
FALL_HEIGHT_M = 0.42
LOW_HEIGHT_HOLD_SEC = 0.10


def product(a, b):
    result = np.empty(4, dtype=np.float64)
    mj.mju_mulQuat(result, a, b)
    return result


def yaw_quat(angle):
    return np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])


def conjugate(q):
    return q * (1, -1, -1, -1)


def best_yaw(q):
    norm = np.hypot(q[0], q[3])
    return np.array([q[0] / norm, 0, 0, q[3] / norm])


def matrix(q):
    result = np.empty(9)
    mj.mju_quat2Mat(result, q)
    return result.reshape(3, 3)


@dataclass
class Trial:
    samples: list
    fall_s: float | None
    fall_reason: str | None
    frame_states: list


class Experiment:
    def __init__(self, revision, clip="dance1", assets=DEFAULT_ASSETS):
        self.revision = revision
        self.clip = clip
        folder = assets / "ai_sapiens_sim2real/assets/k1/mimic" / clip
        self.policy_file = folder / "exported/policy.onnx"
        self.reference_file = folder / "params" / (clip + ".csv")
        self.config_file = folder / "params/sim2real.yaml"
        self.scene = assets / f"ai_sapiens_description/mujoco/{revision}/scene.xml"
        self.model = mj.MjModel.from_xml_path(str(self.scene))
        self.data = mj.MjData(self.model)
        self.config = yaml.safe_load(self.config_file.read_text())
        robot_config = yaml.safe_load((assets / "ai_sapiens_sim2real/config/k1_config.yaml").read_text())
        self.names = self.config["policy_joints"]
        self.step_dt = self.config["step_dt"]
        self.physics_dt = float(self.model.opt.timestep)
        self.substeps = round(self.step_dt / self.physics_dt)
        assert np.isclose(self.step_dt, self.substeps * self.physics_dt)
        self.floor = self.model.geom("floor").id
        self.torso = self.model.body("torso_link").id
        self.pelvis = self.model.body("pelvis").id
        self.fall_bodies = {
            self.pelvis, self.torso, self.model.body("head_link").id
        }
        self.feet = tuple(self.model.body(side + "_ankle_roll_link").id for side in ("left", "right"))
        self.joint_ids = np.array([self.model.joint(name).id for name in self.names])
        self.qpos_idx = self.model.jnt_qposadr[self.joint_ids]
        self.qvel_idx = self.model.jnt_dofadr[self.joint_ids]
        self.actuators = np.array([self.model.actuator(name + "_motor").id for name in self.names])
        self.gyro = slice(self.model.sensor("imu_gyro").adr[0], self.model.sensor("imu_gyro").adr[0] + 3)
        self.imu_quat = slice(self.model.sensor("imu_quat").adr[0], self.model.sensor("imu_quat").adr[0] + 4)
        self.waist_idx = self.names.index("waist_yaw_joint")
        jp = self.config["joint_properties"]
        self.nominal = np.array([jp[name]["default_position"] for name in self.names])
        self.kp = np.array([jp[name]["stiffness"] for name in self.names])
        self.kd = np.array([jp[name]["damping"] for name in self.names])
        act = self.config["actions"]["joint_pos"]
        assert act["clip"] is None
        self.action_scale = np.array(act["scale"])
        self.action_offset = np.array(act["offset"])
        self.model.actuator_biastype[self.actuators] = int(mj.mjtBias.mjBIAS_AFFINE)
        self.model.actuator_ctrllimited[self.actuators] = 0
        self.model.actuator_biasprm[self.actuators] = 0
        self.model.actuator_biasprm[self.actuators, 1] = -self.kp
        self.model.actuator_biasprm[self.actuators, 2] = -self.kd
        raw = np.loadtxt(self.reference_file, delimiter=",")
        source_joints = robot_config["robot_joint_order"]
        self.ref_q = raw[:, [7 + source_joints.index(name) for name in self.names]]
        self.ref_dq = np.gradient(self.ref_q, 1 / robot_config["mimic_defaults"]["fps"], axis=0)
        self.ref_quat = raw[:, [6, 3, 4, 5]]
        self.ref_quat /= np.linalg.norm(self.ref_quat, axis=1, keepdims=True)
        assert np.isclose(self.step_dt, 1 / robot_config["mimic_defaults"]["fps"])
        self.ref_root = raw[:, :3]
        self.ref_torso = np.stack([product(q, yaw_quat(j)) for q, j in zip(
            self.ref_quat, self.ref_q[:, self.waist_idx]
        )])
        self.duration = (len(raw) - 1) * self.step_dt
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.policy_file), options, providers=["CPUExecutionProvider"])
        assert self.session.get_inputs()[0].shape == [1, 124]
        assert self.session.get_outputs()[0].shape == [1, 23]

    def reset(self, init):
        mj.mj_resetData(self.model, self.data)
        if init == "reference":
            self.data.qpos[2] = self.ref_root[0, 2]
            self.data.qpos[3:7] = product(conjugate(best_yaw(self.ref_torso[0])), self.ref_quat[0])
            self.data.qpos[self.qpos_idx] = self.ref_q[0]
        elif init == "nominal":
            self.data.qpos[self.qpos_idx] = self.nominal
        else:
            raise ValueError(init)
        mj.mj_forward(self.model, self.data)
        actual = product(self.data.sensordata[self.imu_quat].copy(),
                         yaw_quat(self.data.qpos[self.qpos_idx[self.waist_idx]]))
        return best_yaw(product(actual, conjugate(self.ref_torso[0])))

    def contact_summary(self):
        force = [0.0, 0.0]
        body_contact = False
        contact_force = np.empty(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 == self.floor or c.geom2 == self.floor:
                other = c.geom2 if c.geom1 == self.floor else c.geom1
                body = self.model.geom_bodyid[other]
                if body in self.feet:
                    mj.mj_contactForce(self.model, self.data, i, contact_force)
                    force[self.feet.index(body)] += max(0.0, float(contact_force[0]))
                body_contact |= body in self.fall_bodies and c.efc_address >= 0
        return force, body_contact

    def run(self, push_s=None, force_n=0.0, direction=1, *, init="reference", full=False, save_states=False):
        heading = self.reset(init)
        d = self.data
        last = np.zeros(23)
        force_body = d.xfrc_applied[self.torso]
        push_tick = None if push_s is None else round(push_s / self.step_dt)
        pulse_ticks = round(PULSE_SEC / self.step_dt)
        end_tick = len(self.ref_q) - 1
        if push_tick is not None and not full:
            end_tick = min(end_tick, push_tick + round(FOLLOWUP_SEC / self.step_dt))
        low_frames = 0
        fall_s = None
        fall_reason = None
        samples = []
        frame_states = []
        for tick in range(end_tick + 1):
            t = tick * self.step_dt
            q = d.qpos[self.qpos_idx]
            dq = d.qvel[self.qvel_idx]
            real_torso = product(d.sensordata[self.imu_quat].copy(), yaw_quat(q[self.waist_idx]))
            ref_torso = product(heading, self.ref_torso[tick])
            anchor = matrix(product(conjugate(ref_torso), real_torso)).T[:, :2].ravel()
            active = push_tick is not None and push_tick <= tick < push_tick + pulse_ticks
            force_body[1] = direction * force_n if active else 0.0
            feet, body_contact = self.contact_summary()
            height = float(d.qpos[2])
            tilt = float(np.degrees(np.arccos(np.clip(matrix(real_torso)[2, 2], -1.0, 1.0))))
            tracking = float(np.sqrt(np.mean((q - self.ref_q[tick])**2)))
            low_frames = low_frames + 1 if height < FALL_HEIGHT_M else 0
            if fall_s is None:
                if body_contact:
                    fall_s, fall_reason = t, "pelvis/torso/head-floor contact"
                elif low_frames >= round(LOW_HEIGHT_HOLD_SEC / self.step_dt):
                    fall_s, fall_reason = t, "pelvis below 0.42 m for 0.10 s"
            samples.append((t, height, tilt, tracking, *feet, float(force_body[1]), body_contact))
            if save_states:
                frame_states.append((d.qpos.copy(), d.qvel.copy()))
            if tick == end_tick:
                break
            # ROBOTIS runtime uses raw previous action, policy-order joints, and the
            # first two columns of the torso anchor matrix flattened in row order.
            obs = np.concatenate((self.ref_q[tick], self.ref_dq[tick], anchor,
                                  d.sensordata[self.gyro], q - self.nominal, dq, last))
            last = self.session.run(["actions"], {"obs": obs[None].astype(np.float32)})[0][0]
            target = self.action_offset + self.action_scale * last
            d.ctrl[self.actuators] = self.kp * target
            for _ in range(self.substeps):
                mj.mj_step(self.model, d)
            # Synchronize state-derived contact/IMU data with the policy tick.
            mj.mj_forward(self.model, d)
            if not np.all(np.isfinite(d.qpos)):
                raise RuntimeError(f"Nonfinite physics state at {t + self.step_dt:.2f} s")
        return Trial(samples, fall_s, fall_reason, frame_states)


def support_label(left, right):
    if left >= SUPPORT_N and right >= SUPPORT_N:
        return "double"
    if left >= SUPPORT_N:
        return "left"
    if right >= SUPPORT_N:
        return "right"
    return "unloaded"

