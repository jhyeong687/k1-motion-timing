"""Scheduled timing transfer on public ProtoMotions G1 ONNX, with exact branch replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import mujoco as mj
import numpy as np
import onnxruntime as ort

from contact_study import OUT, C, contact_runs, write_json
from robotis import conjugate, product, support_label, yaw_quat
from run import CFG, digest, scenes
from sim import STATE, TrialMonitor, clock_shape, yaw

UPSTREAM = "ad3be4df7d0841c30d2cb1e26d2a60262ce43b6d"
ONNX = "data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models/unified_pipeline.onnx"
MOTION_SET = "data/motion_for_trackers/g1_bones_seed_mini.pt"
EXAMPLES = "data/g1-kimodo-generated/proto"
PLAN = {
    "seed": 2026120785, "scenes": 4, "doses_m_s": [1.3,1.7],
    "directions_deg": [0,90,180,270],
    "controls": [[0,0],[60,-40],[60,40],[80,40]],
    "candidates": ["jumpjack","high5","wave","library-0","library-1","library-2",
                   "library-3","library-4","library-5","library-6","library-7","library-8"],
    "eligible_motions": 6, "motions_seen_in_development": ["walk","dance"],
    "clean_terminal_gate": "All four unpushed scenes complete without trunk fall and end on the reference",
    "sample": "three equally spaced duration anchors plus up to three persistent contact events",
}


@dataclass
class State:
    integration: np.ndarray
    feedback: object
    prev_pd: object
    prev_prev_pd: object


def rotation_align(data, refs, index):
    delta = product(data.xquat[index+1],conjugate(refs["body_rot"][index, [3,0,1,2]]))
    return yaw_quat(yaw(delta))


class G1:
    def __init__(self, repository, label, scene):
        for path in (repository,):
            if str(path) not in sys.path:
                sys.path.insert(0,str(path))
        from deployment.contract import DeploymentContract
        from deployment.motion_utils import MotionPlayer
        from deployment.test_tracker_mujoco import load_mujoco_model, set_initial_pose
        from deployment.tracker_inputs import (ActionFeedback, align_future_motion_refs,
                                               build_tracker_onnx_inputs, init_tracker_alignment)

        self.align_future = align_future_motion_refs
        self.make_inputs = build_tracker_onnx_inputs
        self.init_alignment = init_tracker_alignment
        self.cfg = CFG
        self.sim = self
        self.return_time = .48
        path = repository/ONNX
        self.contract = DeploymentContract.from_yaml(str(path.with_suffix(".yaml")))
        robot = self.contract.robot
        control = self.contract.control
        self.physics_dt = self.contract.timing.physics_dt
        self.step_dt = self.contract.timing.control_dt
        self.substeps = self.contract.timing.decimation
        self.model,self.data = load_mujoco_model(robot.mjcf_path,control.stiffness,
                                                 control.damping,self.physics_dt)
        assert tuple(self.model.joint(k).name for k in range(1,self.model.njnt)) == tuple(robot.joint_names)
        self.subtree = self.model.body("pelvis").id
        self.torso = self.model.body("torso_link").id
        self.floor = next(i for i in range(self.model.ngeom) if self.model.geom_type[i] == mj.mjtGeom.mjGEOM_PLANE)
        self.feet = tuple(self.model.body(f"{side}_ankle_roll_link").id for side in ("left","right"))
        self.trunk_geoms = np.isin(self.model.geom_bodyid, [self.subtree,self.torso,self.model.body("head").id])
        self.foot_geoms = np.isin(self.model.geom_bodyid, self.feet)
        self.anchor_idx = robot.anchor_body_index
        self.root_idx = robot.root_body_index
        _, friction, roll, pitch = scene
        self.model.geom_friction[self.foot_geoms | (np.arange(self.model.ngeom)==self.floor),0] *= friction
        for index in range(self.model.npair):
            ids = (self.model.pair_geom1[index], self.model.pair_geom2[index])
            if self.floor in ids and any(self.foot_geoms[g] for g in ids if g!=self.floor):
                self.model.pair_friction[index,:2] *= friction
        self.offsets = np.array(self.contract.motion.future_step_indices)
        self.motion_label = label
        file = repository/MOTION_SET if label.startswith("library-") else repository/EXAMPLES/f"output_{label}.motion"
        index = int(label.split("-")[1]) if label.startswith("library-") else 0
        self.player = MotionPlayer(str(file), motion_index=index, control_dt=self.step_dt)
        self.motion = {key:np.asarray([self.player.get_state_at_frame(i)[key] for i in range(self.player.total_frames)])
                       for key in self.player.get_state_at_frame(0)}
        self.total_frames = self.player.total_frames
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.output_names = [o.name for o in self.session.get_outputs()]
        entries = [spec for spec in self.contract.inputs if spec.history is not None]
        if len(entries)!=1 or entries[0].history.first_action_lag!=1 or entries[0].history.slots!=1:
            raise ValueError("Pin this adapter to the official one-sample action-history contract")
        self.feedback_spec = entries[0]
        self.feedback = ActionFeedback.from_history_spec(
            entries[0], len(robot.joint_names), pd_action_offset=control.pd_action_offset)
        self.prev_pd = self.prev_prev_pd = None
        self.nstate = mj.mj_stateSize(self.model,STATE)
        set_initial_pose(self.model,self.data,self.player)
        tilt = np.array([1.,0,0,0])
        for i, degrees in enumerate((roll,pitch),1):
            q = np.zeros(4)
            q[0] = math.cos(math.radians(degrees)/2)
            q[i] = math.sin(math.radians(degrees)/2)
            tilt = product(q, tilt)
        self.data.qpos[3:7] = product(tilt,self.data.qpos[3:7])
        mj.mj_forward(self.model,self.data)
        initial = self.player.get_state_at_frame(0)
        self.alignment = self.init_alignment(
            robot_anchor_pos=self.data.xpos[self.anchor_idx+1],
            robot_anchor_rot=self.data.xquat[self.anchor_idx+1,[1,2,3,0]],
            motion_anchor_pos=initial["body_pos"][self.anchor_idx],
            motion_anchor_rot=initial["body_rot"][self.anchor_idx])
        self.heading = rotation_align(self.data,initial,self.anchor_idx)
        self.wrench = np.empty(6)
        self.ref_standard = [self.align_future(self.reference(i,1.),self.alignment)
                             for i in range(self.total_frames)]
        self.initial = self.snapshot()

    def snapshot(self):
        state = np.empty(self.nstate)
        mj.mj_getState(self.model,self.data,state,STATE)
        return State(state,self.feedback.as_input()[0].copy(),self.prev_pd,self.prev_prev_pd)

    def restore(self,state):
        mj.mj_resetData(self.model,self.data)
        mj.mj_setState(self.model,self.data,state.integration,STATE)
        mj.mj_forward(self.model,self.data)
        mj.mj_setState(self.model,self.data,state.integration,STATE)
        self.feedback.record(state.feedback)
        self.prev_pd, self.prev_prev_pd = state.prev_pd,state.prev_prev_pd

    def reference(self, frame, speed):
        sample = np.clip(frame+self.offsets,0,self.total_frames-1)
        lower = np.floor(sample).astype(int)
        upper = np.minimum(lower+1,self.total_frames-1)
        alpha = sample-lower
        reference = {}
        for key, trajectory in self.motion.items():
            left, right = trajectory[lower],trajectory[upper]
            if key == "body_rot":
                right = np.where((left*right).sum(axis=-1,keepdims=True)>=0.,right,-right)
            weight = alpha.reshape((-1,)+(1,)*(left.ndim-1))
            value = (1-weight)*left + weight*right
            if key == "body_rot":
                value /= np.linalg.norm(value,axis=-1,keepdims=True)
            if key in ("dof_vel","body_vel","body_ang_vel"):
                value *= speed
            reference[key] = value.astype(np.float32)
        return reference

    def step(self,frame,displacement,rate,wrench,monitor):
        ref = self.ref_standard[frame] if displacement==0. and rate==0. else self.align_future(
            self.reference(frame+displacement/self.step_dt, 1.+rate),self.alignment)
        data = self.data
        model = self.model
        inputs = self.make_inputs(self.contract, dof_pos=data.qpos[7:].astype(np.float32),
                                  dof_vel=data.qvel[6:].astype(np.float32),
                                  anchor_rot=data.xquat[self.anchor_idx+1,[1,2,3,0]].astype(np.float32),
                                  root_local_ang_vel=data.qvel[3:6].astype(np.float32),future_refs=ref,
                                  action_histories={self.feedback_spec.key:self.feedback.as_input()})
        outputs = dict(zip(self.output_names,self.session.run(self.output_names,inputs)))
        targets = outputs["joint_pos_targets"].reshape(-1).copy()
        self.feedback.record(outputs[self.feedback.output_name])
        max_accel = self.contract.control.pd_target_max_accel
        if max_accel is not None and self.prev_prev_pd is not None:
            delta = self.prev_pd-self.prev_prev_pd
            targets = self.prev_pd + delta + np.clip(targets-self.prev_pd-delta,-max_accel,max_accel)
        self.prev_prev_pd,self.prev_pd = self.prev_pd,targets
        data.ctrl[:] = targets
        data.xfrc_applied[self.torso,:2] = wrench
        for _ in range(self.substeps):
            mj.mj_step(model,data)
            monitor.substep()
        mj.mj_forward(model,data)

    def support(self):
        loads = [0.,0.]
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            if self.floor not in (contact.geom1,contact.geom2) or contact.efc_address < 0:
                continue
            other = contact.geom2 if contact.geom1==self.floor else contact.geom1
            body = self.model.geom_bodyid[other]
            if body in self.feet:
                mj.mj_contactForce(self.model,self.data,i,self.wrench)
                loads[self.feet.index(body)] += max(0.,self.wrench[0])
        return support_label(*loads)

    def measure(self,frame):
        delta = self.data.qpos[7:]-self.motion["dof_pos"][frame]
        joint = float(np.sqrt(np.mean(delta**2)))
        target = product(self.heading,self.motion["body_rot"][frame,self.anchor_idx,[3,0,1,2]])
        error = math.degrees(2*math.acos(min(1.,abs(float(target @ self.data.xquat[self.torso])))))
        return joint,error

    def run(self, onset, direction=0, dose=0., decision_ms=0, offset_ms=0, snapshots=None):
        self.restore(snapshots[onset] if snapshots else self.initial)
        contact = []
        states = []
        mass = float(self.model.body_subtreemass[0])
        heading = yaw(self.data.qpos[3:7])+math.radians(direction)
        pulse = mass*dose/.10*np.array([math.cos(heading),math.sin(heading)])
        monitor = TrialMonitor(self)
        consecutive = 0
        range_start = onset if snapshots else 0
        result = {"rejoin_1500":None,"fall_1500":None}
        for frame in range(range_start,self.total_frames):
            t = frame-range_start
            age = t*self.step_dt-decision_ms/1000.
            amp, speed = clock_shape(age,CFG["ramp_s"],CFG["hold_s"])
            jerr, terr = self.measure(frame)
            stable = (monitor.first_fall_s is None and jerr <= CFG["rejoin_rms_rad"]
                      and terr <= CFG["rejoin_torso_deg"] and (not offset_ms or age >= self.return_time-1e-9))
            consecutive = (consecutive+1) if stable else 0
            if t==75:
                result.update(rejoin_1500=consecutive>=monitor.track_ticks,fall_1500=monitor.first_fall_s is not None)
            if snapshots is None:
                states.append(self.snapshot())
                contact.append(self.support())
            if frame+1<self.total_frames:
                self.step(frame,offset_ms*amp/1000.,offset_ms*speed/1000.,pulse if t<5 else (0.,0.),monitor)
        result.update(terminal_rejoin=consecutive>=monitor.track_ticks,
                      full_fall=monitor.first_fall_s is not None,
                      first_fall_s=monitor.first_fall_s,final_pose_rms_rad=jerr,final_torso_deg=terr)
        return result,states,contact


def anchors(labels):
    first=30
    last=len(labels)-1-75
    if last < first+10:
        return []
    base = [int(x) for x in np.rint(np.linspace(first,last,3))]
    events = [t for t, _, _ in contact_runs(labels,2) if first <= t <= last]
    for t in events:
        if all(abs(t-k)>=7 for k in base):
            base.append(t)
        if len(base)==6:
            break
    return sorted(base)


def group(repo, label, scene, clean_only):
    g1 = G1(repo,label,scene)
    nominal,states,labels = g1.run(0)
    result = {"label":label, "scene":scene[0], "frames":g1.total_frames,
              "clean":nominal,"anchors":anchors(labels),"rows":[]}
    if clean_only or not result["anchors"]:
        return result

    # Restore all controller and simulator state; a zero-push suffix should match
    # the base rollout's terminal geometry, including the action-history input.
    check,*_ = g1.run(result["anchors"][0],snapshots=states)
    for name in ("final_pose_rms_rad","final_torso_deg"):
        if not np.isclose(check[name],nominal[name],atol=1e-10,rtol=0.):
            raise RuntimeError(f"G1 branch did not replay nominal state: {label}: {name}")
    for tick in result["anchors"]:
        for dose in PLAN["doses_m_s"]:
            for direction in PLAN["directions_deg"]:
                outcomes = {f"{decision}:{shift}":g1.run(tick,direction,dose,decision,shift,states)[0]
                            for decision,shift in PLAN["controls"]}
                result["rows"].append({"clip":label,"scene":scene[0],"tick":tick,"support":labels[tick],
                                       "direction":direction,"dose":dose,"outcomes":outcomes})
    return result


def runner(repo, workers, preflight):
    OUT.mkdir(exist_ok=True)
    upstream = subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if upstream != UPSTREAM:
        raise RuntimeError(f"Unexpected ProtoMotions revision {upstream}")
    lock = dict(PLAN,upstream_sha=upstream,source_sha256=digest(Path(__file__)),
                contract_sha256=digest((repo/ONNX).with_suffix(".yaml")),
                onnx_sha256=digest(repo/ONNX),motion_library_sha256=digest(repo/MOTION_SET),
                motion_files_sha256={m:digest(repo/EXAMPLES/f"output_{m}.motion")
                                     for m in ("dance","walk","jumpjack","high5","wave")})
    lock_file = OUT/"g1-lock.json"
    if lock_file.exists() and json.loads(lock_file.read_text()) != lock:
        raise RuntimeError("G1 lock has changed")
    write_json(lock_file,lock)

    jobs = scenes(PLAN["seed"],PLAN["scenes"])
    with ProcessPoolExecutor(max_workers=workers) as executor:
        candidates = PLAN["motions_seen_in_development"] if preflight else PLAN["candidates"]
        nominal = []
        qualified = []
        for label in candidates:
            try:
                currents = [f.result() for f in [executor.submit(group,repo,label,job,True) for job in jobs]]
            except IndexError:
                break
            nominal.extend(currents)
            if all(r["clean"]["terminal_rejoin"] and r["anchors"] for r in currents):
                qualified.append(label)
            print(f"G1 nominal {label}: {sum(r['clean']['terminal_rejoin'] for r in currents)}/{len(jobs)} end in reference",flush=True)
            if len(qualified)==PLAN["eligible_motions"]:
                break
        if preflight:
            write_json(OUT/"g1-preflight.json",nominal)
            return
        write_json(OUT/"g1-selected.json",{"qualified":qualified,"nominal":nominal})
        if not qualified:
            return
        start=time.monotonic()
        pending=[executor.submit(group,repo,label,job,False) for label in qualified for job in jobs]
        done=[]
        for task in pending:
            result=task.result()
            done.extend(result["rows"])
            print(f"G1 tested {result['label']} scene {result['scene']} ({len(done)} cumulative contexts)",flush=True)
    path=OUT/"g1-transfer.jsonl.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as zipped:
        for row in done:
            zipped.write((json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode())
    write_json(OUT/"g1-run.json",{"rows":len(done),"branches":sum(len(r["outcomes"]) for r in done),
                "scenes":len(jobs),"clips":qualified,"runtime_s":round(time.monotonic()-start,2),
                "sha256":digest(path),"scope":"The timing interventions use scheduled push onset in simulation."})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    runner(args.repo.resolve(),args.workers,args.preflight)
