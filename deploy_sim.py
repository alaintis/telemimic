"""Live PICO full-body and Dex3-1 hand teleoperation of the simulated G1.

Connect XRoboToolkit to this PC, enable full-body tracking (headset, controllers and
ankle trackers) and Send. Stand upright and press A+B+X+Y to calibrate and start.
Release all buttons, then press A+X to follow the operator. In scenes with Dex3-1 hands,
the left/right index-finger triggers close the matching hand proportionally. Press A+X
again (or during a PICO dropout) to hold the current body pose and hand grasp.

Adapted from deploy_sim.py in ETH Robotics Club InstantTrack at 118a2b6, limited to the
full-body SMPL policy.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from instanttrack.g1.drives import DEFAULT_JOINT_POS, G1_JOINT_NAMES, _kd, _kp, action_scale, motor_of
from instanttrack.g1_edu_zero.plant import CURVES, FAMILY, KD, KP, motor_torque, transmission
from instanttrack.teleop.dropout import DropoutGuard, blend_to_live
from instanttrack.teleop.hands import (DEX3_EFFORT, DEX3_KD, DEX3_KP, DEX3_MOTORS, HAND_INPUT_SOURCES, OPEN_POSE,
                                       HandController, parse_hand_sides, read_pico_hand_inputs)
from instanttrack.teleop.pico_smpl import PicoSmplStream, hold_at_heading
from instanttrack.teleop.sim_recorder import SimRunLogger

HAND_HOLDING_FRICTION_NM = 0.01
DEFAULT_ACTOR = ROOT / "policies/g1/edu-010659/actor.onnx"
DEFAULT_SCENE = ROOT / "data/g1_description/g1_29dof.xml"
PLANTS = ("g1_edu_zero", "g1_edu", "ideal")
GRAVITY = 9.81


def _add_floor_reference_tapes(spec: mujoco.MjSpec) -> None:
    """Add visual-only 1 m neon-green floor tape strips (zero collision) for clear motion reference."""
    for x in range(-6, 16):
        tape = spec.worldbody.add_geom()
        tape.name = f"ref_tape_x_{x}"
        tape.type = mujoco.mjtGeom.mjGEOM_BOX
        half_w = 0.028 if x == 0 else 0.020
        tape.size = [half_w, 1.0, 0.0015]
        tape.pos = [float(x), 0.0, 0.0015]
        tape.rgba = [0.20, 1.0, 0.60, 1.0] if x == 0 else [0.12, 0.92, 0.52, 1.0]
        tape.contype = 0
        tape.conaffinity = 0
    # Subtle side lane markers every 2 m along Y = +/-2 m so strafing/turning also has clear reference.
    for x in range(-6, 16, 2):
        for side, y in (("l", 2.0), ("r", -2.0)):
            tick = spec.worldbody.add_geom()
            tick.name = f"ref_tape_side_{side}_{x}"
            tick.type = mujoco.mjtGeom.mjGEOM_BOX
            tick.size = [0.018, 0.45, 0.0015]
            tick.pos = [float(x), y, 0.0015]
            tick.rgba = [0.10, 0.85, 0.48, 0.9]
            tick.contype = 0
            tick.conaffinity = 0


def _load_scene_model(scene: Path) -> mujoco.MjModel:
    """Load a G1 scene XML; add checkerboard floor, 1 m green reference tapes, and actuators as needed."""
    m = mujoco.MjModel.from_xml_path(str(scene))
    has_plane = any(m.geom_bodyid[i] == 0 and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE for i in range(m.ngeom))
    has_motors = all(len(np.flatnonzero(m.actuator_trnid[:, 0] == m.joint(n).id)) == 1 for n in G1_JOINT_NAMES)
    spec = mujoco.MjSpec.from_file(str(scene))
    if not has_plane:
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.contype, geom.conaffinity = 0, 1
        tex = spec.add_texture()
        tex.name = "ref_floor_tex"
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
        tex.rgb1 = [0.16, 0.20, 0.25]
        tex.rgb2 = [0.25, 0.30, 0.36]
        tex.width = 512
        tex.height = 512
        mat = spec.add_material()
        mat.name = "ref_floor_mat"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ref_floor_tex"
        mat.texrepeat = [1.0, 1.0]
        mat.texuniform = True
        mat.reflectance = 0.08
        floor = spec.worldbody.add_geom()
        floor.name = "floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [0.0, 0.0, 0.05]
        floor.material = "ref_floor_mat"
        floor.contype = 1
        floor.conaffinity = 1
        floor.friction = [1.0, 0.005, 0.0001]
    _add_floor_reference_tapes(spec)
    if not has_motors:
        existing = {a.target for a in spec.actuators}
        for name in G1_JOINT_NAMES:
            if name not in existing:
                act = spec.add_actuator()
                act.name = name
                act.trntype = mujoco.mjtTrn.mjTRN_JOINT
                act.target = name
    return spec.compile()


class EduPlant:
    """The G1 EDU fine-tuning plant (instanttrack.g1_edu_zero) for plain MuJoCo:
    explicit PD with Unitree torque-speed curves, shaft friction and the ankle/waist differential linkages every
    5 ms physics step, optional fixed command delay, and the sensing chain (10 ms joint-velocity and IMU low-pass,
    1 s complementary tilt estimate from the pelvis IMU). Mirrors g1_edu_zero_constants.py and sensing.ObsPipeline
    (evaluation conditions: no noise, tilt or gyro bias)."""

    LOWPASS_TAU, TILT_TAU, QD_TAU = 0.010, 1.0, 0.010

    def __init__(self, sim, name):
        m, d = sim.model, sim.data
        self.sim, self.dt = sim, m.opt.timestep
        self.delay_steps = 2 if name == "g1_edu" else 0  # 10 ms command delay; g1_edu_zero: none (as 10,659)
        self.kp, self.kd = torch.tensor(KP, dtype=torch.float64), torch.tensor(KD, dtype=torch.float64)
        self.curves = torch.tensor([CURVES[FAMILY[motor_of(n)[2]]] for n in G1_JOINT_NAMES], dtype=torch.float64).T
        D, inv = transmission("cpu")
        self.D, self.inv = D.double(), inv.double()
        # Torque motors; clipping and friction are explicit (as g1_edu's _spec: no joint damping/frictionloss).
        m.actuator_biastype[sim.motors] = mujoco.mjtBias.mjBIAS_NONE
        m.actuator_gainprm[sim.motors, 0] = 1.0
        m.actuator_biasprm[sim.motors, :3] = 0.0
        m.actuator_forcelimited[sim.motors] = False
        m.dof_damping[sim.va] = 0.0
        m.dof_frictionloss[sim.va] = 0.0
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "imu_in_pelvis")
        self.imu_pos = m.site_pos[sid].copy() if sid >= 0 else np.array([0.04525, 0.0, -0.08339])  # URDF mount
        self.target = self.prev_target = None
        self.reset()

    def _imu(self):
        d = self.sim.data
        R = d.body("pelvis").xmat.reshape(3, 3).copy()
        return R, d.qvel[0:3].copy(), R @ d.qvel[3:6]

    def reset(self):
        d = self.sim.data
        R, v, w = self._imu()
        self.state = (v, w)
        self.qd_f = d.qvel[self.sim.va].copy()
        self.g_hat = R[2].copy()
        self.w_f = d.qvel[3:6].copy()
        self.a_f = R.T @ np.array([0.0, 0.0, GRAVITY])

    def set_target(self, q_target):
        self.prev_target = q_target if self.target is None else self.target
        self.target = q_target

    def physics_step(self, i):
        sim, d = self.sim, self.sim.data
        tgt = self.prev_target if i < self.delay_steps else self.target
        q, qd = torch.from_numpy(d.qpos[sim.qa]), torch.from_numpy(d.qvel[sim.va])
        demand = self.kp * (torch.from_numpy(tgt) - q) - self.kd * qd
        shaft, _ = motor_torque(demand @ self.inv, qd @ self.D.T, self.curves)
        d.ctrl[sim.motors] = (shaft @ self.D).numpy()
        mujoco.mj_step(sim.model, d)
        self._filters()

    def _filters(self):
        d, dt = self.sim.data, self.dt
        k_qd = 1.0 - np.exp(-dt / self.QD_TAU)
        self.qd_f += k_qd * (d.qvel[self.sim.va] - self.qd_f)
        R, v1, w1 = self._imu()
        v0, w0 = self.state
        self.state = (v1, w1)
        r = R @ self.imu_pos
        acc = (v1 - v0) / dt + np.cross((w1 - w0) / dt, r) + np.cross(w1, np.cross(w1, r)) + np.array([0.0, 0.0, GRAVITY])
        gyro, accel = R.T @ w1, R.T @ acc  # IMU frame = pelvis frame (mount without rotation)
        k_lp, k_tilt = 1.0 - np.exp(-dt / self.LOWPASS_TAU), 1.0 - np.exp(-dt / self.TILT_TAU)
        self.w_f += k_lp * (gyro - self.w_f)
        self.a_f += k_lp * (accel - self.a_f)
        g = self.g_hat - np.cross(self.w_f, self.g_hat) * dt
        g = g + k_tilt * (self.a_f / max(np.linalg.norm(self.a_f), 1e-9) - g)
        self.g_hat = g / max(np.linalg.norm(g), 1e-9)

    def attitude(self):
        """Estimated pelvis attitude: the true rotation corrected so its up direction is the tilt estimate."""
        R = self.sim.data.body("pelvis").xmat.reshape(3, 3)
        a, b = self.g_hat, R[2]
        v, c = np.cross(a, b), float(a @ b)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return R @ (np.eye(3) + K + K @ K / max(1.0 + c, 1e-6))


class Simulation:
    def __init__(self, actor, scene, plant="g1_edu_zero"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.actor = ort.InferenceSession(str(actor), options, providers=["CPUExecutionProvider"])
        shapes = {i.name: i.shape for i in self.actor.get_inputs()}
        if shapes != {"obs_history": [1, 10, 99], "human_goal": [1, 390]}:
            raise ValueError(f"Expected a full-body G1 SMPL actor (390-value human goal); input shapes were {shapes}")
        self.actor_mode, self.goal_input_name = "smpl", "human_goal"
        self.model = m = _load_scene_model(Path(scene))
        self.data = d = mujoco.MjData(m)
        joints = np.array([m.joint(name).id for name in G1_JOINT_NAMES])
        self.qa = m.jnt_qposadr[joints]
        self.va = m.jnt_dofadr[joints]
        self.motors = [int(np.flatnonzero(m.actuator_trnid[:, 0] == j).item()) for j in joints]
        self.q0 = np.array([next((v for p, v in DEFAULT_JOINT_POS.items() if re.fullmatch(p, name)), 0.)
                            for name in G1_JOINT_NAMES])
        effort, _, arm = np.array([motor_of(n) for n in G1_JOINT_NAMES]).T
        kp = _kp(arm)
        kd = _kd(arm)
        self.scale = np.array([action_scale(n) for n in G1_JOINT_NAMES])
        # Convert the scene's unit-gear torque motors to implicit training PD drives.
        m.opt.timestep = .005
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.dof_armature[self.va] = arm
        m.actuator_biastype[self.motors] = mujoco.mjtBias.mjBIAS_AFFINE
        m.actuator_gainprm[self.motors, 0] = kp
        m.actuator_biasprm[self.motors, 1] = -kp
        m.actuator_biasprm[self.motors, 2] = -kd
        m.actuator_ctrllimited[self.motors] = False
        m.actuator_forcelimited[self.motors] = True
        m.actuator_forcerange[self.motors] = np.column_stack((-effort, effort))
        # Optional Dex3-1 hand joints when present in the scene MJCF.
        self.hand_qa = {}
        self.hand_va = {}
        self.hand_motors = {}
        for side, names in DEX3_MOTORS.items():
            ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name) for name in names]
            if all(j >= 0 for j in ids):
                acts = [int(np.flatnonzero(m.actuator_trnid[:, 0] == j).item()) for j in ids]
                qa = m.jnt_qposadr[ids]
                va = m.jnt_dofadr[ids]
                self.hand_qa[side] = qa
                self.hand_va[side] = va
                self.hand_motors[side] = acts
                m.actuator_biastype[acts] = mujoco.mjtBias.mjBIAS_AFFINE
                m.actuator_gainprm[acts, 0] = DEX3_KP
                m.actuator_biasprm[acts, 1] = -DEX3_KP
                m.actuator_biasprm[acts, 2] = -DEX3_KD
                m.actuator_ctrllimited[acts] = False
                m.actuator_forcelimited[acts] = True
                m.actuator_forcerange[acts] = np.column_stack((-DEX3_EFFORT, DEX3_EFFORT))
                m.dof_frictionloss[va] = HAND_HOLDING_FRICTION_NM
                d.qpos[qa] = OPEN_POSE[side]
                d.ctrl[acts] = OPEN_POSE[side]
        self.has_hands = bool(self.hand_motors)
        d.qpos[2] = .76
        d.qpos[self.qa] = self.q0
        d.ctrl[self.motors] = self.q0
        mujoco.mj_forward(m, d)
        self.previous = np.zeros(29)
        self.history = None
        self.steps, self.last_goal, self.last_root, self.last_policy_ms = 0, None, None, None  # for the run recorder
        if plant not in PLANTS:
            raise ValueError(f"plant must be one of {PLANTS}, got {plant!r}")
        self.plant = None if plant == "ideal" else EduPlant(self, plant)

    def save_start(self):
        """Remember the current state as the one reset_to_start() returns to."""
        d = self.data
        self._start = (d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), d.act.copy(), d.time)

    def reset_to_start(self):
        """Put the robot back where it started, with fresh policy history and sensor filters."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:], d.time = self._start
        mujoco.mj_forward(m, d)
        self.previous = np.zeros(29)
        self.history = None
        if self.plant is not None:
            self.plant.target = self.plant.prev_target = None
            self.plant.reset()

    def heading(self):
        """Pelvis heading (rad) about the vertical."""
        rotation = self.data.body("pelvis").xmat.reshape(3, 3)
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def hand_positions(self):
        """Measured Dex3-1 joint positions in wire slot order for each simulated hand."""
        return {side: self.data.qpos[qa].copy() for side, qa in self.hand_qa.items()}

    def apply_hands(self, hand_commands):
        """Apply HandCommand targets (active implicit PD or passive torque-off) to the model."""
        if not hand_commands or not self.has_hands:
            return
        m, d = self.model, self.data
        for side, cmd in hand_commands.items():
            if side not in self.hand_motors:
                continue
            acts = self.hand_motors[side]
            if cmd.active:
                m.actuator_gainprm[acts, 0] = cmd.kp
                m.actuator_biasprm[acts, 1] = -cmd.kp
                m.actuator_biasprm[acts, 2] = -cmd.kd
                d.ctrl[acts] = cmd.q
            else:
                m.actuator_gainprm[acts, 0] = 0.0
                m.actuator_biasprm[acts, 1] = 0.0
                m.actuator_biasprm[acts, 2] = 0.0
                d.ctrl[acts] = 0.0

    def step(self, goal, human_root, hand_commands=None):
        d = self.data
        if self.plant is None:
            rotation, qd, gyro = d.body("pelvis").xmat.reshape(3, 3), d.qvel[self.va], d.qvel[3:6]
        else:  # filtered sensors and estimated attitude, as the g1_edu training robot observes
            rotation, qd, gyro = self.plant.attitude(), self.plant.qd_f, self.plant.w_f
        obs = np.r_[d.qpos[self.qa] - self.q0, qd, gyro,
                    -rotation[2], self.previous, (rotation.T @ human_root)[:, :2].ravel()]
        if self.history is None:
            self.history = np.tile(obs.astype(np.float32), (10, 1))
        self.history[:-1] = self.history[1:]
        self.history[-1] = obs
        started = time.perf_counter()
        action = self.actor.run(["actions"], {"obs_history": self.history[None], self.goal_input_name: goal})[0]
        self.last_policy_ms = 1e3 * (time.perf_counter() - started)
        self.steps += 1
        self.last_goal, self.last_root = goal, human_root
        if action.shape != (1, 29) or not np.isfinite(action).all():
            raise ValueError(f"Invalid action from G1 {self.actor_mode} actor")
        self.previous = action[0]
        self.apply_hands(hand_commands)
        if self.plant is None:
            d.ctrl[self.motors] = self.q0 + self.scale * self.previous
            mujoco.mj_step(self.model, d, nstep=4)
        else:
            self.plant.set_target(self.q0 + self.scale * self.previous.astype(np.float64))
            for i in range(4):
                self.plant.physics_step(i)


class Teleop:
    def __init__(self, sim, stream, hands=None, dt=0.02):
        self.sim = sim
        self.stream = stream
        self.hands = hands if hands is not None else HandController(sides=tuple(sim.hand_motors))
        self.dt = float(dt)
        self.state = "waiting"
        self.release_required = False
        self.held_pose = None
        self.guard = DropoutGuard()
        self.rejoin = None
        self.last_hand_commands = {}

    def tick(self, buttons, now, command=None, hand_inputs=None):
        if not buttons:
            self.release_required = False
        if command or not self.release_required:
            if self.state == "waiting" and (command == "stand" or buttons == set("ABXY")):
                self.release_required = True
                try:
                    if not self.stream.fresh(now):
                        raise ValueError("waiting for fresh body tracking")
                    self.stream.calibrate()  # simulated pelvis starts at zero yaw
                    _, goal, root = self.stream.sample(now)
                except ValueError as err:
                    print(f"Release buttons and retry: {err}", flush=True)
                    return
                # Freeze the calibrated standing reference at the playback frame.
                frame = goal.numpy().reshape(5, 78)[3].copy()
                frame[72:] = np.eye(3)[:, :2].ravel()
                self.held_pose = np.tile(frame, 5)[None], root.numpy()
                self.guard.reset()
                self.state = "standing"
                print("Standing policy active (hands wide open). Release, then A+X to follow.", flush=True)
            elif self.state != "waiting" and (command == "follow" or buttons == set("AX")):
                self.release_required = True
                rotation = self.sim.data.body("pelvis").xmat.reshape(3, 3)
                heading = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
                if self.state == "live":
                    self.held_pose = hold_at_heading(*self.held_pose, heading)
                    self.guard.reset()
                    self.state = "paused"
                    print("Paused (holding body pose and current hand grasp).", flush=True)
                else:
                    try:
                        self.stream.recenter(heading, now)
                    except ValueError as err:
                        print(f"Release and retry: {err}", flush=True)
                        return
                    self.guard.reset()
                    self.state = "live"
                    print("Following PICO body and hand triggers.", flush=True)

        measured_hands = self.sim.hand_positions()
        if self.state == "waiting":
            self.last_hand_commands = self.hands.step("passive", self.dt, measured=measured_hands)
            return

        if self.state == "standing":
            self.last_hand_commands = self.hands.step("open", self.dt, measured=measured_hands)
            self.sim.step(*self.held_pose, hand_commands=self.last_hand_commands)
            return

        goal, root = self.held_pose
        hand_mode = "hold"
        if self.state == "live" or self.guard.lost:
            mode, weight, message = self.guard.update(self.stream.fresh(now), self.stream.last_rx, now)
            if message:
                print(message, flush=True)
            if mode == "lost":
                self.state = "paused"
                hand_mode = "hold"
            elif mode == "follow":
                if weight == 0.0:
                    self.rejoin = self.held_pose
                _, live_goal, live_root = self.stream.sample(now)
                goal, root = live_goal.numpy(), live_root.numpy()
                if weight < 1.0:
                    goal, root = blend_to_live(*self.rejoin, goal, root, weight)
                frame = goal.reshape(5, 78)[3].copy()
                frame[72:] = np.eye(3)[:, :2].ravel()
                self.held_pose = np.tile(frame, 5)[None], root
                hand_mode = "follow"
            else:
                hand_mode = "hold"

        self.last_hand_commands = self.hands.step(hand_mode, self.dt, inputs=hand_inputs, measured=measured_hands)
        self.sim.step(goal, root, hand_commands=self.last_hand_commands)


def service_ready():
    try:
        with socket.create_connection(("127.0.0.1", 60061), timeout=.2):
            return True
    except OSError:
        return False


@contextmanager
def pc_service(directory):
    if service_ready():
        yield
        return
    env = os.environ.copy()
    env.update(QT_PLUGIN_PATH=str(directory / "plugins"), QT_QML_PATH=str(directory / "qml"))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, (directory, directory / "lib",
                                            directory / "SDK/x64", env.get("LD_LIBRARY_PATH", ""))))
    process = subprocess.Popen([directory / "RoboticsServiceProcess"], cwd=directory, env=env)
    try:
        deadline = time.monotonic() + 10
        while not service_ready():
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("XRoboToolkit PC service failed to start")
            time.sleep(.1)
        yield
    finally:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _apply_fake_terminal_command(line, fake_sdk):
    """Handle interactive hand/dropout test commands when running with --fake-pico."""
    parts = line.split()
    if not parts:
        return None
    verb = parts[0]
    if verb in ("stand", "follow"):
        return verb
    if verb == "open":
        fake_sdk.left_trigger = fake_sdk.right_trigger = 0.0
        fake_sdk.left_grip = fake_sdk.right_grip = 0.0
        print("Fake triggers: left=0.00 right=0.00 (wide open)", flush=True)
    elif verb == "close":
        fake_sdk.left_trigger = fake_sdk.right_trigger = 1.0
        fake_sdk.left_grip = fake_sdk.right_grip = 1.0
        print("Fake triggers: left=1.00 right=1.00 (closed)", flush=True)
    elif verb == "drop":
        fake_sdk.dropped = not fake_sdk.dropped
        print(f"Fake PICO stream {'DROPPED' if fake_sdk.dropped else 'RESTORED'}", flush=True)
    elif verb in ("left", "right", "grab") and len(parts) == 2:
        try:
            val = float(np.clip(float(parts[1]), 0.0, 1.0))
        except ValueError:
            print(f"Expected a number in [0, 1], got {parts[1]!r}", flush=True)
            return None
        if verb in ("left", "grab"):
            fake_sdk.left_trigger = fake_sdk.left_grip = val
        if verb in ("right", "grab"):
            fake_sdk.right_trigger = fake_sdk.right_grip = val
        print(f"Fake triggers: left={fake_sdk.left_trigger:.2f} right={fake_sdk.right_trigger:.2f}", flush=True)
    else:
        print("Commands: stand | follow | left <0..1> | right <0..1> | grab <0..1> | open | close | drop", flush=True)
    return None


@contextmanager
def _sdk_context(args):
    if args.fake_pico:
        from tools.g1_teleop.fake_pico import FakeXrt

        yield FakeXrt(), True
        return
    import xrobotoolkit_sdk as sdk

    with pc_service(args.service_dir.resolve()):
        sdk.init()
        try:
            yield sdk, False
        finally:
            sdk.close()


def reset_to_start(sim, ctl):
    """B+Y / 'reset': robot back to its start pose, teleop back to waiting (press A+B+X+Y again)."""
    sim.reset_to_start()
    ctl.state = "waiting"
    ctl.release_required = True
    ctl.guard.reset()
    print("Reset: robot back at the start. Release, then A+B+X+Y to stand again.", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--actor", type=Path, default=DEFAULT_ACTOR,
                   help="exported full-body G1 ONNX actor (default: the released G1 EDU policy, update 10,659)")
    p.add_argument("--scene", type=Path, default=DEFAULT_SCENE,
                   help="MuJoCo G1 scene (default: the released 29-joint G1). Dex3-1 hand joints are used when present")
    p.add_argument("--plant", choices=PLANTS, default="g1_edu_zero",
                   help="g1_edu_zero: Unitree motor curves, linkages and sensor filters used to fine-tune the EDU policy; "
                        "g1_edu: the same plus a 10 ms command delay; ideal: PD drives used for the base policies")
    p.add_argument("--service-dir", type=Path, default=Path("/opt/apps/roboticsservice"),
                   help="XRoboToolkit PC service folder")
    p.add_argument("--start-standing", action="store_true", help="start the policy once PICO body history is available")
    p.add_argument("--hands", default="left,right", help="enabled Dex3-1 hands: left,right (default), left, right, or none")
    p.add_argument("--hand-input", choices=HAND_INPUT_SOURCES, default="trigger",
                   help="controller analog input for grabbing: trigger (index-finger front, default) or grip")
    p.add_argument("--fake-pico", action="store_true", help="use a synthetic body stream for headset-free testing")
    rec = p.add_argument_group("run recording (on by default)")
    rec.add_argument("--no-record", dest="record", action="store_false", help="do not save this run")
    rec.add_argument("--label", default="", help="short name added to the saved run folder")
    rec.add_argument("--record-dir", type=Path, default=Path.home() / "teleop-runs", help="where runs are saved")
    rec.add_argument("--record-video", action="store_true", help="also screen-record the display with ffmpeg (15 fps)")
    args = p.parse_args(argv)
    if not args.actor.is_file():
        p.error(f"Missing G1 actor {args.actor}. Supply the exported model with --actor PATH.")
    if not args.scene.is_file():
        p.error(f"Missing MuJoCo scene {args.scene}. Supply one with --scene PATH.")
    return args


def main():
    args = parse_args()
    sides = parse_hand_sides(args.hands)
    torch.set_num_threads(1)
    sim = Simulation(args.actor, args.scene, plant=args.plant)
    sim.save_start()
    if sides and not sim.has_hands:
        print(f"Scene {args.scene.name} has no Dex3-1 hand joints; running body only.", flush=True)
        sides = ()
    hands = HandController(sides=sides)
    with _sdk_context(args) as (sdk, is_fake):
        stream = PicoSmplStream(sdk).start()
        ctl = Teleop(sim, stream, hands=hands)
        logger = None  # one recording per teleop stretch: from A+X (follow) until A+X pause, policy off or reset
        try:
            print(__doc__, flush=True)
            print(f"Actor: {args.actor} | Plant: {args.plant} | Scene: {args.scene} | "
                  f"Hands: {', '.join(sides) if sides else 'none'} | Input: {args.hand_input}", flush=True)
            if is_fake:
                print("Fake PICO commands: stand | follow | left <0..1> | right <0..1> | grab <0..1> | open | close | drop",
                      flush=True)
            else:
                print("Terminal commands: stand + Enter starts the policy; follow + Enter toggles live tracking.",
                      flush=True)
            print("A+B+X+Y starts the policy, A+B+X+Y again stops it. Recording runs while following (A+X to A+X).",
                  flush=True)
            print("Reset: Delete in the sim window, B+Y, or reset + Enter.", flush=True)
            reset_held = False
            reset_keys = []
            prev_state, lost_pause = ctl.state, False
            auto_start = args.start_standing
            if auto_start:
                print("Waiting for PICO tracking to start the standing policy.", flush=True)
            window = mujoco.viewer.launch_passive(
                sim.model, sim.data, key_callback=lambda code: reset_keys.append(1) if code == 261 else None)
            with window as viewer:
                viewer.cam.distance = 3
                deadline = time.monotonic()
                while viewer.is_running():
                    late_ms = 1e3 * (time.monotonic() - deadline)
                    buttons = {key for key in "ABXY" if getattr(sdk, f"get_{key}_button")()}
                    hand_inputs = (read_pico_hand_inputs(sdk, args.hand_input) if sides else None)
                    command = None
                    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                        line = sys.stdin.readline().strip().lower()
                        if line in ("reset", "off"):
                            command = line
                        elif is_fake:
                            command = _apply_fake_terminal_command(line, sdk)
                        elif line in ("stand", "follow"):
                            command = line
                    if buttons == set("BY") and not reset_held:
                        command = "reset"
                    reset_held = buttons == set("BY")
                    if reset_keys:
                        reset_keys.clear()
                        command = "reset"
                    if ctl.state != "waiting" and (command == "off" or (
                            buttons == set("ABXY") and not ctl.release_required)):
                        ctl.state, ctl.release_required = "waiting", True
                        command = None  # the state change itself is recorded; no command reaches the controller
                        print("Policy off (robot frozen). A+B+X+Y starts again; Delete / B+Y resets the robot.",
                              flush=True)
                    if command == "reset":
                        with viewer.lock():
                            reset_to_start(sim, ctl)
                        auto_start = args.start_standing
                    now = time.monotonic()
                    if auto_start and ctl.state == "waiting" and stream.frames >= 5 and stream.fresh(now):
                        if stream.last_rx - stream.raw[0][0] >= .2:
                            command = "stand"
                    with viewer.lock():
                        tick_started = time.perf_counter()
                        ctl.tick(buttons, now, command, hand_inputs=hand_inputs)
                        if ctl.state != "waiting":
                            auto_start = False
                        viewer.cam.lookat[:] = sim.data.qpos[:3]
                        tick_ms = 1e3 * (time.perf_counter() - tick_started)
                    sync_started = time.perf_counter()
                    viewer.sync()
                    # A pause caused by lost PICO tracking keeps the recording going; the operator's own A+X pause,
                    # policy off and reset end it.
                    if ctl.state == "paused" and prev_state == "live" and ctl.guard.lost:
                        lost_pause = True
                    elif ctl.state != "paused":
                        lost_pause = False
                    prev_state = ctl.state
                    recording = ctl.state == "live" or lost_pause
                    if args.record and logger is None and recording:
                        logger = SimRunLogger.create(args, ROOT, sim, ctl, stream, sdk, sides)
                    if logger is not None:
                        logger.tick(now, late_ms, tick_ms, 1e3 * (time.perf_counter() - sync_started), buttons,
                                    hand_inputs, command)
                        if not recording:
                            logger.close()
                            logger = None
                    deadline = max(deadline + .02, time.monotonic())
                    time.sleep(max(0, deadline - time.monotonic()))
        finally:
            stream.stop()
            if logger is not None:
                logger.close()


if __name__ == "__main__":
    main()
