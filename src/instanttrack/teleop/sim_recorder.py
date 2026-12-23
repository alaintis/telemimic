"""Flight recorder for deploy_sim.py: raw PICO packets, every processing stage and the simulated robot.

Same folder format as the hardware recorder (recorder.RunRecorder, read with recorder.load_run), plus:

  ticks (50 Hz)   timing, teleop state, raw sticks/triggers, policy input/output, joints and torques, pelvis pose and speed, where the head and
                  wrists really are, foot and hand contact forces, hand inputs/targets/positions
  frames          every PICO packet whose per-device counter changed (also the ones the stream rejects)
  events.jsonl    state and link changes, terminal commands, falls, video start
  console.log     everything the script printed, with monotonic time stamps
  video.mp4       optional screen capture (--record-video), started at the "video" event time

All times are time.monotonic() seconds; meta.json has the matching wall-clock time.
"""
from __future__ import annotations

import hashlib
import io
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from ..g1.drives import G1_JOINT_NAMES
from .recorder import LINKS, RunRecorder

STATES = {"waiting": 0, "standing": 1, "live": 2, "paused": 3}
POINTS = (("torso_link", (0.0, 0.0, 0.40)), ("left_wrist_yaw_link", (0.10, 0.0, 0.0)),
          ("right_wrist_yaw_link", (0.10, 0.0, 0.0)))  # head, left wrist, right wrist
STICKS_RAW = ("left_x", "left_y", "right_x", "right_y", "left_trigger", "right_trigger", "left_grip", "right_grip")
TOUCH = ("left_hand", "right_hand", "other_robot_body", "self_contact")
FALL_Z, UP_Z = 0.45, 0.60


def tick_spec(goal_width, n_hand=14):
    f4 = lambda *shape: ("f4", shape)
    return {
        # time and teleop state
        "t": ("f8", ()), "sim_time": ("f8", ()), "late_ms": f4(), "tick_ms": f4(), "policy_ms": f4(), "sync_ms": f4(),
        "state": ("u1", ()), "link": ("u1", ()), "weight": f4(), "buttons": ("u1", ()), "pico_age_ms": f4(),
        # raw operator controls, then the human goal and root that went into the policy
        "sticks_raw": f4(len(STICKS_RAW)), "goal": f4(goal_width), "root": f4(9),
        # policy and robot
        "obs": f4(99), "action": f4(29), "target": f4(29), "q": f4(29), "dq": f4(29), "tau": f4(29),
        "pelvis_pos": f4(3), "pelvis_quat": f4(4), "pelvis_vel": f4(6),
        "tracked_pos": f4(3, 3), "tracked_rot": f4(3, 3, 3), "feet_pos": f4(2, 3), "foot_force": f4(2),
        "touch": f4(len(TOUCH)),
        # hands
        "hand_input": f4(2), "hand_target": f4(n_hand), "hand_q": f4(n_hand),
    }


FRAME_BODY = {"rx": ("f8", ()), "stamp": ("i8", ()), "body": ("f4", (24, 7))}


class _Tee(io.TextIOBase):
    """Pass prints through unchanged and copy each line, time-stamped, to console.log."""

    def __init__(self, stream, path):
        self.stream, self.file, self.pending = stream, open(path, "a", buffering=1), ""

    def write(self, text):
        self.stream.write(text)
        try:
            self.pending += text
            *lines, self.pending = self.pending.split("\n")
            for line in lines:
                self.file.write(f"{time.monotonic():.3f} {line}\n")
        except Exception:
            pass
        return len(text)

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return self.stream.isatty()

    def fileno(self):
        return self.stream.fileno()

    def close_copy(self):
        if self.pending:
            self.file.write(f"{time.monotonic():.3f} {self.pending}\n")
        self.file.close()


def _sha256(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def _git(root):
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return None
    diff = run("diff", "HEAD")
    return {"commit": run("rev-parse", "HEAD"), "branch": run("branch", "--show-current"),
            "dirty": (run("status", "--porcelain") or "").splitlines(),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None}, diff


def _video_command(directory):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None, "no ffmpeg (apt install ffmpeg, or pip install imageio-ffmpeg)"
    import os
    display = os.environ.get("DISPLAY")
    if not display:
        return None, "no DISPLAY"
    size = None
    try:
        info = subprocess.run(["xwininfo", "-root"], capture_output=True, text=True, timeout=3).stdout
        w = int(next(l for l in info.splitlines() if "Width:" in l).split()[-1])
        h = int(next(l for l in info.splitlines() if "Height:" in l).split()[-1])
        size = f"{w}x{h}"
    except Exception:
        pass
    cmd = [ffmpeg, "-loglevel", "error", "-f", "x11grab", "-framerate", "15"]
    if size:
        cmd += ["-video_size", size]
    cmd += ["-i", display, "-vf", "scale=1280:-2", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-pix_fmt", "yuv420p", str(directory / "video.mp4")]
    return cmd, None


class SimRunLogger:
    """Records one deploy_sim.py session. Never raises into the control loop; on errors it stops recording."""

    def __init__(self, recorder, sim, ctl, stream, sdk, tee):
        self.rec, self.sim, self.ctl, self.stream, self.sdk, self.tee = (
            recorder, sim, ctl, stream, sdk, tee)
        self.directory = recorder.directory
        m = sim.model
        self.pelvis = m.body("pelvis").id
        self.points = [(m.body(name).id, np.array(offset)) for name, offset in POINTS] if all(
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) >= 0 for name, _ in POINTS) else None
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")]
        # Body classes: -1 not robot, 0/1 left/right foot, 2/3 left/right hand (wrist and below), 4 other robot body.
        root = m.body_rootid[self.pelvis]
        cls = np.full(m.nbody, -1, np.int8)
        for b in range(m.nbody):
            if m.body_rootid[b] != root:
                continue
            cls[b], a = 4, b
            while a > 0:
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, a) or ""
                if a in self.feet:
                    cls[b] = self.feet.index(a)
                    break
                if name.startswith(("left_wrist", "left_hand")):
                    cls[b] = 2
                    break
                if name.startswith(("right_wrist", "right_hand")):
                    cls[b] = 3
                    break
                a = m.body_parentid[a]
        self.geom_class = cls[m.geom_bodyid]
        self._steps = -1
        self._force = np.zeros(6)
        self.last_state = self.last_link = None
        self.fallen = False
        self.video = None
        self.error = None

    # ---------------------------------------------------------------- creation
    @classmethod
    def create(cls, args, root, sim, ctl, stream, sdk, sides):
        meta = {"launcher": "deploy_sim.py", "argv": sys.argv, "args": {k: str(v) for k, v in vars(args).items()},
                "started": time.time(), "started_monotonic": time.monotonic(),
                "python": platform.python_version(), "mujoco": mujoco.__version__,
                "actor": str(args.actor), "actor_sha256": _sha256(args.actor),
                "scene": str(args.scene), "scene_sha256": _sha256(args.scene), "actor_mode": sim.actor_mode,
                "goal_input": sim.goal_input_name, "plant": args.plant,
                "hands": list(sides), "hand_input": args.hand_input,
                "joint_names": list(G1_JOINT_NAMES), "default_q": sim.q0.tolist(), "action_scale": sim.scale.tolist(),
                "timestep": float(sim.model.opt.timestep), "states": STATES, "links": LINKS,
                "sticks_raw": STICKS_RAW, "touch": TOUCH,
                "tracked_points": [n for n, _ in POINTS]}
        git, diff = _git(root)
        meta["git"] = git
        goal_width = next(int(i.shape[1]) for i in sim.actor.get_inputs() if i.name == sim.goal_input_name)
        recorder = RunRecorder.create(Path(args.record_dir).expanduser(), args.label, meta,
                                      tick_spec=tick_spec(goal_width), frame_spec=FRAME_BODY)
        if recorder is None:
            return None
        if diff:
            (recorder.directory / "git.diff").write_text(diff)
        tee = None
        try:
            tee = _Tee(sys.stdout, recorder.directory / "console.log")
            sys.stdout = tee
        except Exception:
            tee = None
        logger = cls(recorder, sim, ctl, stream, sdk, tee)
        stream.on_frame = recorder.frame
        if args.record_video:
            logger.start_video()
        return logger

    def start_video(self):
        cmd, why = _video_command(self.directory)
        if cmd is None:
            print(f"Video recording off: {why}", flush=True)
            return
        try:
            self.video = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                          stderr=open(self.directory / "video.log", "w"), start_new_session=True)
            self.rec.event(time.monotonic(), "video started")
        except Exception as exc:
            print(f"Video recording off: {exc}", flush=True)

    # ---------------------------------------------------------------- per tick
    def event(self, text):
        self.rec.event(time.monotonic(), text)

    def _sdk(self, name, default=np.nan):
        try:
            return getattr(self.sdk, name)()
        except Exception:
            return default

    def _touch(self):
        m, d = self.sim.model, self.sim.data
        foot, touch = np.zeros(2), np.zeros(len(TOUCH))
        n = d.ncon
        if n == 0:
            return foot, touch
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        c1, c2 = self.geom_class[g1], self.geom_class[g2]
        for i in np.flatnonzero((c1 >= 0) | (c2 >= 0)):
            mujoco.mj_contactForce(m, d, int(i), self._force)
            f = abs(self._force[0])
            a, b = int(c1[i]), int(c2[i])
            if a >= 0 and b >= 0:
                touch[3] += f
                continue
            c = max(a, b)
            if c < 2:
                foot[c] += f
            elif c < 4:
                touch[c - 2] += f
            else:
                touch[2] += f
        return foot, touch

    def tick(self, now, late_ms, tick_ms, sync_ms, buttons, hand_inputs, command=None):
        if self.rec is None:
            return
        try:
            self._tick(now, late_ms, tick_ms, sync_ms, buttons, hand_inputs, command)
        except Exception as exc:  # recording must never stop the session
            self.error = repr(exc)
            print(f"Run recording stopped: {exc!r}", flush=True)
            self.close()

    def _tick(self, now, late_ms, tick_ms, sync_ms, buttons, hand_inputs, command):
        sim, ctl, d = self.sim, self.ctl, self.sim.data
        state = getattr(ctl, "state", "waiting")
        link = "lost" if ctl.guard.lost else "hold" if ctl.guard.gap else "follow" if state == "live" else "off"
        weight = getattr(ctl, "weight", np.nan)
        if command:
            self.event(f"command {command}")
        if state != self.last_state:
            self.event(f"state {self.last_state} -> {state}")
            self.last_state = state
        if link != self.last_link:
            self.event(f"link {self.last_link} -> {link}")
            self.last_link = link
        z = float(d.qpos[2])
        if not self.fallen and z < FALL_Z:
            self.fallen = True
            self.event(f"fall: pelvis height {z:.2f} m")
        elif self.fallen and z > UP_Z:
            self.fallen = False
            self.event(f"upright again: pelvis height {z:.2f} m")

        la, ra = self._sdk("get_left_axis", (np.nan, np.nan)), self._sdk("get_right_axis", (np.nan, np.nan))
        sticks = [la[0], la[1], ra[0], ra[1], self._sdk("get_left_trigger"), self._sdk("get_right_trigger"),
                  self._sdk("get_left_grip"), self._sdk("get_right_grip")]
        last_rx = getattr(self.stream, "last_rx", None)

        pelvis = d.body("pelvis")
        R = pelvis.xmat.reshape(3, 3)
        tracked_pos = tracked_rot = None
        if self.points:
            tracked_pos, tracked_rot = np.empty((3, 3)), np.empty((3, 3, 3))
            for k, (b, offset) in enumerate(self.points):
                rb = d.xmat[b].reshape(3, 3)
                tracked_pos[k] = R.T @ (d.xpos[b] + rb @ offset - pelvis.xpos)
                tracked_rot[k] = R.T @ rb
        foot, touch = self._touch()

        hand_in = np.full(2, np.nan)
        if hand_inputs:
            hand_in = [np.nan if hand_inputs.get(s) is None else hand_inputs[s] for s in ("left", "right")]
        hand_target, hand_q = np.full(14, np.nan), np.full(14, np.nan)
        measured = sim.hand_positions()
        for k, side in enumerate(("left", "right")):
            cmd = getattr(ctl, "last_hand_commands", {}).get(side)
            if cmd is not None and cmd.active:
                hand_target[7 * k:7 * k + 7] = cmd.q
            if side in measured:
                hand_q[7 * k:7 * k + 7] = measured[side]

        ran = sim.steps != self._steps and sim.last_goal is not None
        self._steps = sim.steps
        self.rec.tick(
            t=now, sim_time=d.time, late_ms=late_ms, tick_ms=tick_ms, policy_ms=sim.last_policy_ms if ran else None,
            sync_ms=sync_ms, state=STATES.get(state, 255), link=LINKS.get(link, 255), weight=weight,
            buttons=sum(1 << i for i, k in enumerate("ABXY") if k in buttons),
            pico_age_ms=None if last_rx is None else 1e3 * (now - last_rx),
            sticks_raw=sticks,
            goal=sim.last_goal if ran else None, root=sim.last_root.ravel() if ran else None,
            obs=sim.history[-1] if ran else None, action=sim.previous if ran else None,
            target=sim.q0 + sim.scale * sim.previous if ran else None,
            q=d.qpos[sim.qa], dq=d.qvel[sim.va], tau=d.qfrc_actuator[sim.va],
            pelvis_pos=pelvis.xpos, pelvis_quat=d.qpos[3:7], pelvis_vel=d.qvel[:6],
            tracked_pos=tracked_pos, tracked_rot=tracked_rot,
            feet_pos=np.array([d.xpos[f] for f in self.feet]) if min(self.feet) >= 0 else None,
            foot_force=foot, touch=touch, hand_input=hand_in, hand_target=hand_target, hand_q=hand_q)

    # ---------------------------------------------------------------- end
    def close(self):
        if self.rec is None:
            return
        rec, self.rec = self.rec, None
        try:
            self.stream.on_frame = None
        except Exception:
            pass
        if self.video is not None:
            try:
                self.video.communicate(b"q", timeout=5)
            except Exception:
                self.video.kill()
        if self.tee is not None and sys.stdout is self.tee:
            sys.stdout = self.tee.stream
        if self.error:
            rec.event(time.monotonic(), f"recorder error: {self.error}")
        rec.close()
        if self.tee is not None:
            self.tee.close_copy()
