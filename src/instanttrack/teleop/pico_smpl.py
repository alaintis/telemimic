"""PICO body tracking (XRoboToolkit) -> the SMPL policy's human input.

Follows SONIC's live PICO path (GR00T-WholeBodyControl 1e1ec4f,
gear_sonic/scripts/pico_manager_thread_server.py: compute_from_body_poses,
process_smpl_joints, torch_transform.compute_human_joints), which is the same
convention smpl.read_human applies to the training data:

1. XRoboToolkit gives 24 body joints in SMPL order, each [x, y, z, qx, qy, qz, qw],
   world Y-up. Joint rotations are turned 180 deg about their own y to SMPL's frames.
2. Forward kinematics on SONIC's neutral SMPL-X skeleton (no body-size fit). Only
   the joint rotations are used; PICO's joint positions are ignored. Joints 22/23
   are the thumb tips (SMPL-X 39/54) rigid on the wrists, not SMPL's hand joints.
3. Root: Y-up -> Z-up (90 deg about x), then SMPL's rest rotation removed.
   joints_local = root^T @ joints.

Heading: the policy reads R_robot^T @ R_human, so the human's world and the robot's
world must agree on yaw (in training both face the same way, ~0 deg apart).
calibrate() turns the PICO world about the vertical so that the operator's body
faces the robot's heading at that moment. The turn is applied before the FK: the
FK keeps the pelvis at a fixed world point (as in the training data), so the
root-local joints also depend on the heading, not only the root.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from ..smpl import DelayedHumanBuffer

# Parent of each output joint; 22/23 (thumb tips) hang off the wrists 20/21.
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)

# SONIC's rest skeleton (gear_sonic/data/human/human_joints_info.pkl, "J"): SMPL-X
# neutral joints 0-21, 39, 54. Metres, Y-up, facing +z, +x is the body's left.
REST = np.array([
    (0.00312326, -0.35140747, 0.01203655),
    (0.06131265, -0.44417095, -0.01396464),
    (-0.06014422, -0.45531547, -0.00921382),
    (0.00036056, -0.24151686, -0.01558108),
    (0.11600811, -0.82292438, -0.02336070),
    (-0.10435417, -0.81769556, -0.02603770),
    (0.00980826, -0.10966361, -0.02152107),
    (0.07255466, -1.22598386, -0.05523665),
    (-0.08893736, -1.22842336, -0.04622997),
    (-0.00152215, -0.05742845, 0.00692583),
    (0.11981197, -1.28398120, 0.06297968),
    (-0.12774977, -1.28675175, 0.07281902),
    (-0.01368661, 0.10773861, -0.02468951),
    (0.04484200, 0.02751527, -0.00029465),
    (-0.04921708, 0.02691022, -0.00647407),
    (0.01109687, 0.26819041, -0.00395225),
    (0.16408104, 0.08524330, -0.01575559),
    (-0.15179482, 0.08043467, -0.01914260),
    (0.41820389, 0.01309278, -0.05821444),
    (-0.42294437, 0.04394219, -0.04560968),
    (0.67019063, 0.03631401, -0.06068652),
    (-0.67221183, 0.03940964, -0.06093487),
    (0.74836522, 0.01415354, 0.00542557),
    (-0.74836594, 0.01415412, 0.00542560),
])

JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
    "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_thumb_tip", "right_thumb_tip",
)

PICO_TO_SMPL_JOINT = Rotation.from_euler("y", 180, degrees=True)  # per-joint frame fix (SONIC)
Y_UP_TO_Z_UP = Rotation.from_euler("x", 90, degrees=True)
SMPL_REST_ROT = Rotation.from_quat([0.5, 0.5, 0.5, 0.5])  # same quaternion in wxyz and xyzw


def pico_to_smpl(body_poses, yaw=0.0):
    """One XRoboToolkit body frame (24, 7) -> (joints_local (24, 3), root_quat_wxyz (4,)), float32.

    yaw: turn (rad, about the vertical) from the PICO world to the robot's world.
    Same values smpl.read_human gives for a training clip with this pose.
    """
    body = np.asarray(body_poses, dtype=np.float64).reshape(24, 7)
    if not np.isfinite(body).all():
        raise ValueError("PICO body frame has non-finite values")
    norms = np.linalg.norm(body[:, 3:], axis=1)
    if np.any(np.abs(norms - 1) > 1e-2):
        raise ValueError(f"PICO body frame has non-unit quaternions (norms {norms.min():.3f}..{norms.max():.3f})")
    # FK's global rotation of joint i is Y_UP_TO_Z_UP * (PICO global rotation, SMPL frame):
    # the root gets the Z-up turn and every child composes its local rotation onto it.
    world = Rotation.from_rotvec([0.0, 0.0, yaw]) * Y_UP_TO_Z_UP
    glob = (world * Rotation.from_quat(body[:, 3:]) * PICO_TO_SMPL_JOINT).as_matrix()
    joints = np.empty((24, 3))
    joints[0] = REST[0]  # SONIC's FK (and the training data) keep the pelvis at its rest point
    for i in range(1, 24):
        p = PARENTS[i]
        joints[i] = joints[p] + glob[p] @ (REST[i] - REST[p])
    root = Rotation.from_matrix(glob[0]) * SMPL_REST_ROT.inv()
    local = joints @ root.as_matrix()  # root^T @ joint, row-wise
    return local.astype(np.float32), root.as_quat()[[3, 0, 1, 2]].astype(np.float32)


def body_yaw(joints_local, root_quat_wxyz):
    """Heading (rad, about world z) the body faces: hips and shoulders, left minus right."""
    j = np.asarray(joints_local, dtype=np.float64)
    left = (j[1] - j[2]) + (j[16] - j[17])
    q = np.asarray(root_quat_wxyz, dtype=np.float64)
    left = Rotation.from_quat(q[[1, 2, 3, 0]]).apply(left)
    forward = np.cross(left, (0.0, 0.0, 1.0))
    return float(np.arctan2(forward[1], forward[0]))


def hold_at_heading(goal, root, heading):
    """Freeze the playback pose with its body facing the measured robot heading."""
    frame = goal.reshape(5, 78)[3].copy()
    joints = frame[:72].reshape(24, 3)
    quat = Rotation.from_matrix(root).as_quat()[[3, 0, 1, 2]]
    turn = heading - body_yaw(joints, quat)
    held_root = Rotation.from_rotvec([0., 0., turn]).as_matrix() @ root
    # FK fixes the pelvis at REST[0] in world coordinates even when yaw changes.
    joints += REST[0] @ (held_root - root)
    frame[72:] = np.eye(3)[:, :2].ravel()
    return np.tile(frame, 5)[None], held_root


class PicoSmplStream:
    """Polls XRoboToolkit in a thread; gives the policy's human features at 50 Hz.

    ``sdk`` is the ``xrobotoolkit_sdk`` module (already ``init()``-ed) or anything with
    ``is_body_data_available()``, ``get_time_stamp_ns()`` and ``get_body_joints_pose()``
    (tools/g1_teleop/fake_pico.py has a fake). Frames are stamped with this host's monotonic clock
    on arrival, so ``sample(now)`` takes ``time.monotonic()``.
    """

    def __init__(self, sdk, poll_s=0.001, stale_s=0.1, clock=time.monotonic):
        self.sdk, self.poll_s, self.stale_s, self.clock = sdk, poll_s, stale_s, clock
        self.raw = deque(maxlen=256)  # (rx time, body (24, 7)), to redo the buffer on calibrate()
        self.lock = threading.Lock()
        self.yaw = 0.0
        self.calibrated = False
        self.buffer = DelayedHumanBuffer()
        self.last_rx = None
        self.last_stamp = None
        self.frames = 0
        self.errors = 0
        self.last_error = ""
        self.on_frame = None  # Called with (rx, stamp, raw body) for every new frame.
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="pico-smpl", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def poll_once(self):
        """Read one new frame if there is one; True if a frame was added."""
        if not self.sdk.is_body_data_available():
            return False
        sequences = getattr(self.sdk, "get_input_update_sequences", None)
        stamp = int(sequences()["body"] if sequences else self.sdk.get_time_stamp_ns())
        if stamp == self.last_stamp:
            return False
        rx = self.clock()
        body = np.asarray(self.sdk.get_body_joints_pose(), dtype=np.float64)
        if self.on_frame is not None:
            self.on_frame(rx, stamp, body)
        with self.lock:
            self.last_stamp = stamp
            try:
                local, quat = pico_to_smpl(body, self.yaw)
            except ValueError as e:
                self.errors += 1
                self.last_error = str(e)
                return False
            self.raw.append((rx, body))
            self.buffer.push([rx], [local], [quat])
            self.last_rx = rx
            self.frames += 1
        return True

    def _run(self):
        while not self._stop.is_set():
            if not self.poll_once():
                time.sleep(self.poll_s)

    def fresh(self, now):
        return self.last_rx is not None and now - self.last_rx <= self.stale_s

    def calibrate(self, robot_yaw=0.0, window_s=0.5):
        """Operator stands facing the same way as the robot: line the two worlds up.

        robot_yaw: the robot's heading (rad) in the world its sensed orientation uses.
        Uses the mean heading over the last ``window_s`` of frames; returns the
        operator's heading (rad) in the PICO world.
        """
        with self.lock:
            if not self.raw:
                raise ValueError("No PICO body frames to calibrate on")
            recent = [b for t, b in self.raw if t >= self.raw[-1][0] - window_s]
            yaws = np.array([body_yaw(*pico_to_smpl(b)) for b in recent])
            heading = float(np.arctan2(np.sin(yaws).mean(), np.cos(yaws).mean()))
            self.yaw = robot_yaw - heading
            self.buffer = DelayedHumanBuffer()
            for t, b in self.raw:
                local, quat = pico_to_smpl(b, self.yaw)
                self.buffer.push([t], [local], [quat])
            self.calibrated = True
        return heading

    def recenter(self, robot_yaw, now):
        """Use the latest tracked body as neutral and discard all pre-clutch motion."""
        with self.lock:
            if not self.raw or not self.fresh(now):
                raise ValueError("waiting for fresh PICO body tracking")
            rx, body = self.raw[-1]
            self.yaw = robot_yaw - body_yaw(*pico_to_smpl(body))
            local, quat = pico_to_smpl(body, self.yaw)
            # Treat the engagement pose as stationary throughout the 80 ms
            # playback history. Subsequent received frames supply real motion.
            self.buffer = DelayedHumanBuffer()
            for age in (.08, .06, .04, .02, 0.):
                self.buffer.push([rx - age], [local], [quat])
            self.calibrated = True

    def sample(self, now):
        """Policy input at host time ``now``: (playback_time, goal (1, 390) tensor, human root (3, 3)).

        The root is in the robot's world; the policy's observation takes R_robot^T @ root.
        Raises ValueError until five frames arrived, when the stream is stale, or
        before calibrate().
        """
        if not self.calibrated:
            raise ValueError("PICO stream not calibrated")
        if not self.fresh(now):
            raise ValueError("PICO body data is stale")
        with self.lock:
            return self.buffer.sample(now)
