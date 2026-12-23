"""Fake XRoboToolkit body stream: a stand-in for the PICO headset + motion trackers.

Plays a simple synthetic SMPL motion (stand, wave the right arm, bend the knees,
turn in place) as XRoboToolkit would deliver it: 24 joints [x, y, z, qx, qy, qz, qw],
world Y-up, ~72 Hz with timing jitter. Same API subset as ``xrobotoolkit_sdk`` that
instanttrack.teleop.pico_smpl.PicoSmplStream uses, so it can replace the real SDK.

    from tools.g1_teleop.fake_pico import FakeXrt
    stream = PicoSmplStream(FakeXrt(start_yaw_deg=30)).start()
"""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial.transform import Rotation

from instanttrack.teleop.pico_smpl import PARENTS, PICO_TO_SMPL_JOINT, REST, Y_UP_TO_Z_UP


def motion_local_rots(t):
    """Local joint rotations (SMPL frames) at time t (s): 24 Rotations; root is in a Y-up world."""
    rv = np.zeros((24, 3))
    wave = np.clip(t - 2.0, 0, None)
    if wave > 0:
        rv[17] = (0.0, 0.0, -1.2 * min(wave, 1.0))  # right shoulder: arm up to the side
        rv[19] = (0.0, 0.6 + 0.5 * np.sin(2 * np.pi * 1.2 * wave), 0.0)  # right elbow waves
    bend = 0.4 * max(0.0, np.sin(np.pi * (t - 5.0) / 2.0)) if 5.0 < t < 7.0 else 0.0
    rv[1] = rv[2] = (-bend, 0.0, 0.0)  # hips flex
    rv[4] = rv[5] = (2 * bend, 0.0, 0.0)  # knees bend
    rot = Rotation.from_rotvec(rv)
    yaw = np.deg2rad(45.0) * np.clip((t - 7.0) / 2.0, 0, 1)  # turn 45 deg left, about the Y-up axis
    return Rotation.from_rotvec([0.0, yaw, 0.0]) * rot[0], rot


def pico_frame(root_y, local, start_yaw_deg=0.0, origin=(0.3, 0.0, -0.5)):
    """PICO body frame (24, 7) for a root rotation in the Y-up world and local joint rotations."""
    room = Rotation.from_rotvec([0.0, np.deg2rad(start_yaw_deg), 0.0])  # operator stands turned in the room
    glob = [room * root_y]
    for i in range(1, 24):
        glob.append(glob[PARENTS[i]] * local[i])
    glob = Rotation.concatenate(glob)
    pos = np.empty((24, 3))  # positions are not used by the converter; fill plausible ones (Y-up)
    pos[0] = REST[0]
    for i in range(1, 24):
        pos[i] = pos[PARENTS[i]] + glob[PARENTS[i]].apply(REST[i] - REST[PARENTS[i]])
    pos += np.array(origin) + (0.0, 1.0, 0.0)
    pico = glob * PICO_TO_SMPL_JOINT.inv()
    return np.concatenate((pos, pico.as_quat()), 1)


class FakeXrt:
    """Clock-driven fake of the xrobotoolkit_sdk body and controller API."""

    def __init__(self, hz=72.0, jitter_s=0.003, start_yaw_deg=0.0, seed=0, clock=time.monotonic):
        self.hz, self.jitter_s, self.start_yaw_deg, self.clock = hz, jitter_s, start_yaw_deg, clock
        self.rng = np.random.default_rng(seed)
        self.t0 = clock()
        self.next_t = 0.0
        self.stamp_ns = 0
        self.pose = None
        self.dropped = False
        self.buttons = set()
        self.left_trigger = 0.0
        self.right_trigger = 0.0
        self.left_grip = 0.0
        self.right_grip = 0.0
        self.left_axis = [0.0, 0.0]
        self.right_axis = [0.0, 0.0]

    def _advance(self):
        t = self.clock() - self.t0
        if t >= self.next_t and not self.dropped:
            root, local = motion_local_rots(t)
            self.pose = pico_frame(root, local, self.start_yaw_deg).tolist()
            self.stamp_ns = int(t * 1e9)
            self.next_t = t + 1.0 / self.hz + self.rng.uniform(-self.jitter_s, self.jitter_s)

    def is_body_data_available(self):
        self._advance()
        return self.pose is not None

    def get_time_stamp_ns(self):
        return self.stamp_ns

    def get_body_joints_pose(self):
        return self.pose

    def get_headset_pose(self):
        self._advance()
        return None if self.pose is None else self.pose[15]

    def get_left_controller_pose(self):
        self._advance()
        return None if self.pose is None else self.pose[20]

    def get_right_controller_pose(self):
        self._advance()
        return None if self.pose is None else self.pose[21]

    def get_left_axis(self):
        return tuple(float(v) for v in self.left_axis)

    def get_right_axis(self):
        return tuple(float(v) for v in self.right_axis)

    def get_A_button(self):
        return "A" in self.buttons

    def get_B_button(self):
        return "B" in self.buttons

    def get_X_button(self):
        return "X" in self.buttons

    def get_Y_button(self):
        return "Y" in self.buttons

    def get_left_trigger(self):
        return float(self.left_trigger)

    def get_right_trigger(self):
        return float(self.right_trigger)

    def get_left_grip(self):
        return float(self.left_grip)

    def get_right_grip(self):
        return float(self.right_grip)
