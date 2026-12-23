"""PICO -> SMPL converter tests; run with PYTHONPATH=src:. python -m unittest discover -s tools/g1_teleop/tests -t ."""
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from tools.g1_teleop.fake_pico import FakeXrt, motion_local_rots, pico_frame
from instanttrack.teleop.dropout import DropoutGuard, blend_to_live
from instanttrack.teleop.pico_smpl import PARENTS, REST, PicoSmplStream, body_yaw, hold_at_heading, pico_to_smpl
from instanttrack.smpl import read_human

# SONIC's PICO parent list (pico_manager_thread_server.py); joints 1-21 drive the FK.
SONIC_PICO_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 22]


def sonic_reference(body):
    """Literal port of SONIC's compute_from_body_poses + process_smpl_joints + compute_human_joints.

    Returns (pose_aa (24, 3) with a Y-up root, FK joints Z-up (24, 3), joints_local, root_quat_wxyz).
    """
    glob = Rotation.from_quat(body[:, 3:7]) * Rotation.from_euler("y", 180, degrees=True)
    local = [glob[0]] + [glob[SONIC_PICO_PARENTS[i]].inv() * glob[i] for i in range(1, 24)]
    pose_aa = np.array([r.as_rotvec() for r in local])
    root = Rotation.from_euler("x", 90, degrees=True) * Rotation.from_rotvec(pose_aa[0])
    # compute_human_joints: full SMPL-X chain, hand/face joints at zero pose.
    rots = [root.as_matrix()] + [Rotation.from_rotvec(pose_aa[i]).as_matrix() for i in range(1, 22)]
    T = []
    for i in range(22):
        M = np.eye(4)
        M[:3, :3] = rots[i]
        M[:3, 3] = REST[i] - (REST[PARENTS[i]] if i else 0)
        T.append(M if i == 0 else T[PARENTS[i]] @ M)
    joints = [m[:3, 3] for m in T]
    for wrist, tip in ((20, 22), (21, 23)):  # SMPL-X 37/38/39 (52/53/54) at identity under the wrist
        joints.append((T[wrist] @ np.append(REST[tip] - REST[wrist], 1))[:3])
    joints = np.array(joints)
    root_final = root * Rotation.from_quat([0.5, 0.5, 0.5, 0.5]).inv()  # remove_smpl_base_rot
    local_j = root_final.inv().apply(joints)
    return pose_aa, joints, local_j, root_final.as_quat()[[3, 0, 1, 2]]


def frames(n=40, yaw=25.0):
    return [pico_frame(*motion_local_rots(t), start_yaw_deg=yaw) for t in np.linspace(0, 10, n)]


class PicoSmplTests(unittest.TestCase):
    def test_matches_sonic_port(self):
        for body in frames():
            local, quat = pico_to_smpl(body)
            _, _, ref_local, ref_quat = sonic_reference(body)
            np.testing.assert_allclose(local, ref_local, atol=1e-5)
            np.testing.assert_allclose(quat * np.sign(quat[0]), ref_quat * np.sign(ref_quat[0]), atol=1e-5)

    def test_matches_training_reader(self):
        """A clip stored the way NVIDIA's training PKLs are gives the same values via read_human."""
        bodies = frames()
        refs = [sonic_reference(b) for b in bodies]
        d = {"pose_aa": np.stack([r[0] for r in refs]).reshape(len(refs), -1),
             "smpl_joints": np.stack([r[1] for r in refs]).astype(np.float32),
             "fps": 30, "original_pose_aa": None, "original_fps": 120}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.pkl"
            joblib.dump(d, path)
            ref_local, ref_quat, _ = read_human(path)
        for body, rl, rq in zip(bodies, ref_local, ref_quat):
            local, quat = pico_to_smpl(body)
            np.testing.assert_allclose(local, rl, atol=1e-5)
            np.testing.assert_allclose(quat * np.sign(quat[0]), rq * np.sign(rq[0]), atol=1e-5)

    def test_standing_geometry(self):
        local, quat = pico_to_smpl(pico_frame(*motion_local_rots(0.0), start_yaw_deg=0.0))
        R = Rotation.from_quat(quat[[1, 2, 3, 0]])
        world = R.apply(local)
        self.assertGreater(world[15, 2] - world[0, 2], 0.5)  # head well above pelvis: Z is up
        self.assertLess(world[10, 2] - world[0, 2], -0.8)  # feet below
        self.assertAlmostEqual(np.rad2deg(body_yaw(local, quat)), -90.0, delta=3)  # SMPL rest faces -y once Z-up
        # turning the operator in the room turns the heading the same way (about +z, left)
        _, q2 = pico_to_smpl(pico_frame(*motion_local_rots(0.0), start_yaw_deg=30.0))
        self.assertAlmostEqual(np.rad2deg(body_yaw(local, q2)), -60.0, delta=3)
        # turning the PICO world back by the same yaw gives the same input
        l2, q3 = pico_to_smpl(pico_frame(*motion_local_rots(0.0), start_yaw_deg=30.0), yaw=np.deg2rad(-30))
        np.testing.assert_allclose(local, l2, atol=1e-5)
        np.testing.assert_allclose(quat, q3, atol=1e-5)

    def test_rejects_bad_frames(self):
        body = pico_frame(*motion_local_rots(0.0))
        bad = body.copy()
        bad[3, 4] = np.nan
        with self.assertRaises(ValueError):
            pico_to_smpl(bad)
        bad = body.copy()
        bad[:, 3:] = 0
        with self.assertRaises(ValueError):
            pico_to_smpl(bad)

    def test_stream_calibration_and_staleness(self):
        clock = [0.0]
        fake = FakeXrt(start_yaw_deg=70.0, clock=lambda: clock[0])
        stream = PicoSmplStream(fake, clock=lambda: clock[0])
        for _ in range(1000):  # 1 s of polling at 1 kHz
            stream.poll_once()
            clock[0] += 0.001
        self.assertGreater(stream.frames, 60)
        with self.assertRaises(ValueError):
            stream.sample(clock[0])  # not calibrated yet
        stream.calibrate(robot_yaw=np.deg2rad(10.0))
        playback, goal, root = stream.sample(clock[0])
        self.assertEqual(tuple(goal.shape), (1, 390))
        self.assertTrue(torch.isfinite(goal).all())
        # after calibration the operator's body faces the robot's heading
        R = root.numpy().astype(np.float64)
        quat = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
        local = stream.buffer.frames[-1][1]
        self.assertAlmostEqual(np.rad2deg(body_yaw(local, quat)), 10.0, delta=3)
        # headset stops sending: stale after 0.1 s
        fake.dropped = True
        for _ in range(20):
            stream.poll_once()
            clock[0] += 0.01
        with self.assertRaises(ValueError):
            stream.sample(clock[0])

    def test_clutch_uses_latest_pose_each_time_and_holds_robot_heading(self):
        clock = [0.]
        sdk = FakeXrt(clock=lambda: clock[0])
        stream = PicoSmplStream(sdk, clock=lambda: clock[0])
        for operator, robot in [(70., 175.), (-110., -179.)]:
            sdk.start_yaw_deg = operator
            clock[0] += .2
            self.assertTrue(stream.poll_once())
            stream.recenter(np.deg2rad(robot), clock[0])
            _, goal, root = stream.sample(clock[0])
            frames = goal.numpy().reshape(5, 78)
            np.testing.assert_allclose(frames, np.tile(frames[3], (5, 1)), atol=1e-5)
            for target in (robot, 34.):
                g, r = (goal.numpy(), root.numpy()) if target == robot else hold_at_heading(
                    goal.numpy(), root.numpy(), np.deg2rad(target))
                quat = Rotation.from_matrix(r).as_quat()[[3, 0, 1, 2]]
                joints = g.reshape(5, 78)[3, :72].reshape(24, 3)
                self.assertAlmostEqual(np.rad2deg(body_yaw(joints, quat)), target, places=3)
        with self.assertRaises(ValueError):
            stream.recenter(0., clock[0] + 1.)

    def test_short_dropout_holds_then_blends_back(self):
        guard = DropoutGuard(hold_s=1.0, blend_s=0.3)
        self.assertEqual(guard.update(True, 10.0, 10.0)[:2], ("follow", 1.0))
        mode, _, message = guard.update(False, 10.0, 10.11)
        self.assertEqual(mode, "hold")
        self.assertIn("holding", message)
        self.assertEqual(guard.update(False, 10.0, 10.5)[0], "hold")
        mode, weight, message = guard.update(True, 10.6, 10.6)
        self.assertEqual((mode, weight), ("follow", 0.0))
        self.assertIn("0.60 s", message)
        self.assertAlmostEqual(guard.update(True, 10.75, 10.75)[1], 0.5)
        self.assertEqual(guard.update(True, 10.9, 10.9)[1], 1.0)
        self.assertEqual(guard.update(True, 10.92, 10.92)[1], 1.0)

    def test_long_dropout_stops_following_until_reset(self):
        guard = DropoutGuard(hold_s=1.0)
        guard.update(True, 5.0, 5.0)
        guard.update(False, 5.0, 5.2)
        self.assertEqual(guard.update(False, 5.0, 6.0)[0], "lost")
        self.assertEqual(guard.update(False, 5.0, 7.0)[0], "paused")
        mode, _, message = guard.update(True, 8.0, 8.0)
        self.assertEqual(mode, "paused")
        self.assertIn("3.00 s", message)
        self.assertFalse(guard.lost)

    def test_blend_reaches_both_ends(self):
        held, live = np.zeros((1, 390), np.float32), np.ones((1, 390), np.float32)
        a, b = np.eye(3, dtype=np.float32), Rotation.from_euler("z", 40, degrees=True).as_matrix().astype(np.float32)
        goal, root = blend_to_live(held, a, live, b, 0.5)
        self.assertTrue(np.allclose(goal, 0.5))
        self.assertAlmostEqual(Rotation.from_matrix(root).as_euler("zyx", degrees=True)[0], 20, places=3)
        self.assertIs(blend_to_live(held, a, live, b, 1.0)[0], live)

    def test_turning_in_place_shows_in_root_only(self):
        clock = [0.0]
        stream = PicoSmplStream(FakeXrt(clock=lambda: clock[0]), clock=lambda: clock[0])
        while clock[0] < 1.0:
            stream.poll_once()
            clock[0] += 0.005
        stream.calibrate()
        _, _, r0 = stream.sample(clock[0])
        while clock[0] < 9.5:  # the fake turns 45 deg left between 7 and 9 s
            stream.poll_once()
            clock[0] += 0.005
        _, _, r1 = stream.sample(clock[0])
        turn = Rotation.from_matrix((r0.T @ r1).numpy().astype(np.float64)).as_rotvec()
        self.assertAlmostEqual(np.rad2deg(np.linalg.norm(turn)), 45.0, delta=2)
        self.assertGreater(turn[2], 0)  # about +z: a left turn


if __name__ == "__main__":
    unittest.main()
