"""CPU contract tests; run with PYTHONPATH=src python tools/test_smpl.py."""
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from instanttrack.rotations import mat_to_6d
from instanttrack.smpl import DelayedHumanBuffer, actor_features, reference_features, read_human, rotation_from_6d


class SmplContractTests(unittest.TestCase):
    def test_robot_relative_rotations_match_direct_geometry(self):
        rng = np.random.default_rng(42)
        human = torch.tensor(Rotation.random(10, random_state=rng).as_matrix().reshape(2, 5, 3, 3), dtype=torch.float32)
        robot = torch.tensor(Rotation.random(2, random_state=rng).as_matrix(), dtype=torch.float32)
        joints = torch.randn(2, 5, 24, 3)
        goal = reference_features(joints, human)
        obs = torch.zeros(2, 78)
        obs[:, -6:] = mat_to_6d(robot.transpose(-1, -2) @ human[:, 3])
        actual = actor_features(goal, obs).reshape(2, 5, 78)
        expected = robot[:, None].transpose(-1, -2) @ human
        torch.testing.assert_close(rotation_from_6d(actual[..., 72:]), expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(actual[..., :72], joints.flatten(-2))
        # Common world rotation must not alter the actor input.
        world = torch.tensor(Rotation.from_euler('z', 75, degrees=True).as_matrix(), dtype=torch.float32)
        other = reference_features(joints, world @ human)
        obs[:, -6:] = mat_to_6d((world @ robot).transpose(-1, -2) @ (world @ human[:, 3]))
        torch.testing.assert_close(actor_features(other, obs), actual.flatten(-2), atol=2e-6, rtol=2e-6)

    def test_feature_gradients_are_finite(self):
        joints = torch.randn(1, 5, 24, 3, requires_grad=True)
        roots = torch.eye(3).expand(1, 5, 3, 3)
        obs = torch.zeros(1, 78)
        obs[:, -6:] = mat_to_6d(torch.eye(3))
        obs.requires_grad_()
        actor_features(reference_features(joints, roots), obs).square().mean().backward()
        self.assertTrue(torch.isfinite(joints.grad).all())
        self.assertTrue(torch.isfinite(obs.grad).all())
        self.assertGreater(joints.grad.abs().sum().item(), 0)

    def test_delayed_packet_and_30ms_arrival(self):
        times = np.arange(10) * .02
        local = np.broadcast_to(times[:, None, None], (10, 24, 3)).copy()
        q = np.tile([1., 0., 0., 0.], (10, 1))
        buffer = DelayedHumanBuffer()
        buffer.push(times[:5], local[:5], q[:5])
        playback, features, root = buffer.sample(.08)
        self.assertAlmostEqual(playback, .06)
        np.testing.assert_allclose(features.reshape(5, 78)[:, 0].numpy(), times[:5], atol=1e-7)
        # No new packet at wall time .10: do not invent the missing .10 sample.
        held, features2, _ = buffer.sample(.10)
        self.assertEqual(held, playback)
        torch.testing.assert_close(features2, features)
        # A delayed packet arrives at .11 carrying samples through .10.
        buffer.push(times[1:6], local[1:6], q[1:6])
        playback, features, _ = buffer.sample(.11)
        self.assertAlmostEqual(playback, .08)
        np.testing.assert_allclose(features.reshape(5, 78)[:, 0].numpy(), times[1:6], atol=1e-7)

    def test_rejects_robot_placeholders(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'robot.pkl'
            joblib.dump({'smpl_joints': np.zeros((2, 24, 3)), 'fps': 30}, p)
            with self.assertRaises(ValueError):
                read_human(p)


if __name__ == '__main__':
    unittest.main()
