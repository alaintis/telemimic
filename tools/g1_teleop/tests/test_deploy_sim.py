"""Closed-loop full-body teleop without a headset or window.

Run with PYTHONPATH=src:. python -m unittest discover -s tools/g1_teleop/tests -t .
"""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import deploy_sim
from instanttrack.teleop.pico_smpl import PicoSmplStream
from instanttrack.teleop.recorder import LINKS, load_run
from instanttrack.teleop.sim_recorder import STATES, SimRunLogger
from tools.g1_teleop.fake_pico import FakeXrt


class LiveTeleopTests(unittest.TestCase):
    def session(self, plant, ticks, events, record_dir=None):
        """Run the 50 Hz controller on a simulated clock; events maps a tick to 'stand', 'follow' or 'drop'."""
        clock = [0.0]
        sdk = FakeXrt(clock=lambda: clock[0])
        stream = PicoSmplStream(sdk, clock=lambda: clock[0])
        sim = deploy_sim.Simulation(deploy_sim.DEFAULT_ACTOR, deploy_sim.DEFAULT_SCENE, plant=plant)
        sim.save_start()
        ctl = deploy_sim.Teleop(sim, stream)
        logger, states, heights, elbows = None, [], [], []
        if record_dir is not None:
            args = deploy_sim.parse_args(["--fake-pico", "--record-dir", str(record_dir), "--plant", plant])
            logger = SimRunLogger.create(args, deploy_sim.ROOT, sim, ctl, stream, sdk, ())
        for tick in range(ticks):
            for _ in range(10):
                stream.poll_once()
                clock[0] += .002
            event = events.get(tick)
            if event == "drop":
                sdk.dropped = not sdk.dropped
                event = None
            ctl.tick(set(), clock[0], event)
            if logger is not None:
                logger.tick(clock[0], 0., 0., 0., set(), None, event)
            states.append(ctl.state)
            heights.append(sim.data.qpos[2])
            elbows.append(sim.data.body("right_wrist_yaw_link").xpos[2] - sim.data.body("pelvis").xpos[2])
        if logger is not None:
            logger.close()
        return sim, states, np.array(heights), np.array(elbows), logger

    def test_follows_operator_and_stays_upright(self):
        for plant in deploy_sim.PLANTS:
            with self.subTest(plant=plant), redirect_stdout(io.StringIO()):
                # The operator raises and waves the right arm from 2 s, then bends the knees and turns.
                sim, states, height, wrist, _ = self.session(plant, 450, {25: "stand", 60: "follow"})
                self.assertEqual(states[-1], "live")
                self.assertGreater(height.min(), .6)
                self.assertLess(sim.data.body("pelvis").xmat[8] * -1, -.9)  # pelvis stays within 26 deg of upright
                self.assertGreater(wrist[180:240].max() - wrist[40:60].mean(), .15)

    def test_dropout_holds_then_pauses_and_records(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            _, states, height, _, logger = self.session(
                "g1_edu_zero", 260, {25: "stand", 60: "follow", 120: "drop", 220: "drop"}, tmp)
            meta, ticks, frames, events = load_run(logger.directory)
        self.assertEqual(states[130], "live")  # short gap: keep the last pose
        self.assertEqual(states[-1], "paused")  # longer than one second: wait for the operator
        self.assertGreater(height.min(), .6)
        self.assertEqual(meta["goal_input"], "human_goal")
        self.assertNotIn("host", meta)
        self.assertEqual(len(ticks["t"]), 260)
        self.assertTrue((ticks["state"] == STATES["live"]).any())
        self.assertTrue((ticks["link"] == LINKS["hold"]).any())
        self.assertGreater(len(frames["rx"]), 100)
        self.assertTrue(any("standing -> live" in e["text"] for e in events))

    def test_rejects_other_actor_interfaces(self):
        actor = deploy_sim.ROOT / "policies/g1/teleop-3pt/actor.onnx"
        with self.assertRaisesRegex(ValueError, "390"):
            deploy_sim.Simulation(actor, deploy_sim.DEFAULT_SCENE)


if __name__ == "__main__":
    unittest.main()
