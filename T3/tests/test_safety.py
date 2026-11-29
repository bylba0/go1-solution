"""Offline safety filter checks against the public Go1 MuJoCo model; see README."""

import math
import os
from pathlib import Path
import unittest

import numpy as np

from go1_t3.safety import CollisionCheck, Q_MAX, Q_MIN, SafetyFilter


class SafetyContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        default = Path(__file__).resolve().parents[2] / 'models/unitree_go1'
        cls.collision = CollisionCheck(Path(os.environ.get('GO1_MODEL_DIR', default)))

    def setUp(self):
        self.filter = SafetyFilter(self.collision)
        self.filter.initialize(self.collision.home)
        self.command = np.tile([0.0, 0.4, 25.0, 0.8, 1.2], (20, 1))
        self.command[:12, 0] = self.collision.home

    def test_follows_valid_targets_and_limits_step_at_wire_precision(self):
        self.command[0, 0] += 0.16
        self.filter.receive(self.command, 0)
        previous = self.collision.home
        for now in (0, 10_000_000):
            q, _ = self.filter.step(now)
            self.assertGreater(q[0], previous[0])
            self.assertLessEqual(float(np.max(np.abs(q.astype(float) - previous))), math.radians(5))
            self.assertTrue(((Q_MIN <= q) & (q <= Q_MAX)).all())
            previous = q.copy()
        self.assertAlmostEqual(float(previous[0]), 0.16, places=6)

    def test_clamps_drive_fields_per_motor_without_rejecting_finite_targets(self):
        self.command[:12, 1:] = [
            [10, 200, 20, 50],
            [99, 5000, 300, 500],
            [-99, -1, -2, -500],
        ] * 4
        self.command[0, 0] += 0.02
        self.filter.receive(self.command, 0)
        q, fields = self.filter.step(0)
        self.assertAlmostEqual(float(q[0]), float(self.command[0, 0]), places=6)
        np.testing.assert_array_equal(fields, [
            [10, 200, 20, 50],
            [20, 1000, 100, 100],
            [-20, 0, 0, -100],
        ] * 4)

    def test_forbidden_penetration_rejects_a_small_in_range_transition(self):
        before = self.collision.home.copy()
        before[:6] = [0.35413, 1.27784, -1.220847, 0.758394, 1.836514, -0.998546]
        self.assertTrue(self.collision.safe(before))
        after = before.copy()
        after[:6] = [0.358201, 1.282183, -1.21419, 0.767111, 1.847278, -0.989333]
        self.assertFalse(self.collision.safe(after))
        safety = SafetyFilter(self.collision)
        safety.initialize(before)
        self.command[:12, 0] = after
        safety.receive(self.command, 0)
        q, _ = safety.step(0)
        np.testing.assert_array_equal(q, before)

    def test_invalid_stream_repeats_last_safe_command_then_holds_when_silent(self):
        self.command[0, 0] += 0.15
        self.command[0, 2:4] = 1e-30  # Gains accepted on the wire cannot override watchdog gains.
        self.filter.receive(self.command, 0)
        q, _ = self.filter.step(0)
        last_safe = q.copy()
        self.command[19, 4] = math.nan  # Spare slots still count when validating the message.
        for now in (350_000_000, 700_000_000):
            self.filter.receive(self.command, now)
            q, fields = self.filter.step(now)
            np.testing.assert_array_equal(q, last_safe)
            np.testing.assert_array_equal(fields, self.command[:12, 1:])
        q, fields = self.filter.step(1_070_000_000)
        np.testing.assert_array_equal(q, last_safe)
        self.assertNotEqual(fields[0, 3], 0)
        q, fields = self.filter.step(1_170_000_000)
        np.testing.assert_array_equal(q, last_safe)
        np.testing.assert_array_equal(fields[:, [0, 3]], 0)
        self.assertGreater(fields[0, 1], 1.0)
        self.assertGreater(fields[0, 2], 0.0)


if __name__ == '__main__':
    unittest.main()
