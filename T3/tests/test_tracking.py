import math
import unittest

import numpy as np

from go1_t3.tracking import CommandTracker, Profile, stance_velocity
from tools.evaluate import tracking_metrics


def orientation(angle):
    return np.array([math.cos(angle / 2), 0., 0., math.sin(angle / 2)])


class TrackingContract(unittest.TestCase):
    def setUp(self):
        self.q = np.tile([0., .9, -1.8], 4)
        self.dq = np.zeros(12)
        self.gyro = np.zeros(3)
        self.load = np.zeros(4)
        self.tracker = CommandTracker(Profile(speed_gain=2.2, yaw_gain=1.6, cross_gain=3))

    def tick(self, angle, command=(.5, 0., 0.)):
        return self.tracker.step(command, self.q, self.dq, orientation(angle), self.gyro, self.load, .02)

    def test_heading_uses_short_arc_and_does_not_override_explicit_turn(self):
        self.assertEqual(self.tick(math.pi - .05), (1.1, 0., 0.))
        self.assertAlmostEqual(self.tick(-math.pi + .05)[2], -.16)
        self.assertEqual(self.tick(-2.5, (.5, 0., .25)), (.5, 0., .25))
        self.assertEqual(self.tick(-2.5), (1.1, 0., 0.))
        self.assertEqual(self.tick(-1.2)[2], -.4)

    def test_loaded_foot_velocity_includes_body_rotation(self):
        self.load[0] = 35.
        # Positive yaw about a stance foot in front and on the right of the trunk
        # implies base velocity opposite the tangential motion of that foot.
        omega = np.array([0., 0., 1.])
        np.testing.assert_allclose(stance_velocity(self.q, self.dq, omega, self.load),
                                   [-.12675, -.1881, 0.], atol=1e-9)
        self.assertIsNone(stance_velocity(self.q, self.dq, omega, np.zeros(4)))

    def test_rolled_body_uses_full_projection_and_lost_support_removes_steering_bias(self):
        self.load[0] = 35.
        self.dq[1:3] = (-1., 2.)
        roll = np.array([math.cos(math.pi / 12), math.sin(math.pi / 12), 0., 0.])
        command = (.5, 0., 0.)
        self.assertGreater(self.tracker.step(command, self.q, self.dq, roll, self.gyro, self.load, .02)[2], 0.)
        self.assertEqual(self.tracker.step(command, self.q, self.dq, roll, self.gyro, np.zeros(4), .02)[2], 0.)

    def test_nonfinite_and_reverse_gains_are_rejected(self):
        for gain in (float('nan'), -100):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                Profile(speed_gain=gain)

    def test_velocity_rmse_uses_command_and_real_sample_timestamps(self):
        trace = [(round(t * 1e9), .2*t, .01*t, 3.) for t in (0., .095, .196, .211, .395, .509)]
        metrics = tracking_metrics(trace, .5)
        self.assertEqual(metrics['vx_rmse_mps'], .3)
        self.assertEqual(metrics['mean_forward_mps'], .2)
        self.assertEqual(metrics['p95_abs_heading_deg'], 3.)
