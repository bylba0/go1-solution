"""CPU inference for the pinned Walk These Ways Go1 checkpoint."""

import math
from pathlib import Path

import numpy as np
import torch

PERIOD_NS = 20_000_000
# The upstream checkpoint expects FL, FR, RL, RR; the Unitree wire order is
# FR, FL, RR, RL. The permutation is its own inverse.
REORDER = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
REST = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5,
                 0.1, 1.0, -1.5, -0.1, 1.0, -1.5], dtype=np.float32)
ACTION_SCALE = np.array([0.125, 0.25, 0.25] * 4, dtype=np.float32)
KP = 20.0
KD = 0.5


class WalkPolicy:
    def __init__(self, weights: Path, *, modules=None):
        torch.set_num_threads(1)
        if modules is None:
            self.adaptation = torch.jit.load(str(weights / 'adaptation_module_latest.jit'), map_location='cpu').eval()
            self.body = torch.jit.load(str(weights / 'body_latest.jit'), map_location='cpu').eval()
        else:
            self.adaptation, self.body = modules
        self.history = np.zeros((30, 70), dtype=np.float32)
        self.history_tensor = torch.from_numpy(self.history.reshape(1, -1))
        self.actions = np.zeros((2, 12), dtype=np.float32)
        self.phase = 0.0
        self.frequency = 3.0
        # Command layout and scales from the released checkpoint's parameters.pkl.
        self.commands = np.array([0, 0, 0, 0, self.frequency, 0.5, 0, 0, 0.5,
                                  0.08 * 0.15, 0, 0, 0.33, 0.40, 0], dtype=np.float32)
        self.foot_phases = np.array([0.5, 0, 0, 0.5], dtype=np.float32)
        self.clocks = np.zeros(4, dtype=np.float32)
        # Warm up TorchScript optimization before the ROS node starts accepting commands.
        self._infer()
        self._infer()

    @torch.inference_mode()
    def _infer(self):
        latent = self.adaptation(self.history_tensor)
        return self.body(torch.cat((self.history_tensor, latent), dim=1))[0].clamp(-10, 10).numpy()

    def step(self, q, dq, quaternion, command):
        w, x, y, z = quaternion / np.linalg.norm(quaternion)
        self.commands[:3] = command * np.array([2.0, 2.0, 0.25], dtype=np.float32)
        history = self.history
        history[:-1] = history[1:]
        obs = history[-1]
        # Unit-length gravity projected into the robot body frame from IMU (wxyz).
        obs[:3] = 2 * (w*y - x*z), -2 * (w*x + y*z), 2 * (x*x + y*y) - 1
        obs[3:18] = self.commands
        obs[18:30] = q[REORDER] - REST
        obs[30:42] = dq[REORDER] * 0.05
        obs[42:66] = self.actions.reshape(-1)
        obs[66:70] = self.clocks
        action = self._infer()
        self.actions[1] = self.actions[0]
        self.actions[0] = action
        self.phase = (self.phase + self.frequency * PERIOD_NS / 1e9) % 1.0
        self.clocks[:] = np.sin(math.tau * (self.phase + self.foot_phases))
        return (REST + ACTION_SCALE * action)[REORDER]
