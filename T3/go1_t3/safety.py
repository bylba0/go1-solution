"""Safety filter in Unitree motor order: FR, FL, RR, RL; hip, thigh, calf."""

import csv
import math
from pathlib import Path

import mujoco
import numpy as np

JOINTS = tuple(f'{leg}_{joint}_joint' for leg in ('FR', 'FL', 'RR', 'RL')
               for joint in ('hip', 'thigh', 'calf'))
Q_MIN = np.array([-0.863, -0.686, -2.818] * 4)
Q_MAX = np.array([0.863, 4.501, -0.888] * 4)
# Keep Float32 values on the allowed side of the official double bounds.
WIRE_MIN = np.maximum(Q_MIN, np.nextafter(Q_MIN.astype(np.float32), np.float32(np.inf)))
WIRE_MAX = np.minimum(Q_MAX, np.nextafter(Q_MAX.astype(np.float32), np.float32(-np.inf)))
MAX_STEP = math.radians(5) - 1e-6  # Leave room for rounding to the ROS Float32 fields.
CHECK_STEP = math.radians(0.1)
DEPTH_LIMIT = 0.001
# Budget a 100 ms publication gap plus 20 ms for /clock delivery and processing.
TIMEOUT_NS = 380_000_000
HOLD_KP, HOLD_KD = 40.0, 2.0
SERVO = 0x0A
MOTOR_COUNT = len(JOINTS)
DQ, KP, KD, TAU = range(4)
FIELD_MIN = (-20.0, 0.0, 0.0, -100.0)
FIELD_MAX = (20.0, 1000.0, 100.0, 100.0)


class CollisionCheck:
    def __init__(self, model_dir: Path):
        self.model = mujoco.MjModel.from_xml_path(str(model_dir / 'scene.xml'))
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.joint(name).qposadr.item() for name in JOINTS]
        self.checked = np.zeros((self.model.ngeom, self.model.ngeom), dtype=bool)
        with (model_dir / 't2_collision_pairs.csv').open(newline='') as f:
            count = 0
            for row in csv.DictReader(f):
                if row['diagnostic_policy'] != 'checked':
                    continue
                a, b = int(row['geom1_id']), int(row['geom2_id'])
                for idx, side in ((a, 1), (b, 2)):
                    name = self.model.geom(idx).name or f'UNNAMED_geom_{idx}'
                    body = self.model.body(self.model.geom_bodyid[idx]).name
                    if (name, body) != (row[f'geom{side}'], row[f'body{side}']):
                        raise ValueError('Collision table does not match the MuJoCo model')
                self.checked[a, b] = self.checked[b, a] = True
                count += 1
        if count != 655:
            raise ValueError(f'Expected 655 checked collision pairs, got {count}')
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key('home').id)
        # Isolate self-collisions from floor contacts; rigid-body pose cancels out.
        self.data.qpos[2] = 2.0
        self.home = self.data.qpos[self.qadr].astype(np.float32)

    def safe(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_fwdPosition(self.model, self.data)
        return not any(c.dist < -DEPTH_LIMIT and self.checked[c.geom1, c.geom2]
                       for c in self.data.contact)

    def safe_transition(self, start, end):
        start = start.astype(np.float64)
        delta = end - start
        steps = math.ceil(float(np.max(np.abs(delta))) / CHECK_STEP)
        # The filter already validated the starting configuration.
        return all(self.safe(start + delta * (i / steps)) for i in range(1, steps + 1))


class SafetyFilter:
    def __init__(self, collisions):
        self.collisions = collisions
        if not collisions.safe(collisions.home):
            raise ValueError('Initial stance is in self-collision')
        self.q = collisions.home
        self.fields = np.zeros((MOTOR_COUNT, 4))
        self.fields[:, KP] = HOLD_KP
        self.fields[:, KD] = HOLD_KD
        self.last_input_ns = None
        self.target = None

    def initialize(self, current):
        """Optionally seed the first output from a safe measured stance."""
        if current is not None:
            current = np.asarray(current, dtype=np.float32)
            if (Q_MIN <= current).all() and (current <= Q_MAX).all() and self.collisions.safe(current):
                self.q = current

    def receive(self, values, now_ns):
        """Accept a finite candidate. Invalid messages cancel any pending transition."""
        self.last_input_ns = now_ns
        if not np.isfinite(values).all():
            self.target = None
            return
        motor = values[:MOTOR_COUNT]
        self.target = (
            np.clip(motor[:, 0], WIRE_MIN, WIRE_MAX),
            np.clip(motor[:, 1:], FIELD_MIN, FIELD_MAX),
        )

    def step(self, now_ns):
        timed_out = self.last_input_ns is None or now_ns - self.last_input_ns >= TIMEOUT_NS
        if timed_out:
            self.target = None
            self.fields[:, DQ] = self.fields[:, TAU] = 0.0
            self.fields[:, KP] = HOLD_KP
            self.fields[:, KD] = HOLD_KD
        elif self.target is not None:
            q, fields = self.target
            delta = q - self.q
            fraction = min(1.0, MAX_STEP / max(MAX_STEP, float(np.max(np.abs(delta)))))
            next_q = (self.q + fraction * delta).astype(np.float32)
            if self.collisions.safe_transition(self.q, next_q):
                self.q = next_q
                self.fields[:] = fields
            else:
                self.target = None
        return self.q, self.fields
