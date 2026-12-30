import numpy as np
from relink import Relink


class Pick:
    def __init__(self, adapt):
        self.stage = 0
        self.dwell = 0
        self.adapter = Relink(3, 0.0295, 0.11, 0.22, 0.37) if adapt else None

    def act(self, o):
        x = o["observation"][:3]
        p = o["achieved_goal"]
        g = o["desired_goal"]
        offset = p - x
        if self.stage == 0:
            if np.linalg.norm(offset[:2]) < 0.007 and abs(offset[2] + 0.078) < 0.016:
                self.stage = 1
        if self.stage == 1:
            if np.linalg.norm(offset[:2]) > 0.025:
                self.stage = 0
            if np.linalg.norm(offset) < 0.006:
                self.stage = 2
        if self.stage == 2:
            self.dwell += 1
            if self.dwell >= 4:
                self.stage = 3
        if self.stage == 3 and (p[2] > 0.494 or np.linalg.norm(g - p) < 0.05):
            self.stage = 4
        if self.stage >= 3 and np.linalg.norm(offset) > 0.04:
            self.stage = 0
            self.dwell = 0
        u = offset.copy()
        if self.stage == 0:
            u[2] += 0.078
        if self.stage == 3:
            u[2] += 0.09
        if self.stage == 4:
            u = g - p
        a = 25.0 * u
        a /= max(1.0, np.linalg.norm(a) / 0.94)
        if self.adapter is not None:
            a = self.adapter.step(x, a, -np.ones(3), np.ones(3))
        return np.array([*a, 1.0 if self.stage < 2 else -1.0], dtype=np.float32)
