"""Estimate a changed command map using ordinary position readouts. NumPy only."""

import numpy as np


class Relink:
    def __init__(
        self, n, response, lag, probe, tolerance=0.24, velocity=(1.0, 0.0, 0.0)
    ):
        self.n = n
        self.velocity = velocity
        self.k = response
        self.lag = lag
        self.probe = probe
        self.tol = tolerance
        self.eye = np.eye(n)
        self.M = self.eye.copy()
        self.inv = self.M.copy()
        self.pos = self.u = None
        self.samples = []
        self.testing = False
        self.alarms = []
        self.fixes = []
        self.t = -1
        self.v = np.zeros(n)

    def identify(self, U, Y, t):
        """Each column is one command or the corresponding normalized response."""
        if np.linalg.matrix_rank(U) != self.n:
            return False
        mat = np.linalg.solve(U.T, Y.T).T
        sv = np.linalg.svd(mat, compute_uv=False)
        if sv.min() <= 0.27 or sv.max() >= 2.6:
            return False
        self.M = mat
        self.inv = np.linalg.inv(mat)
        self.fixes.append(t)
        return True

    def step(self, pos, wish, low, high):
        """Read new position before computing the next bounded command."""
        self.t += 1
        if self.pos is not None:
            d = pos - self.pos
            y = (d - self.lag * self.v) / self.k
            cd, cy, cv = self.velocity
            self.v = cd * d + cy * y + cv * self.v
            if self.testing:
                self.samples.append((self.u, y))
                if len(self.samples) == self.n:
                    U, Y = (np.column_stack(x) for x in zip(*self.samples))
                    self.identify(U, Y, self.t)
                    self.testing = False
                    self.samples = []
            else:
                pred = self.M @ self.u
                if np.linalg.norm(y - pred) > self.tol * max(
                    self.probe, np.linalg.norm(pred)
                ):
                    self.testing = True
                    self.alarms.append(self.t)
        self.pos = pos.copy()
        if self.testing:
            j = len(self.samples)
            # Use smaller excursions at workspace boundaries.
            amp = min(
                self.probe,
                max(self.probe * 0.03, 0.69 * min(np.min(high), -np.max(low))),
            )
            cmd = self.eye[j] * amp * (1 if high[j] > -low[j] else -1)
        else:
            cmd = self.inv @ wish
        self.u = np.clip(cmd, low, high)
        return self.u.copy()


class Settled:
    """Cold-start adapter for a slow Sawyer servo, with symmetric pulses."""

    def __init__(self, hold=22):
        self.hold = hold
        self.duration = 55 + 6 * hold
        self.stepper = Relink(3, 0.01, 0.0, 0.70)
        self.t = -1
        self.start = None
        self.measure = []

    def act(self, pos, wish):
        self.t += 1
        if self.t < 55:
            return np.zeros(3)
        if self.t <= self.duration:
            count, sub = divmod(self.t - 55, self.hold)
            if sub:
                return np.zeros(3)
            if self.start is not None:
                self.measure.append((pos - self.start) / 0.01)
            self.start = pos.copy()
            if count < 6:
                return np.eye(3)[count // 2] * (0.70 if count % 2 else -0.70)
            # At an end stop, only one side may move. Select by component.
            z = np.array(self.measure).reshape(3, 2, 3)
            delta = np.where(abs(z[:, 0]) > abs(z[:, 1]), -z[:, 0], z[:, 1])
            self.stepper.identify(0.70 * np.eye(3), delta.T, self.t)
        u = self.stepper.inv @ wish
        return u / max(1.0, np.max(abs(u)))
