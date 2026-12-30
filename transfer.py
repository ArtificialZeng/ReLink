"""Secondary Fetch experiment. No changes to the original policies or the five main runs."""

import numpy as np, gymnasium as gym, gymnasium_robotics as rob
import json, sys, hashlib
from hand import Pick
from fault import matrices
from relink import Relink
from concurrent.futures import ProcessPoolExecutor

gym.register_envs(rob)
ARMS = ("plain", "broken", "passive", "active", "oracle", "noise")


class Passive(Relink):
    """Same residual alarm, response model and acceptance gate. No diagnostic commands."""

    def step(self, pos, wish, low, high):
        self.t += 1
        if self.pos is not None:
            d = pos - self.pos
            y = (d - self.lag * self.v) / self.k
            self.v = d
            pred = self.M @ self.u
            if not self.testing and np.linalg.norm(y - pred) > self.tol * max(
                self.probe, np.linalg.norm(pred)
            ):
                self.testing = True
                self.alarms.append(self.t)
            if self.testing:
                self.samples.append((self.u, y))
                self.samples = self.samples[-8:]
                if len(self.samples) >= self.n:
                    U, Y = (np.column_stack(z) for z in zip(*self.samples))
                    if np.linalg.cond(U) < 25:
                        mat = np.linalg.lstsq(U.T, Y.T, rcond=None)[0].T
                        if self.identify(self.eye, mat, self.t):
                            self.testing = False
                            self.samples = []
        self.pos = pos.copy()
        self.u = np.clip(self.inv @ wish, low, high)
        return self.u.copy()


def run(seed):
    env = gym.make("FetchPickAndPlace-v4")
    ms = matrices(seed, 3)
    changes = [
        int(x) for x in np.random.default_rng([424242, seed]).integers([2, 16], [6, 23])
    ]
    records = []
    for mode in ARMS:
        rng = np.random.default_rng([881, seed])
        obs, _ = env.reset(seed=seed)
        initial = hashlib.sha256(
            b"".join(obs[k].tobytes() for k in sorted(obs))
        ).hexdigest()
        p = Pick(False)
        link = (Passive if mode == "passive" else Relink)(3, 0.0295, 0.11, 0.22, 0.37)
        for t in range(50):
            j = sum(t >= k for k in changes) - 1
            if mode == "noise":
                # Noise only on the proprioceptive XYZ readout. Also update the redundant relative position.
                eps = rng.normal(0, 0.001, 3)
                obs["observation"][:3] += eps
                obs["observation"][6:9] -= eps
            u = p.act(obs)
            if mode in ("active", "passive", "noise"):
                u[:3] = link.step(
                    obs["observation"][:3], u[:3], -np.ones(3), np.ones(3)
                )
            if j >= 0 and mode != "plain":
                if mode == "oracle":
                    u[:3] = np.clip(np.linalg.solve(ms[j], u[:3]), -1, 1)
                u[:3] = np.clip(ms[j] @ u[:3], -1, 1)
            obs, r, term, cut, info = env.step(u)
        records.append(
            dict(
                seed=seed,
                mode=mode,
                initial=initial,
                success=int(info["is_success"]),
                alarms=len(link.alarms),
                fits=len(link.fixes),
            )
        )
    env.close()
    assert len({r["initial"] for r in records}) == 1
    return records


if __name__ == "__main__":
    with open(sys.argv[1], "x") as f, ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for rows in pool.map(run, range(120000, 120256)):
            for r in rows:
                print(json.dumps(r), file=f, flush=True)
