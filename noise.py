"""Follow-up after sensitivity analysis. Compare the old setting with a noise-aware setting."""

import sys, hashlib, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import gymnasium as gym, gymnasium_robotics as rob
from relink import Relink
from hand import Pick
from fault import matrices

gym.register_envs(rob)


def adjusted(sigma):
    # Displacement per unit command. Noises in consecutive displacements share a position sample.
    gain, lag = 0.0295, 0.11
    residual_sd = sigma * np.sqrt(1 + (1 + lag) ** 2 + lag**2) / gain
    amplitude = min(0.70, max(0.22, 13 * sigma / gain))
    floor = max(amplitude, 4.5 * residual_sd / 0.37)
    return amplitude, floor


class Guard(Relink):
    def __init__(self, sigma):
        self.amplitude, self.floor = adjusted(sigma)
        super().__init__(3, 0.0295, 0.11, self.amplitude, 0.37)

    def step(self, pos, wish, low, high):
        # Use exactly the original method except for its two noise-aware scales.
        if self.pos is not None and not self.testing:
            size = np.linalg.norm(self.M @ self.u)
            self.tol = 0.37 * max(size, self.floor) / max(size, self.amplitude)
        return super().step(pos, wish, low, high)


def one(seed):
    env = gym.make("FetchPickAndPlace-v4")
    ms = matrices(seed, 3)
    changes = [
        int(x) for x in np.random.default_rng([424242, seed]).integers([2, 16], [6, 23])
    ]
    rows = []
    for sigma in (0.001, 0.002):
        for name in ("baseline", "guard"):
            rng = np.random.default_rng([881, seed])
            obs, _ = env.reset(seed=seed)
            initial = hashlib.sha256(
                b"".join(obs[k].tobytes() for k in sorted(obs))
            ).hexdigest()
            p = Pick(True)
            if name == "guard":
                p.adapter = Guard(sigma)
            for t in range(50):
                eps = rng.normal(0, sigma, 3)
                obs["observation"][:3] += eps
                obs["observation"][6:9] -= eps
                u = p.act(obs)
                j = sum(t >= k for k in changes) - 1
                if j >= 0:
                    u[:3] = np.clip(ms[j] @ u[:3], -1, 1)
                obs, r, term, cut, info = env.step(u)
            rows.append(
                dict(
                    seed=seed,
                    mode=name,
                    mm=int(1000 * sigma),
                    initial=initial,
                    success=int(info["is_success"]),
                    alarms=len(p.adapter.alarms),
                    fits=len(p.adapter.fixes),
                )
            )
    env.close()
    assert len({r["initial"] for r in rows}) == 1
    return rows


if __name__ == "__main__":
    with open(sys.argv[1], "x") as f, ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for rows in pool.map(one, range(150000, 150512)):
            for r in rows:
                print(json.dumps(r), file=f, flush=True)
