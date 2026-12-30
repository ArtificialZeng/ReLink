"""A fresh, hidden-noise Fetch experiment. All methods spend four steps at rest."""

import numpy as np
from noise import Guard, Pick, matrices, gym, ProcessPoolExecutor, hashlib, json, sys


def estimate(samples):
    """Pooled standard deviation per coordinate at rest. No task outcome needed."""
    return float(np.sqrt(np.mean(np.var(samples, axis=0, ddof=1))))


def one(seed):
    env = gym.make("FetchPickAndPlace-v4")
    draws = matrices(seed, 3)
    rng = np.random.default_rng([13371, seed])
    sigma = float(rng.uniform(0, 0.0025))
    changes = (int(rng.integers(6, 10)), int(rng.integers(20, 26)))
    rows = []
    for mode in ("baseline", "constant", "estimated", "known"):
        noise = np.random.default_rng([881, seed])
        obs, _ = env.reset(seed=seed)
        initial = hashlib.sha256(
            b"".join(obs[k].tobytes() for k in sorted(obs))
        ).hexdigest()
        p = Pick(True)
        samples = []
        for t in range(50):
            eps = noise.normal(0, sigma, 3)
            obs["observation"][:3] += eps
            obs["observation"][6:9] -= eps
            if t <= 4:
                samples.append(obs["observation"][:3].copy())
            if t == 4:
                est = estimate(samples)
                if mode == "estimated":
                    p.adapter = Guard(est)
                elif mode == "known":
                    p.adapter = Guard(sigma)
                elif mode == "constant":
                    p.adapter = Guard(0.0015)
            u = np.array([0, 0, 0, 1], np.float32) if t < 4 else p.act(obs)
            j = sum(t >= k for k in changes) - 1
            if j >= 0:
                u[:3] = np.clip(draws[j] @ u[:3], -1, 1)
            obs, r, term, cut, info = env.step(u)
        rows.append(
            dict(
                seed=seed,
                mode=mode,
                initial=initial,
                success=int(info["is_success"]),
                alarms=len(p.adapter.alarms),
                fits=len(p.adapter.fixes),
                sigma=sigma,
                estimate=est,
            )
        )
    env.close()
    assert len({r["initial"] for r in rows}) == 1
    return rows


if __name__ == "__main__":
    with open(sys.argv[1], "x") as f, ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for rows in pool.map(one, range(210000, 210512)):
            for r in rows:
                print(json.dumps(r), file=f, flush=True)
