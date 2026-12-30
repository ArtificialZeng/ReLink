"""Three probes in Fetch, no probes in Sawyer. Only nine fitted numbers cross."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json, hashlib, sys, warnings
import numpy as np
from fault import matrices
from relink import Relink

COUNT = 12
MODES = ["nominal", "broken", "shuffled", "transfer", "oracle"]


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def source(i):
    import gymnasium as gym, gymnasium_robotics as rob

    gym.register_envs(rob)
    s = 320000 + i
    e = gym.make("FetchPickAndPlace-v4")
    o, _ = e.reset(seed=s)
    m = matrices(s, 3)[0]
    x = o["observation"][:3].copy()
    start = x.tolist()
    u = 0.55 * np.eye(3)
    ys = []
    v = np.zeros(3)
    for w in u.T:
        a = np.array([*np.clip(m @ w, -1, 1), 1.0], np.float32)
        o, *_ = e.step(a)
        pos = o["observation"][:3].copy()
        d = pos - x
        ys.append((d - 0.11 * v) / 0.0295)
        x, v = pos, d
    e.close()
    link = Relink(3, 0.0295, 0.11, 0.55)
    y = np.column_stack(ys)
    accepted = link.identify(u, y, 3)
    return dict(
        id=i,
        seed=s,
        truth=m.tolist(),
        initial=start,
        Y=y.tolist(),
        M=link.M.tolist(),
        accepted=accepted,
        relative_error=float(np.linalg.norm(link.M - m) / np.linalg.norm(m)),
    )


def relay(wish, M):
    z = np.linalg.solve(M, wish)
    return z / max(1.0, np.max(np.abs(z)))


def target(arg):
    import metaworld as mw
    from metaworld.policies import ENV_POLICY_MAP

    i, k, table, mode = arg
    warnings.filterwarnings("ignore", category=UserWarning)
    assert len(ENV_POLICY_MAP) == 50
    name = sorted(ENV_POLICY_MAP)[k]
    seed = 330000 + 1000 * i + k
    np.random.seed(seed)
    m = np.asarray(table[i]["truth"])
    j = (i + 1) % COUNT if mode == "shuffled" else i
    rec = np.asarray(table[j]["M"])
    if mode == "oracle":
        rec = m
    env = mw.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[name + "-goal-observable"](seed=seed)
    policy = ENV_POLICY_MAP[name]()
    obs, _ = env.reset(seed=seed)
    h = digest(obs)
    trace = hashlib.sha256()
    for t in range(500):
        a = np.clip(policy.get_action(obs).astype(float), -1, 1)
        if mode in ("transfer", "shuffled", "oracle"):
            a[:3] = relay(a[:3], rec)
        if mode != "nominal":
            a[:3] = np.clip(m @ a[:3], -1, 1)
        assert np.isfinite(a).all() and np.max(abs(a)) <= 1.0
        trace.update(a.tobytes())
        obs, _, term, trunc, info = env.step(a)
        ok = int(info["success"])
        if ok or term or trunc:
            break
    env.close()
    return dict(
        id=i,
        task=name,
        seed=seed,
        mode=mode,
        initial=h,
        commands=trace.hexdigest(),
        success=ok,
        steps=t + 1,
    )


if __name__ == "__main__":
    if sys.argv[1] == "source":
        with open(sys.argv[2], "x") as f:
            for i in range(COUNT):
                print(json.dumps(source(i)), file=f, flush=True)
    elif sys.argv[1] == "target":
        table = [json.loads(x) for x in Path(sys.argv[2]).read_text().splitlines()]
        assert [r["id"] for r in table] == list(range(COUNT))
        jobs = (
            (i, k, table, m) for i in range(COUNT) for k in range(50) for m in MODES
        )
        with open(sys.argv[3], "x") as f, ProcessPoolExecutor(int(sys.argv[4])) as pool:
            for n, r in enumerate(pool.map(target, jobs)):
                print(json.dumps(r), file=f, flush=True)
                if n % 100 == 99:
                    print(n + 1, flush=True)
    else:
        raise ValueError(sys.argv)
