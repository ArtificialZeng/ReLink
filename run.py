"""Reproduce one of five frozen suites. The perturbation lives outside each controller."""

import argparse, concurrent.futures as cf, hashlib, json, os, time, warnings
import numpy as np
from fault import matrices
from relink import Settled

ARMS = ("nominal", "broken", "relink", "placebo")
BATCHES = {
    "public": (1000, 500),
    "extra": (30000, 1000),
    "push": (91000, 256),
    "fetch": (91000, 256),
    "sawyer": (5100, 10),
}


def trial(arg, hook=None):
    suite, name, seed, arm = arg
    use = arm in ("relink", "placebo")
    damage = arm in ("relink", "broken")
    push = suite in ("public", "extra", "push")
    saw = suite == "sawyer"
    n = 2 if push else 3
    np.random.seed(seed)
    idx = 0
    if push:
        import gymnasium as gym, gym_pusht
        from core import Push

        env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
        policy = Push(use)
    elif saw:
        import metaworld as mw
        from metaworld.policies import ENV_POLICY_MAP

        warnings.filterwarnings("ignore", category=UserWarning)
        idx = sorted(ENV_POLICY_MAP).index(name)
        env = mw.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[name + "-goal-observable"](
            seed=seed
        )
        expert = ENV_POLICY_MAP[name]()
        aux = Settled()
    else:
        import gymnasium as gym, gymnasium_robotics as rob
        from hand import Pick

        gym.register_envs(rob)
        env = gym.make("FetchPickAndPlace-v4")
        policy = Pick(use)
    obs, _ = env.reset(seed=seed)
    link = aux.stepper if saw and use else (policy.adapter if not saw else None)
    x = hashlib.sha256()
    for key in sorted(obs) if isinstance(obs, dict) else [None]:
        x.update(np.asarray(obs if key is None else obs[key]).tobytes())
    code = x.hexdigest()
    draws = matrices(seed + 1000 * idx, n)
    rng = np.random.default_rng([424242, seed])
    swaps = [0] if saw else [int(rng.integers(2, 6)), int(rng.integers(16, 23))]
    path = hashlib.sha256()
    max_steps = 300 if push else (500 if saw else 50)
    joint_error = []
    call_ns = 0
    peak = 0.0
    for t in range(max_steps):
        tick = time.process_time_ns()
        if saw:
            u = np.clip(expert.get_action(obs).astype(float), -1, 1)
            if use:
                u[:3] = aux.act(obs[:3], u[:3])
                if t < aux.duration:
                    u[3] = -1.0
        else:
            u = policy.act(obs)
        call_ns += time.process_time_ns() - tick
        j = sum(t >= k for k in swaps) - 1
        a = u.copy()
        if damage and j >= 0:
            if push:
                p = obs["agent_pos"]
                a[:] = np.clip(p + draws[j] @ (u - p), 0, 512)
            else:
                a[:3] = np.clip(draws[j] @ a[:3], -1, 1)
        if link is not None and link.fixes and link.fixes[-1] == t:
            actual = draws[j] if damage and j >= 0 else np.eye(n)
            joint_error.append(
                round(
                    float(np.linalg.norm(link.M - actual) / np.linalg.norm(actual)), 6
                )
            )
        if (
            not np.isfinite(a).all()
            or np.min(a) < (0 if push else -1)
            or np.max(a) > (512 if push else 1)
        ):
            raise ValueError("invalid command")
        path.update(a.tobytes())
        obs, r, term, trunc, info = env.step(a)
        ok = bool(info["success"] if saw else info["is_success"])
        if push:
            score = float(info["coverage"])
            if ok != (score > 0.95):
                raise AssertionError("inconsistent evaluator")
        elif saw:
            score = float(ok)
        else:
            score = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
        if push:
            peak = max(peak, score)
        if hook:
            hook(env, obs, t, ok, link, u, a, score)
        if (ok and (push or saw)) or term or trunc:
            break
    env.close()
    if not (push or saw) and t != 49:
        raise AssertionError("Fetch horizon")
    return dict(
        suite=suite,
        task=name,
        seed=seed,
        arm=arm,
        initial=code,
        commands=path.hexdigest(),
        success=int(ok),
        steps=t + 1,
        final=score,
        peak=peak if push else None,
        policy_cpu_ms=call_ns / 1e6,
        changes=[k for k in swaps if damage and k <= t],
        alarms=link.alarms if link else [],
        fits=link.fixes if link else [],
        errors=joint_error,
    )


def jobs(suite):
    names = [suite if suite in ("fetch", "sawyer") else "PushT"]
    if suite == "sawyer":
        from metaworld.policies import ENV_POLICY_MAP

        names = sorted(ENV_POLICY_MAP)
        assert len(names) == 50
    start, n = BATCHES[suite]
    for name in names:
        for i in range(start, start + n):
            for arm in ARMS if suite in ("push", "fetch", "sawyer") else ["nominal"]:
                yield suite, name, i, arm


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=BATCHES)
    p.add_argument("destination")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    with open(args.destination, "x") as f, cf.ProcessPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(trial, jobs(args.suite)), 1):
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)
            if i % 100 == 0:
                print(args.suite, i, flush=True)
