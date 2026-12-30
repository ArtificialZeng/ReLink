"""Post hoc sensitivity. Use identical source estimates and initial Sawyer conditions."""

import numpy as np
from bridge import target, COUNT
from concurrent.futures import ProcessPoolExecutor
from audit import read
import sys, json

DEGREES = (5, 15, 30, 60)


def perturb(i, degrees, ref):
    rng = np.random.default_rng([7829, i])
    a = rng.normal(size=3)
    x, y, z = a / np.linalg.norm(a)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    theta = np.deg2rad(degrees)
    R = np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * k @ k
    assert np.allclose(R.T @ R, np.eye(3)) and abs(np.linalg.det(R) - 1) < 1e-12
    row = dict(ref)
    row["truth"] = (R @ np.asarray(ref["truth"])).tolist()
    return row


def extra(job):
    i, k, angle, ref = job
    table = [None] * COUNT
    table[i] = perturb(i, angle, ref)
    r = target((i, k, table, "transfer"))
    r["degrees"] = angle
    return r


if __name__ == "__main__":
    src = read("calibration")
    args = ((i, k, a, r) for i, r in enumerate(src) for k in range(50) for a in DEGREES)
    with open(sys.argv[1], "x") as f, ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for n, row in enumerate(pool.map(extra, args)):
            print(json.dumps(row), file=f, flush=True)
            if n % 100 == 99:
                print(n + 1, flush=True)
