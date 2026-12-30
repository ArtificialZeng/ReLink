"""Experimental disturbance. Only the harness sees its values and timing."""

import numpy as np


def matrices(seed, n):
    rng = np.random.default_rng([271828, n, int(seed)])
    out = []
    for i in range(2):
        while True:
            a, r = np.linalg.qr(rng.normal(size=(n, n)))
            a = a * np.sign(np.diag(r))
            b, r = np.linalg.qr(rng.normal(size=(n, n)))
            b = b * np.sign(np.diag(r))
            m = a @ np.diag(rng.uniform(0.7, 1.3, n)) @ b.T
            if np.linalg.norm(m - (out[-1] if out else np.eye(n))) > 0.8:
                break
        out.append(m)
    return out
