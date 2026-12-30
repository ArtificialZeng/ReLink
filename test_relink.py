"""Unit tests for ideal reconstruction, rejection, memory and dynamic switches."""

import unittest
import numpy as np
from relink import Relink


class Tests(unittest.TestCase):
    def test_full_rank(self):
        rng = np.random.default_rng(39)
        for n in (2, 3, 4, 7):
            a = Relink(n, 1, 0, 0.2)
            for _ in range(20):
                q, r = np.linalg.qr(rng.normal(size=(n, n)))
                m = q @ np.diag(rng.uniform(0.75, 1.25, n))
                u = rng.normal(size=(n, n))
                self.assertTrue(a.identify(u, m @ u, 0))
                np.testing.assert_allclose(a.inv @ m, np.eye(n), atol=1e-10)

    def test_reject(self):
        a = Relink(3, 1, 0, 0.2)
        self.assertFalse(a.identify(np.ones((3, 3)), np.eye(3), 1))
        self.assertFalse(a.identify(np.eye(3), np.zeros((3, 3)), 2))
        np.testing.assert_array_equal(a.M, np.eye(3))

    def test_switch(self):
        a = Relink(2, 1, 0, 0.3)
        m = np.array([[0.0, -1.0], [1.0, 0.0]])
        target = np.array([0.4, 0.0])
        p = np.zeros(2)
        for t in range(5):
            u = a.step(p, target, -np.ones(2), np.ones(2))
            p += m @ u
        self.assertEqual(a.alarms, [1])
        self.assertEqual(a.fixes, [3])
        np.testing.assert_allclose(m @ u, target)

    def test_identity(self):
        a = Relink(2, 1, 0, 0.3)
        b = np.array([0.2, -0.7])
        p = np.zeros(2)
        for _ in range(20):
            np.testing.assert_allclose(a.step(p, b, -np.ones(2), np.ones(2)), b)
            p += b
        self.assertFalse(a.alarms)


if __name__ == "__main__":
    unittest.main()
