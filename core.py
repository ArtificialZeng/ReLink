from pathlib import Path
import ctypes as C
import numpy as np
from relink import Relink

api = C.CDLL(str(Path(__file__).resolve().with_name("motor.so")))
api.create.restype = C.c_void_p
api.create.argtypes = [C.c_void_p, C.c_int] + [C.c_double] * 3
api.destroy.argtypes = [C.c_void_p]
api.destroy.restype = api.act.restype = None
api.act.argtypes = [C.c_void_p] * 4
TEE = [[0, -30, 60, 15], [0, 30, 15, 45]]
GOAL = [256 - 45 / np.sqrt(2), 256 + 45 / np.sqrt(2), np.pi / 4]


class Motor:
    def __init__(
        self,
    ):
        b = np.ascontiguousarray(TEE, np.float64)
        self.ctx = api.create(b.ctypes.data, len(b), *GOAL)

    def __del__(self):
        if hasattr(self, "ctx"):
            api.destroy(self.ctx)

    def act(self, obs):
        a = np.ascontiguousarray(obs["pixels"], np.uint8)
        b = np.ascontiguousarray(obs["agent_pos"], np.float64)
        if a.shape != (96, 96, 3) or b.shape != (2,) or not np.isfinite(b).all():
            raise ValueError("Expected RGB image (96x96x3) and finite XY position")
        self.debug = r = np.zeros(16)
        api.act(self.ctx, a.ctypes.data, b.ctypes.data, r.ctypes.data)
        return np.clip(r[:2], 0, 512).astype("float32")


class Push:
    """Use the PD response over ten physics ticks to deconvolve the observed motion."""

    def __init__(self, adapt):
        self.motor = Motor()
        self.adapter = (
            Relink(
                2, 0.295671786, 0.02993181247, 24, 0.05, (0.0, 3.74147656, -0.006552332)
            )
            if adapt
            else None
        )

    def act(self, o):
        a = self.motor.act(o)
        if self.adapter is None:
            return a
        x = o["agent_pos"]
        return np.clip(x + self.adapter.step(x, a - x, -x, 512 - x), 0, 512).astype(
            np.float32
        )
