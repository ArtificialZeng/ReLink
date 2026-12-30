"""Reconstruct the first bridge panel for display. No changes to the scored scripts."""

from pathlib import Path
import sys, json, hashlib, warnings
import numpy as np
from bridge import source, digest, relay
from PIL import Image
import mujoco as mj

out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
tab = json.loads(Path("results/calibration.jsonl").read_text().splitlines()[0])
m = np.array(tab["truth"])
est = np.array(tab["M"])


class Viewer:
    def __init__(self, e, arm, sub):
        self.e = e.unwrapped
        self.sub = sub
        self.dest = out / sub
        self.dest.mkdir(exist_ok=True)
        self.m = self.e.model
        m = self.m
        if arm:
            m.site_rgba[:, 3] = 0
            for k in range(m.ntex):
                if m.tex_type[k] == mj.mjtTexture.mjTEXTURE_SKYBOX:
                    a = m.tex_adr[k]
                    end = a + m.tex_width[k] * m.tex_height[k] * 3
                    m.tex_data[a:end].reshape(-1, 3)[:] = [29, 50, 73]
            for i in range(m.ngeom):
                if m.body(m.geom_bodyid[i]).name == "robot0:mocap":
                    m.geom_rgba[i, 3] = 0
            m.geom("floor0").matid[0] = -1
            m.geom("floor0").rgba[:] = [0.08, 0.15, 0.21, 1]
            m.mat_rgba[m.mat("table_mat").id] = [0.36, 0.49, 0.60, 1]
        m.vis.global_.offwidth = 800
        m.vis.global_.offheight = 600
        m.vis.quality.offsamples = 2
        self.ren = mj.Renderer(m, height=600, width=800)
        cam = self.cam = mj.MjvCamera()
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [1.34, 0.75, 0.56] if arm else [0, 0.75, 0.135]
        cam.distance = 0.62 if arm else 1.0
        cam.azimuth = 136 if arm else 117
        cam.elevation = -18 if arm else -25
        self.d = mj.MjData(m)

    def save(self, t):
        d = self.d
        d.qpos[:] = self.e.data.qpos
        d.mocap_pos[:] = self.e.data.mocap_pos
        d.mocap_quat[:] = self.e.data.mocap_quat
        mj.mj_forward(self.m, d)
        self.ren.update_scene(d, self.cam)
        Image.fromarray(self.ren.render()).save(
            self.dest / f"{t:03d}.png", compress_level=1
        )

    def close(self):
        self.ren.close()


if sys.argv[1] == "source":
    import gymnasium as gym, gymnasium_robotics as rob

    gym.register_envs(rob)
    assert tab == source(0)
    e = gym.make("FetchPickAndPlace-v4")
    o, _ = e.reset(seed=tab["seed"])
    v = Viewer(e, True, "fetch")
    x = o["observation"][:3].copy()
    vel = np.zeros(3)
    v.save(0)
    for i, w in enumerate(0.55 * np.eye(3)):
        o, *_ = e.step(np.array([*np.clip(m @ w, -1, 1), 1.0], np.float32))
        dx = o["observation"][:3] - x
        np.testing.assert_allclose((dx - 0.11 * vel) / 0.0295, np.array(tab["Y"])[:, i])
        x, vel = o["observation"][:3].copy(), dx
        v.save(i + 1)
    v.close()
    e.close()
else:
    import metaworld as mw
    from metaworld.policies import ENV_POLICY_MAP

    warnings.filterwarnings("ignore", category=UserWarning)
    for k in [0, 1, 18, 21, 15, 2]:
        name = sorted(ENV_POLICY_MAP)[k]
        seed = 330000 + k
        expected = next(
            r
            for r in map(json.loads, open("results/bridge.jsonl"))
            if r["seed"] == seed and r["mode"] == "transfer"
        )
        np.random.seed(seed)
        e = mw.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[name + "-goal-observable"](seed=seed)
        p = ENV_POLICY_MAP[name]()
        o, _ = e.reset(seed=seed)
        assert digest(o) == expected["initial"]
        track = hashlib.sha256()
        v = Viewer(e, False, name)
        for t in range(500):
            a = np.clip(p.get_action(o).astype(float), -1, 1)
            a[:3] = np.clip(m @ relay(a[:3], est), -1, 1)
            track.update(a.tobytes())
            o, _, term, cut, info = e.step(a)
            ok = int(info["success"])
            if t % 2 == 0 and t < 140 or ok or t == 499:
                v.save(t + 1)
            if ok or term or cut:
                break
        assert (t + 1, ok, track.hexdigest()) == (
            expected["steps"],
            expected["success"],
            expected["commands"],
        )
        print(name, t + 1, ok, flush=True)
        v.close()
        e.close()
