"""Re-run a selected result and render independent MuJoCo states. Requires Pillow."""

import argparse, json, sys, os
from pathlib import Path
from PIL import Image
import numpy as np
from run import trial


def capture(suite, name, seed, arm, ticks, dest):
    dest.mkdir(parents=True, exist_ok=True)
    expected = next(
        r
        for r in map(json.loads, open(f"results/{suite}.jsonl"))
        if r["task"] == name and r["seed"] == seed and r["arm"] == arm
    )
    render = None
    trace = []

    def hook(env, obs, t, ok, link, u, a, score):
        nonlocal render
        trace.append(
            dict(
                t=t,
                ok=ok,
                score=score,
                asked=u.tolist(),
                applied=a.tolist(),
                alarms=0 if link is None else len(link.alarms),
                fits=0 if link is None else len(link.fixes),
            )
        )
        if t not in ticks and t + 1 != expected["steps"]:
            return
        if suite in ("public", "extra", "push"):
            s = env.unwrapped
            img = Image.fromarray(s._get_img(s._draw(), 512, 512))
        else:
            import mujoco as mj

            e = env.unwrapped
            m = e.model
            if not render:
                if suite == "fetch":
                    m.site_rgba[:, 3] = 0
                    # Replace the default green backdrop in the offline rendering only.
                    for k in range(m.ntex):
                        if m.tex_type[k] == mj.mjtTexture.mjTEXTURE_SKYBOX:
                            a = m.tex_adr[k]
                            end = a + m.tex_width[k] * m.tex_height[k] * 3
                            m.tex_data[a:end].reshape(-1, 3)[:] = [29, 50, 73]
                    for i in range(m.ngeom):
                        if m.body(m.geom_bodyid[i]).name == "robot0:mocap":
                            m.geom_rgba[i, 3] = 0
                    for obj, rgba in [
                        ("floor0", [0.08, 0.15, 0.21, 1]),
                        ("object0", [1.0, 0.36, 0.025, 1]),
                    ]:
                        g = m.geom(obj)
                        g.matid[0] = -1
                        g.rgba[:] = rgba
                    m.mat_rgba[m.mat("table_mat").id] = [0.36, 0.49, 0.6, 1]
                m.vis.global_.offwidth = 736
                m.vis.global_.offheight = 552
                m.vis.quality.offsamples = 2
                render = mj.Renderer(m, height=552, width=736)
            d = mj.MjData(m)
            d.qpos[:] = e.data.qpos
            d.mocap_pos[:] = e.data.mocap_pos
            d.mocap_quat[:] = e.data.mocap_quat
            cam = mj.MjvCamera()
            cam.type = mj.mjtCamera.mjCAMERA_FREE
            if suite == "fetch":
                cam.lookat[:] = [1.34, 0.75, 0.54]
                cam.distance = 1.10
                cam.azimuth = 136
                cam.elevation = -25
            else:
                cam.lookat[:] = [0, 0.75, 0.14]
                cam.distance = 1.03
                cam.azimuth = 117
                cam.elevation = -29
            mj.mj_forward(m, d)
            render.update_scene(d, cam)
            if suite == "fetch":
                sc = render.scene
                i = sc.ngeom
                mj.mjv_initGeom(
                    sc.geoms[i],
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.023),
                    np.array(obs["desired_goal"]),
                    np.eye(3).flatten(),
                    np.array([0.95, 0.05, 0.01, 0.62], dtype=np.float32),
                )
                sc.ngeom += 1
            img = Image.fromarray(render.render())
        img.save(dest / f"{t:03}.png", compress_level=1)

    try:
        result = trial([suite, name, seed, arm], hook)
        for k in expected:
            if k in ("final", "peak") and expected[k] is not None:
                assert abs(expected[k] - result[k]) < 1e-10
            elif k != "policy_cpu_ms":
                assert expected[k] == result[k], (k, expected[k], result[k])
        (dest / "trace.json").write_text(json.dumps(trace))
        print(name, seed, arm, result["success"], result["steps"], flush=True)
    finally:
        if render is not None:
            render.close()


if __name__ == "__main__":
    suite, name, seed, step, dest = sys.argv[1:6]
    for arm in sys.argv[6:] or ["broken", "relink"]:
        ticks = range(0, 500, int(step))
        capture(suite, name, int(seed), arm, ticks, Path(dest) / arm)
