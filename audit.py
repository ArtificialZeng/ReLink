"""Offline audit using the standard library only. No package imports, no simulator."""

import collections, hashlib, json, math, csv, random, statistics as st
from pathlib import Path

root = Path(__file__).resolve().parent
runs = root / "results"


def read(name):
    return [json.loads(x) for x in (runs / (name + ".jsonl")).read_text().splitlines()]


def paired(a, b):
    plus = sum(x == 0 and y == 1 for x, y in zip(a, b, strict=True))
    minus = sum(x == 1 and y == 0 for x, y in zip(a, b, strict=True))
    k = plus + minus
    p = min(1.0, 2 * sum(math.comb(k, i) for i in range(min(plus, minus) + 1)) / 2**k)
    return dict(rescue=plus, regress=minus, net=plus - minus, p_exact=p)


def stats(rows):
    n = len(rows)
    win = sum(r["success"] for r in rows)
    d = dict(n=n, success=win, pct=win * 100 / n)
    if "steps" in rows[0]:
        steps = [r["steps"] for r in rows]
        d.update(
            mean_steps=st.mean(steps),
            median_steps=st.median(steps),
            max_steps=max(steps),
            mean_final=st.mean(r["final"] for r in rows),
            mean_policy_cpu_ms_per_step=sum(r["policy_cpu_ms"] for r in rows)
            / sum(steps),
            two_switches=sum(len(r["changes"]) == 2 for r in rows),
            mean_alarms=st.mean(len(r["alarms"]) for r in rows),
            any_fit=sum(bool(r["fits"]) for r in rows),
        )
        errors = [e for r in rows for e in r["errors"]]
        if errors:
            d["median_relative_error_per_accepted_fit"] = st.median(errors)
    else:
        d["mean_alarms"] = st.mean(r["alarms"] for r in rows)
    return d


def audit(verbose=True):
    if not __debug__:
        raise RuntimeError("Do not run with -O")
    for manifest in ("FROZEN", "SECONDARY", "NOISE", "BLIND"):
        for line in (root / (manifest + ".sha256")).read_text().splitlines():
            sha, name = line.split("  ", 1)
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name
    summary = {}
    arms = ["nominal", "broken", "relink", "placebo"]
    nrun = 0
    for name, start, n in [
        ("public", 1000, 500),
        ("extra", 30000, 1000),
        ("push", 91000, 256),
        ("fetch", 91000, 256),
        ("sawyer", 5100, 10),
        ("secondary", 120000, 256),
        ("noise", 150000, 512),
    ]:
        x = read(name)
        nrun += len(x)
        sets = sorted({r.get("task", r.get("mm", name)) for r in x})
        assert len(sets) == (50 if name == "sawyer" else 2 if name == "noise" else 1)
        modes = {
            "public": ["nominal"],
            "extra": ["nominal"],
            "secondary": ["plain", "broken", "passive", "active", "oracle", "noise"],
            "noise": ["baseline", "guard"],
        }.get(name, arms)
        groups = collections.defaultdict(dict)
        for r in x:
            label = r.get("task", r.get("mm", name))
            mode = r.get("arm", r.get("mode"))
            key = (label, r["seed"])
            assert r["success"] in (0, 1) and 0 <= r["seed"] - start < n
            assert mode in modes and mode not in groups[key]
            if "suite" in r:
                assert r["suite"] == name and len(r["commands"]) == 64
                assert len(r["fits"]) == len(r["errors"])
                if name == "fetch":
                    assert r["steps"] == 50 and (r["final"] < 0.05) == bool(
                        r["success"]
                    )
                elif name == "sawyer":
                    assert 1 <= r["steps"] <= 500 and (
                        r["steps"] == 500 or r["success"]
                    )
                    assert r["success"] == r["final"]
                else:
                    assert 1 <= r["steps"] <= 300 and (
                        r["steps"] == 300 or r["success"]
                    )
                    assert (
                        (r["peak"] > 0.95) == bool(r["success"]) == (r["final"] > 0.95)
                    )
            groups[key][mode] = r
        assert len(groups) == n * len(sets)
        for g in groups.values():
            assert len(g) == len(modes) and len({r["initial"] for r in g.values()}) == 1
        out = {}
        for m in modes:
            rows = [g[m] for g in groups.values()]
            if name == "noise":
                for value in sets:
                    out[str(value) + "mm_" + m] = stats(
                        [r for r in rows if r["mm"] == value]
                    )
            else:
                out[m] = stats(rows)

        def pairs(m1, m2, subset):
            return paired(*[[g[m]["success"] for g in subset] for m in [m1, m2]])

        if name in ["push", "fetch", "sawyer"]:
            out["paired"] = pairs("broken", "relink", groups.values())
            out["cost"] = pairs("nominal", "placebo", groups.values())
            if name == "sawyer":
                counts = {
                    task: [
                        sum(
                            groups[(task, i)][m]["success"]
                            for i in range(start, start + n)
                        )
                        for m in modes
                    ]
                    for task in sets
                }
                diff = [(a[2] - a[1]) / n for a in counts.values()]
                rng = random.Random(481)
                b = sorted(sum(rng.choices(diff, k=50)) * 2 for _ in range(10000))
                del out["paired"]["p_exact"], out["cost"]["p_exact"]
                out["task_bootstrap_95_pp"] = [b[249], b[9749]]
                out["tasks_improved"] = sum(d > 0 for d in diff)
                out["perfect_tasks"] = sum(v[2] == 10 for v in counts.values())
                out["tasks_with_success"] = sum(v[2] > 0 for v in counts.values())
                out["tasks"] = counts
        if name == "secondary":
            out["passive_to_active"] = pairs("passive", "active", groups.values())
        if name == "noise":
            for value in sets:
                out[str(value) + "mm_pair"] = pairs(
                    "baseline", "guard", [v for k, v in groups.items() if k[0] == value]
                )
        if verbose:
            print(
                name,
                {
                    m: d["success"]
                    for m, d in out.items()
                    if isinstance(d, dict) and "success" in d
                },
            )
        summary[name] = out
    assert nrun == 9132
    rows = read("blind")
    assert len(rows) == 2048
    g = collections.defaultdict(dict)
    modes = ["baseline", "constant", "estimated", "known"]
    for row in rows:
        assert (
            row["success"] in (0, 1)
            and 210000 <= row["seed"] < 210512
            and row["mode"] in modes
        )
        assert row["mode"] not in g[row["seed"]]
        g[row["seed"]][row["mode"]] = row
    assert len(g) == 512
    for sub in g.values():
        assert (
            len(sub) == 4
            and len({(r["initial"], r["sigma"], r["estimate"]) for r in sub.values()})
            == 1
        )
    b = summary["blind"] = {m: stats([sub[m] for sub in g.values()]) for m in modes}
    for m in ["baseline", "constant", "known"]:
        b[m + "_to_estimated"] = paired(
            *[[sub[name]["success"] for sub in g.values()] for name in (m, "estimated")]
        )
    b["median_absolute_error_mm"] = st.median(
        1000 * abs(row["sigma"] - row["estimate"]) for row in rows
    )
    if verbose:
        print("blind", {m: b[m]["success"] for m in modes})
    nrun += len(rows)
    summary["episodes"] = nrun
    return summary


if __name__ == "__main__":
    result = audit()
    print("Checked", result["episodes"], "episodes.")
    if (runs / "summary.json").exists():
        assert json.loads((runs / "summary.json").read_text()) == result
