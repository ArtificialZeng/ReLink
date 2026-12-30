"""Summarize the shared-interface experiment by independent command map."""

import collections, csv, hashlib, json, statistics as st, sys, random
from audit import read, paired, root, runs


def panels():
    assert __debug__
    for line in (root / "BRIDGE.sha256").read_text().splitlines():
        h, path = line.split("  ", 1)
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == h
    z = read("calibration")
    assert len(z) == 12 and len(set(str(x["truth"]) for x in z)) == 12
    for i, r in enumerate(z):
        assert r["id"] == i and r["seed"] == 320000 + i
        for a in range(3):
            for b in range(3):
                v = r["Y"][a][b] / 0.55 if r["accepted"] else float(a == b)
                assert abs(v - r["M"][a][b]) < 1e-12

        def norm(subtract):
            return sum(
                (r["truth"][a][b] - (r["M"][a][b] if subtract else 0)) ** 2
                for a in range(3)
                for b in range(3)
            )

        assert abs((norm(True) / norm(False)) ** 0.5 - r["relative_error"]) < 1e-12
    x = read("bridge")
    tasks = sorted(set(r["task"] for r in read("sawyer")))
    modes = ["nominal", "broken", "shuffled", "transfer", "oracle"]
    assert len(tasks) == 50 and len(x) == 3000
    groups = collections.defaultdict(dict)
    for r in x:
        key = (r["id"], r["task"])
        m = r["mode"]
        g = groups[key]
        assert 0 <= r["id"] < 12 and r["seed"] == 330000 + 1000 * r["id"] + tasks.index(
            r["task"]
        )
        assert m not in g and m in modes and len(r["commands"]) == 64
        assert (
            r["success"] in (0, 1)
            and 1 <= r["steps"] <= 500
            and (r["success"] or r["steps"] == 500)
        )
        g[m] = r
    assert len(groups) == 600 and all(
        len(g) == 5 and len(set(r["initial"] for r in g.values())) == 1
        for g in groups.values()
    )

    def calc(gs):
        return {m: sum(g[m]["success"] for g in gs) for m in modes}

    by_map = [calc([groups[(i, t)] for t in tasks]) for i in range(12)]
    by_task = {t: calc([groups[(i, t)] for i in range(12)]) for t in tasks}
    output = dict(
        episodes=len(x),
        calibrations=len(z),
        commands_per_calibration=3,
        accepted=sum(r["accepted"] for r in z),
        median_relative_error=st.median(r["relative_error"] for r in z),
        hits=calc(groups.values()),
        mean_steps={m: st.mean(g[m]["steps"] for g in groups.values()) for m in modes},
        panels=by_map,
        tasks=by_task,
    )
    for m in modes:
        if m == "transfer":
            continue
        d = paired(
            *[[g[a]["success"] for g in groups.values()] for a in (m, "transfer")]
        )
        del d["p_exact"]
        deltas = [2 * (g["transfer"] - g[m]) for g in by_map]
        rng = random.Random(668)
        bt = sorted(sum(rng.choices(deltas, k=12)) / 12 for _ in range(10000))
        d.update(
            maps_improved=sum(i > 0 for i in deltas),
            map_bootstrap_95_pp=[bt[249], bt[9749]],
        )
        output[m + "_to_transfer"] = d
    return output


def tables(d):
    keys = list(d["hits"])
    yield (
        "panels.csv",
        [["map", "relative_error", *keys]]
        + [
            [i, r["relative_error"], *g.values()]
            for i, (r, g) in enumerate(zip(read("calibration"), d["panels"]))
        ],
    )
    yield (
        "by_task.csv",
        [["task", *keys]] + [[k, *g.values()] for k, g in d["tasks"].items()],
    )


def verify_panels():
    d = panels()
    assert json.loads((runs / "panels.json").read_text()) == d
    for path, rows in tables(d):
        with open(runs / path) as f:
            assert list(csv.reader(f)) == [list(map(str, row)) for row in rows]
    return d


if __name__ == "__main__":
    if "--write" in sys.argv:
        out = panels()
        (runs / "panels.json").write_text(json.dumps(out, indent=2) + "\n")
        for path, rows in tables(out):
            with open(runs / path, "w", newline="") as f:
                csv.writer(f).writerows(rows)
    print({k: v for k, v in verify_panels().items() if k not in ("tasks", "panels")})
