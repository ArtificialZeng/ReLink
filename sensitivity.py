"""Offline audit. No simulator dependencies."""

import hashlib, json, csv, sys, statistics
from audit import root, runs, read, paired


def scores():
    assert __debug__
    for line in (root / "DRIFT.sha256").read_text().splitlines():
        h, k = line.split("  ", 1)
        assert hashlib.sha256((root / k).read_bytes()).hexdigest() == h
    ref = {r["seed"]: r for r in read("bridge") if r["mode"] == "transfer"}
    a = {k: {} for k in [5, 15, 30, 60]}
    records = read("drift")
    assert len(ref) == 600 and len(records) == 2400
    for r in records:
        s = r["seed"]
        table = a[r["degrees"]]
        assert s not in table and all(
            ref[s][k] == r[k] for k in ["task", "id", "mode", "initial"]
        )
        assert len(r["commands"]) == 64 and r["success"] in (0, 1)
        assert 1 <= r["steps"] <= 500 and (r["steps"] == 500 or r["success"])
        table[s] = r
    allsets = {0: ref, **a}
    z = {}
    for angle, d in allsets.items():
        assert set(d) == set(ref)
        change = paired(
            [ref[s]["success"] for s in ref], [d[s]["success"] for s in ref]
        )
        del change["p_exact"]
        z[str(angle)] = dict(
            success=sum(r["success"] for r in d.values()),
            mean_steps=statistics.mean(r["steps"] for r in d.values()),
            panels=[
                sum(r["success"] for r in d.values() if r["id"] == i) for i in range(12)
            ],
            vs_shared=change,
        )
    return z


def verify_drift():
    s = scores()
    assert json.loads((runs / "sensitivity.json").read_text()) == s
    return s


if __name__ == "__main__":
    if "--write" in sys.argv:
        (runs / "sensitivity.json").write_text(json.dumps(scores(), indent=2) + "\n")
    print(verify_drift())
