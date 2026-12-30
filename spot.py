"""Selected live simulator replays. Run each group inside its corresponding environment."""

import sys
from audit import read
from run import trial


def replays(system):
    if system == "push":
        cases = [
            ("public", "PushT", 1000, "nominal"),
            ("public", "PushT", 1499, "nominal"),
            ("extra", "PushT", 30731, "nominal"),
            ("push", "PushT", 91070, "relink"),
            ("push", "PushT", 91000, "relink"),
        ]
    elif system == "fetch":
        cases = [
            ("fetch", "fetch", i, m)
            for i, m in [(91045, "relink"), (91001, "relink"), (91187, "placebo")]
        ]
    elif system == "sawyer":
        cases = [
            ("sawyer", n, i, "relink")
            for n, i in [
                ("assembly-v3", 5100),
                ("box-close-v3", 5101),
                ("pick-place-v3", 5106),
            ]
        ]
    else:
        raise ValueError("use push, fetch, or sawyer")
    for row in cases:
        s, n, i, m = row
        a = next(x for x in read(s) if (x["task"], x["seed"], x["arm"]) == (n, i, m))
        b = trial(row)
        for k in a:
            if k == "policy_cpu_ms":
                continue
            if k in ["final", "peak"] and a[k] is not None:
                assert abs(a[k] - b[k]) < 1e-9, (row, k)
            else:
                assert a[k] == b[k], (row, k)
        print("Verified", *row, b["success"], b["steps"])
    from bridge import source, target

    tab = read("calibration")
    if system == "sawyer":
        from drift import extra

        assert extra((0, 1, 30, tab[0])) in read("drift")
        print("Verified 30-degree mismatch")
        for i, k, m in [
            (0, 15, "transfer"),
            (0, 1, "transfer"),
            (4, 32, "shuffled"),
            (11, 0, "oracle"),
        ]:
            out = target((i, k, tab, m))
            assert out in read("bridge"), out
            print("Verified shared interface", i, k, m, out["success"])
    if system == "fetch":
        assert [source(i) for i in range(12)] == tab
        print("Verified all 12 source calibrations")
        for mod, i in [("transfer", 120010), ("noise", 150010), ("blind", 210010)]:
            suite = "secondary" if mod == "transfer" else mod
            a = [x for x in read(suite) if x["seed"] == i]
            b = __import__(mod).one(i) if mod != "transfer" else __import__(mod).run(i)
            assert a == b, (i, mod)
            print("Verified", mod, i, len(a))


if __name__ == "__main__":
    replays(sys.argv[1])
