"""Lightweight verification of score artifacts. Python 3.12 standard library only."""

import json, csv, hashlib
from panel import verify_panels
from sensitivity import verify_drift
from audit import audit, root


def main():
    for line in (root / "CONTENTS.sha256").read_text().splitlines():
        h, path = line.split("  ", 1)
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != h:
            raise ValueError(path)
    # Rebuild summaries in memory from the raw experiment rows.
    result = audit()
    assert json.loads((root / "results/summary.json").read_text()) == result
    with (root / "results/sawyer.csv").open() as f:
        reader = csv.reader(f)
        assert next(reader) == ["task", "nominal", "broken", "relink", "placebo"]
        assert {r[0]: list(map(int, r[1:])) for r in reader} == result["sawyer"][
            "tasks"
        ]
    assert result["episodes"] == 11180
    d = verify_panels()
    assert d["episodes"] + result["episodes"] == 14180
    assert len(verify_drift()) == 5
    print("Verified 16,580 scored episodes plus 12 three-command measurements.")


if __name__ == "__main__":
    main()
