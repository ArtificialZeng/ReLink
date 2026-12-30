"""Compare complete or partial reproductions in original job order."""

import json, sys
from pathlib import Path
from audit import read, runs

base = Path(sys.argv[1])
case_names = sorted(i.stem for i in runs.glob("*.jsonl") if (base / i.name).is_file())
if not case_names:
    raise SystemExit("No matching JSONL files")
errors = 0
for key in case_names:
    ref = read(key)
    current = list(map(json.loads, (base / (key + ".jsonl")).read_text().splitlines()))
    if len(current) != len(ref):
        raise ValueError((key, len(current), len(ref)))
    exact = changed = 0
    first = None
    for n, (a, b) in enumerate(zip(ref, current)):
        for r in (a, b):
            r.pop("policy_cpu_ms", None)
        if a != b and not first:
            first = (n, [k for k in a if a[k] != b.get(k)])
        if a != b:
            errors += 1
        exact += int(a == b)
        changed += int(a.get("success") != b.get("success"))
    print(
        key,
        exact,
        "of",
        len(ref),
        "match, changed success count",
        changed,
        "first different row and fields",
        first,
    )
if errors:
    raise SystemExit(1)
