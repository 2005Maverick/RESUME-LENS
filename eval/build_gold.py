"""Merge two blind labellers (+ adjudication) into the gold set and report agreement.

    python eval/build_gold.py [eval/holdout]

Inputs (in eval/, or the folder given): items.md, labels_A.csv, labels_B.csv, and adjudicated.csv
(item_id,grade) for the items the two labellers disagreed on.
Output: eval/gold.json  {job: {resume: grade}} and eval/agreement.json.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

EVAL = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
ITEM_RE = re.compile(r"^\|\s*(\d+)\s*\|\s*samples/(?:\w+/)?jobs/(\w+)\.txt\s*\|"
                     r"\s*samples/(?:\w+/)?resumes/(\w+)\.txt")


def read_items() -> dict[int, tuple[str, str]]:
    items = {}
    for line in (EVAL / "items.md").read_text(encoding="utf-8").splitlines():
        if m := ITEM_RE.match(line):
            items[int(m[1])] = (m[2], m[3])
    return items


def read_grades(name: str) -> dict[int, int]:
    path = EVAL / name
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        rows = {int(r["item_id"]): int(r["grade"]) for r in csv.DictReader(fh)}
    bad = {k: v for k, v in rows.items() if v not in (0, 1, 2, 3)}
    if bad:
        raise ValueError(f"{name}: grades outside 0-3: {bad}")
    return rows


def main() -> None:
    items = read_items()
    a, b, adj = read_grades("labels_A.csv"), read_grades("labels_B.csv"), read_grades("adjudicated.csv")
    if set(a) != set(items) or set(b) != set(items):
        raise SystemExit("labels_A / labels_B must grade every item")
    ids = sorted(items)
    disagree = [i for i in ids if a[i] != b[i]]
    missing = [i for i in disagree if i not in adj]
    if missing:
        raise SystemExit(f"adjudication missing for items {missing}")

    gold: dict[str, dict[str, int]] = {}
    for i in ids:
        job, resume = items[i]
        gold.setdefault(job, {})[resume] = adj[i] if i in adj else a[i]

    stats = {
        "items": len(ids),
        "exact_agreement": round(1 - len(disagree) / len(ids), 3),
        "within_one_grade": round(sum(abs(a[i] - b[i]) <= 1 for i in ids) / len(ids), 3),
        "cohen_kappa_quadratic": round(cohen_kappa_score(
            [a[i] for i in ids], [b[i] for i in ids], weights="quadratic"), 3),
        "adjudicated_items": len(disagree),
    }
    (EVAL / "gold.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")
    (EVAL / "agreement.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
