"""Print extra numbers quoted in the report text (NDCG@k, per-job, counts)."""
from __future__ import annotations

import fig_common  # noqa: F401  (puts project root on sys.path)
from evaluate import ABLATIONS, BASELINE, FULL, _scores, load_gold, ndcg_at_k

for split in ("dev", "test"):
    gold = load_gold(split)
    print(f"[{split}] jobs={len(gold)} pairs={sum(map(len, gold.values()))}")
    for name in (BASELINE, FULL):
        w, g = ABLATIONS[name]
        row = []
        for k in (1, 2, 3, 5, 10):
            vals = []
            for j, rel in gold.items():
                s = _scores(gold, j, w, g)
                vals.append(ndcg_at_k(sorted(s, key=s.get, reverse=True), rel, k))
            row.append(f"@{k}={sum(vals) / len(vals):.3f}")
        print("  ", name, " ".join(row))
    for j, rel in gold.items():
        out = []
        for name in (BASELINE, FULL):
            s = _scores(gold, j, *ABLATIONS[name])
            ranked = sorted(s, key=s.get, reverse=True)
            out.append(f"{ndcg_at_k(ranked, rel):.3f} top={ranked[0]}({rel[ranked[0]]})")
        print(f"   {j:<22} n={len(rel):<3} tfidf {out[0]} | full {out[1]}")
