"""Evaluate ranking quality against blind-labelled gold sets.

    python evaluate.py                     # dev data (rounds 1+2): ablation + bootstrap CI
    python evaluate.py --tune              # also grid-search weights (leave-one-job-out CV)
    python evaluate.py --split test        # untouched final test set (run once, at the end)
    python evaluate.py --split test1       # round-2 data when it was still the v1 test set

Metrics (standard in information retrieval):
  NDCG@5    quality of the top 5, graded relevance (Jarvelin & Kekalainen, 2002)
  P@1       is the top-ranked candidate one of the best-graded ones?
  Spearman  rank correlation of score vs. gold grade over all pairs
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from resumelens.io_utils import load_folder, read_document
from resumelens.matcher import DEFAULT_GATE, DEFAULT_WEIGHTS, extract_features, score_features

ROOT = Path(__file__).resolve().parent
# Round 1 (eval/) was dev from the start. Round 2 (eval/dev2) was the v1 TEST set;
# after v1 failed on it, it became development data and round 3 (eval/test) is new.
SPLITS = {"dev": [ROOT / "eval", ROOT / "eval" / "dev2"],
          "test1": [ROOT / "eval" / "dev2"],
          "test": [ROOT / "eval" / "test"]}
RESULTS = {"dev": ROOT / "eval", "test1": ROOT / "eval" / "dev2", "test": ROOT / "eval" / "test"}
SAMPLE_SETS = ["", "holdout", "test"]  # samples/, samples/holdout (round 2), samples/test (round 3)
JOB_DIRS = [ROOT / "samples" / s / "jobs" for s in SAMPLE_SETS]
RESUME_DIRS = [ROOT / "samples" / s / "resumes" for s in SAMPLE_SETS]
K = 5

FULL, BASELINE = "Full model (ours)", "TF-IDF only (baseline)"
ABLATIONS = {
    BASELINE: ({"text": 1.0}, 0.0),
    "Skills only": ({"skill": 1.0}, 0.0),
    "Semantic only": ({"semantic": 1.0}, 0.0),
    "Skills + TF-IDF (v1)": ({"skill": 0.65, "text": 0.35}, 0.0),
    "Full, no exp. gate": (DEFAULT_WEIGHTS, 0.0),
    FULL: (DEFAULT_WEIGHTS, DEFAULT_GATE),
}


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k: int = K) -> float:
    dcg = sum((2 ** rel.get(n, 0) - 1) / math.log2(i + 2) for i, n in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def load_gold(split: str = "dev") -> dict[str, dict[str, int]]:
    """Merge the gold files of a split: {job: {resume: grade}}."""
    gold: dict[str, dict[str, int]] = {}
    for folder in SPLITS[split]:
        path = folder / "gold.json"
        if not path.exists():
            raise SystemExit(f"{path} missing - run: python eval/build_gold.py {folder}")
        for job, rel in json.loads(path.read_text(encoding="utf-8")).items():
            clash = {n for n in rel if n in gold.get(job, {}) and gold[job][n] != rel[n]}
            if clash:
                raise ValueError(f"conflicting gold grades for {job}: {clash}")
            gold.setdefault(job, {}).update(rel)
    return gold


@lru_cache(maxsize=1)
def all_resumes() -> dict[str, str]:
    out: dict[str, str] = {}
    for d in RESUME_DIRS:
        if d.exists() and any(d.glob("*.txt")):
            out.update(load_folder(d))
    return out


def job_text(job: str) -> str:
    for d in JOB_DIRS:
        if (d / f"{job}.txt").exists():
            return read_document(d / f"{job}.txt")
    raise FileNotFoundError(job)


@lru_cache(maxsize=None)
def job_features(job: str, pool: tuple[str, ...]):
    """NLP features for one job's candidate pool (computed once, reused by every config)."""
    resumes = all_resumes()
    return tuple(extract_features(job_text(job), {n: resumes[n] for n in pool}))


def _scores(gold, job, weights, gate) -> dict[str, float]:
    feats = list(job_features(job, tuple(sorted(gold[job]))))
    return {r.name: r.score for r in score_features(feats, weights, gate)}


def evaluate(weights, gate, gold, jobs=None) -> dict[str, float]:
    jobs = jobs or list(gold)
    ndcgs, p1s, xs, ys = [], [], [], []
    for j in jobs:
        s, rel = _scores(gold, j, weights, gate), gold[j]
        ranked = sorted(s, key=s.get, reverse=True)
        ndcgs.append(ndcg_at_k(ranked, rel))
        p1s.append(float(rel[ranked[0]] == max(rel.values())))
        xs += [s[n] for n in rel]
        ys += [rel[n] for n in rel]
    return {"NDCG@5": float(np.mean(ndcgs)), "P@1": float(np.mean(p1s)),
            "Spearman": float(spearmanr(xs, ys).statistic)}


def bootstrap_diff(gold, a, b, iters: int = 1000, seed: int = 7) -> tuple[float, float, float]:
    """Paired bootstrap over candidates: 95% CI of NDCG(a) - NDCG(b), and P(a > b)."""
    rng = np.random.default_rng(seed)
    scored = {j: [_scores(gold, j, *cfg) for cfg in (a, b)] for j in gold}
    diffs = []
    for _ in range(iters):
        d = []
        for j, rel in gold.items():
            names = list(rel)
            pool = [names[i] for i in rng.integers(0, len(names), len(names))]
            sub = {f"{n}#{i}": rel[n] for i, n in enumerate(pool)}  # duplicates stay distinct
            ndcg = [ndcg_at_k(sorted(sub, key=lambda k, s=s: -s[k.split("#")[0]]), sub)
                    for s in scored[j]]
            d.append(ndcg[0] - ndcg[1])
        diffs.append(np.mean(d))
    diffs = np.array(diffs)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float((diffs > 0).mean())


def weight_grid(step: float = 0.05):
    n = round(1 / step)
    for i, j in itertools.product(range(n + 1), repeat=2):
        if i + j <= n:
            w = {"skill": i * step, "text": j * step, "semantic": 1 - (i + j) * step}
            yield {k: round(v, 2) for k, v in w.items() if v > 1e-9}


def tune(gold) -> dict:
    """Grid-search weights + gate; leave-one-job-out CV gives an honest held-out estimate."""
    configs = [(w, g) for w in weight_grid() for g in (0.0, 0.25, 0.5, 0.75, 1.0)]

    def best_on(jobs):
        return max(configs, key=lambda c: evaluate(*c, gold, jobs)["NDCG@5"])

    folds = []
    for held_out in gold:
        w, g = best_on([j for j in gold if j != held_out])
        folds.append({"held_out": held_out, "weights": w, "gate": g,
                      "held_out_NDCG@5": round(evaluate(w, g, gold, [held_out])["NDCG@5"], 3)})
    return {"cv_folds": folds,
            "cv_mean_NDCG@5": round(float(np.mean([f["held_out_NDCG@5"] for f in folds])), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLITS), default="dev")
    ap.add_argument("--tune", action="store_true", help="grid-search weights with CV")
    args = ap.parse_args()
    gold = load_gold(args.split)
    report = {name: evaluate(w, g, gold) for name, (w, g) in ABLATIONS.items()}

    print(f"\n[{args.split}] {len(gold)} jobs, {sum(map(len, gold.values()))} labelled pairs\n")
    print(f"{'Model':<26}{'NDCG@5':>8}{'P@1':>6}{'Spearman':>10}")
    for name, m in report.items():
        print(f"{name:<26}{m['NDCG@5']:>8.3f}{m['P@1']:>6.2f}{m['Spearman']:>10.3f}")

    lo, hi, p = bootstrap_diff(gold, ABLATIONS[FULL], ABLATIONS[BASELINE])
    print(f"\nFull vs TF-IDF baseline, NDCG@5 gain: 95% CI [{lo:+.3f}, {hi:+.3f}], "
          f"better in {p:.0%} of 1000 bootstrap samples")
    out = {"split": args.split, "ablation": report,
           "bootstrap_vs_tfidf": {"ci95": [lo, hi], "p_better": p}}
    if args.tune:
        out["tuning"] = tune(gold)
        print("\nLeave-one-job-out tuning:")
        for f in out["tuning"]["cv_folds"]:
            print(f"  held out {f['held_out']:<22} best on others {f['weights']} gate {f['gate']}"
                  f"  -> held-out NDCG@5 {f['held_out_NDCG@5']:.3f}")
        print(f"  mean held-out NDCG@5: {out['tuning']['cv_mean_NDCG@5']:.3f}")
    (RESULTS[args.split] / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
