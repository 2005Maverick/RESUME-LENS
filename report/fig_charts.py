"""Result charts for the report (reads eval/ outputs, recomputes scores).

    python report/fig_charts.py
"""
from __future__ import annotations

import csv
import textwrap

import numpy as np
from matplotlib.patches import FancyBboxPatch

from fig_common import (AQUA, BLUE, INK, INK2, MAGENTA, ORANGE, ROOT, SEQ, VIOLET, YELLOW, canvas,
                        load, plt, save)
from evaluate import ABLATIONS, BASELINE, FULL, _scores, job_features, load_gold, ndcg_at_k
from resumelens import semantic
from resumelens.io_utils import read_document
from resumelens.matcher import DEFAULT_GATE, DEFAULT_WEIGHTS, score_features

SHORT = {"TF-IDF only (baseline)": "TF-IDF\n(baseline)", "Skills only": "Skills\nonly",
         "Semantic only": "Semantic\nonly", "Skills + TF-IDF (v1)": "Skills +\nTF-IDF",
         "Full, no exp. gate": "Full,\nno gate", "Full model (ours)": "Full\nmodel (v2)"}
MODEL_COL = {"TF-IDF only (baseline)": "#9a9994", "Skills only": ORANGE, "Semantic only": AQUA,
             "Skills + TF-IDF (v1)": YELLOW, "Full, no exp. gate": MAGENTA, "Full model (ours)": BLUE}


def value_labels(ax, bars, fmt="{:.3f}", dy=0.012, size=8):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(b.get_height()),
                ha="center", fontsize=size, color=INK)


def claims():
    fig, ax = canvas(10, 3.3)
    rows = [("Skills: Python, Django, FastAPI, Docker, AWS", "list", 0.6, ORANGE),
            ("Objective: Backend Developer (Python) for a fintech app", "summary", 0.6, YELLOW),
            ("Built Django REST APIs for loan applications, 600k users", "evidence", 1.0, AQUA),
            ("Cut p95 latency from 1.8 s to 400 ms by rewriting PostgreSQL queries", "evidence", 1.0, AQUA)]
    for x, t in [(0.1, "Resume line"), (6.6, "Label"), (8.0, "Trust weight")]:
        ax.text(x, 3.15, t, fontsize=9, color=INK2, fontweight="bold", va="top")
    for i, (line, lab, w, col) in enumerate(rows):
        y = 2.45 - i * 0.68
        ax.text(0.1, y, line, fontsize=9.5, color=INK, va="center")
        ax.add_patch(FancyBboxPatch((6.6, y - 0.18), 1.0, 0.36, boxstyle="round,pad=0.02",
                                    fc=col, ec="none", alpha=0.25))
        ax.text(7.1, y, lab, ha="center", va="center", fontsize=9)
        ax.add_patch(plt.Rectangle((8.0, y - 0.12), 1.6 * w, 0.24, color=col))
        ax.text(8.0 + 1.6 * w + 0.08, y, f"{w:.1f}", va="center", fontsize=9)
    save(fig, "fig_claims.png")


def ablation_test():
    res = load("eval/test/results.json")["ablation"]
    names = list(res)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
    for ax, metric in zip(axes, ["NDCG@5", "P@1", "Spearman"]):
        vals = [res[n][metric] for n in names]
        bars = ax.bar(x, vals, width=0.66, color=[MODEL_COL[n] for n in names],
                      edgecolor="white", linewidth=1.5)
        value_labels(ax, bars, "{:.2f}", size=7.5)
        ax.set_xticks(x, [SHORT[n] for n in names], fontsize=7)
        ax.set_ylim(0, 1.1)
        ax.set_title(metric)
        ax.grid(axis="x", visible=False)
    save(fig, "fig_ablation_test.png")


def rounds():
    v1 = load("eval/dev2/results_v1_as_test.json")["ablation"]
    dev = load("eval/results.json")["ablation"]
    test = load("eval/test/results.json")["ablation"]
    groups = ["Round 2\n(v1's test)", "Rounds 1+2\n(v2 development)", "Round 3\n(v2 final test)"]
    base = [r[BASELINE]["NDCG@5"] for r in (v1, dev, test)]
    ours = [r[FULL]["NDCG@5"] for r in (v1, dev, test)]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    b1 = ax.bar(x - 0.18, base, 0.34, color="#9a9994", label="TF-IDF baseline", edgecolor="white")
    b2 = ax.bar(x + 0.18, ours, 0.34, color=BLUE, label="Our model (v1 in round 2, v2 after)",
                edgecolor="white")
    value_labels(ax, b1)
    value_labels(ax, b2)
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("NDCG@5")
    ax.set_title("Top-5 ranking quality across the three evaluation rounds")
    ax.legend(loc="upper left", ncols=2, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_rounds.png")


def ndcg_at_k_curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    ks = range(1, 11)
    for ax, split, title in [(axes[0], "dev", "Development (rounds 1+2, 120 pairs)"),
                             (axes[1], "test", "Final test (round 3, 70 pairs)")]:
        gold = load_gold(split)
        for name, (w, g) in ABLATIONS.items():
            ys = []
            for k in ks:
                vals = []
                for j, rel in gold.items():
                    s = _scores(gold, j, w, g)
                    vals.append(ndcg_at_k(sorted(s, key=s.get, reverse=True), rel, k))
                ys.append(np.mean(vals))
            lw = 2.6 if name == FULL else 1.4
            ax.plot(list(ks), ys, color=MODEL_COL[name], lw=lw, marker="o", ms=4,
                    label=SHORT[name].replace("\n", " "))
        ax.set_title(title)
        ax.set_xlabel("k (cut-off)")
        ax.set_xticks(list(ks))
        ax.set_ylim(0.3, 1.02)
    axes[0].set_ylabel("NDCG@k")
    axes[1].legend(fontsize=7.5, loc="lower right", ncols=2)
    save(fig, "fig_ndcg_k.png")


def per_job_heatmap():
    gold = load_gold("test")
    jobs = list(gold)
    names = list(ABLATIONS)
    m = np.zeros((len(names), len(jobs)))
    for i, n in enumerate(names):
        w, g = ABLATIONS[n]
        for j, job in enumerate(jobs):
            s = _scores(gold, job, w, g)
            m[i, j] = ndcg_at_k(sorted(s, key=s.get, reverse=True), gold[job])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(m, cmap="Blues", vmin=0.4, vmax=1.0, aspect="auto")
    for i in range(len(names)):
        for j in range(len(jobs)):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if m[i, j] > 0.8 else INK)
    ax.set_xticks(range(len(jobs)), [j.replace("_", " ").title() + f"\n(n={len(gold[j])})" for j in jobs],
                  fontsize=8)
    ax.set_yticks(range(len(names)), [SHORT[n].replace("\n", " ") for n in names], fontsize=8)
    ax.grid(False)
    ax.set_title("NDCG@5 per job, final test")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    save(fig, "fig_per_job.png")


def agreement():
    rounds_ = {"Round 1": "eval", "Round 2": "eval/dev2", "Round 3": "eval/test"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    data = {k: load(f"{v}/agreement.json") for k, v in rounds_.items()}
    x = np.arange(3)
    b1 = ax.bar(x - 0.18, [data[r]["exact_agreement"] for r in rounds_], 0.34, color=BLUE,
                label="Exact agreement", edgecolor="white")
    b2 = ax.bar(x + 0.18, [data[r]["cohen_kappa_quadratic"] for r in rounds_], 0.34, color=ORANGE,
                label="Cohen's κ (quadratic)", edgecolor="white")
    value_labels(ax, b1, "{:.2f}")
    value_labels(ax, b2, "{:.2f}")
    ax.set_xticks(x, list(rounds_))
    ax.set_ylim(0, 1.15)
    ax.set_title("Inter-annotator agreement")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    left = np.zeros(3)
    golds = {k: load(f"{v}/gold.json") for k, v in rounds_.items()}
    for g in range(4):
        c = np.array([sum(v == g for rel in golds[r].values() for v in rel.values()) for r in rounds_], float)
        ax.barh(list(rounds_), c, left=left, color=SEQ[g], label=f"Grade {g}", edgecolor="white", linewidth=1.5)
        for i, cc in enumerate(c):
            if cc >= 4:
                ax.text(left[i] + cc / 2, i, int(cc), ha="center", va="center", fontsize=8,
                        color="white" if g >= 2 else INK)
        left += c
    ax.invert_yaxis()
    ax.set_title("Gold grade distribution (number of pairs)")
    ax.legend(ncols=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="y", visible=False)
    save(fig, "fig_agreement.png")


def confusion():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, (name, folder) in zip(axes, [("Round 1", "eval"), ("Round 2", "eval/dev2"), ("Round 3", "eval/test")]):
        a = {int(r["item_id"]): int(r["grade"]) for r in csv.DictReader(open(ROOT / folder / "labels_A.csv"))}
        b = {int(r["item_id"]): int(r["grade"]) for r in csv.DictReader(open(ROOT / folder / "labels_B.csv"))}
        m = np.zeros((4, 4), int)
        for k in a:
            m[a[k], b[k]] += 1
        ax.imshow(m, cmap="Blues", vmin=0, vmax=max(10, m.max()))
        for i in range(4):
            for j in range(4):
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=9,
                        color="white" if m[i, j] > m.max() * 0.6 else INK,
                        fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xlabel("Labeller B grade")
        ax.set_ylabel("Labeller A grade")
        ax.set_title(f"{name}  (n={len(a)}, off-diagonal={int(m.sum() - np.trace(m))})", fontsize=10)
        ax.grid(False)
    save(fig, "fig_confusion.png")


def score_by_grade():
    gold = load_gold("dev")
    by = {g: [] for g in range(4)}
    for j in gold:
        s = _scores(gold, j, DEFAULT_WEIGHTS, DEFAULT_GATE)
        for n, g in gold[j].items():
            by[g].append(s[n])
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    parts = ax.boxplot([by[g] for g in range(4)], widths=0.45, patch_artist=True,
                       medianprops={"color": INK, "lw": 1.5})
    for patch, c in zip(parts["boxes"], SEQ):
        patch.set(facecolor=c, alpha=0.85, edgecolor=INK2)
    rng = np.random.default_rng(1)
    for g in range(4):
        ax.scatter(g + 1 + rng.uniform(-0.12, 0.12, len(by[g])), by[g], s=10, color=INK, alpha=0.5, zorder=3)
    for t, lab in [(0.20, "Partial ≥ 0.20"), (0.33, "Good ≥ 0.33"), (0.47, "Strong ≥ 0.47")]:
        ax.axhline(t, color=ORANGE, lw=1, ls="--")
        ax.text(4.55, t, lab, va="center", fontsize=8, color=INK2)
    ax.set_xticks(range(1, 5), [f"Grade {g}\n(n={len(by[g])})" for g in range(4)])
    ax.set_xlim(0.5, 5.4)
    ax.set_ylabel("Model score")
    ax.set_title("Model score vs. blind gold grade (development, 120 pairs)")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_score_by_grade.png")


def scatter_test():
    gold = load_gold("test")
    xs, ys, base = [], [], []
    for j in gold:
        s = _scores(gold, j, DEFAULT_WEIGHTS, DEFAULT_GATE)
        t = _scores(gold, j, *ABLATIONS[BASELINE])
        for n, g in gold[j].items():
            xs.append(g)
            ys.append(s[n])
            base.append(t[n])
    rng = np.random.default_rng(3)
    jit = rng.uniform(-0.15, 0.15, len(xs))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    from scipy.stats import spearmanr
    for ax, vals, col, name in [(axes[0], base, "#9a9994", "TF-IDF baseline"), (axes[1], ys, BLUE, "Full model (v2)")]:
        ax.scatter(np.array(xs) + jit, vals, s=16, color=col, alpha=0.75, edgecolor="white", lw=0.5)
        rho = spearmanr(xs, vals).statistic
        ax.set_title(f"{name}: Spearman ρ = {rho:.3f}")
        ax.set_xlabel("Gold grade")
        ax.set_xticks(range(4))
    axes[0].set_ylabel("Score")
    save(fig, "fig_scatter_test.png")


def decomposition():
    gold = load_gold("dev")
    job = "backend_python"
    res = score_features(list(job_features(job, tuple(sorted(gold[job])))))[:10][::-1]
    names = [r.name for r in res]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    left = np.zeros(len(names))
    for key, col, lab in [("skill", BLUE, "Skills"), ("semantic", AQUA, "Meaning (embeddings)"),
                          ("text", YELLOW, "Wording (TF-IDF)")]:
        vals = np.array([r.contributions.get(key, 0) * r.multiplier for r in res])
        ax.barh(names, vals, left=left, color=col, label=lab, edgecolor="white", linewidth=1.5)
        left += vals
    lost = np.array([sum(r.contributions.values()) * (1 - r.multiplier) for r in res])
    ax.barh(names, lost, left=left, color="#ecebe7", hatch="///", edgecolor="#b9b8b3",
            label="Removed by experience gate")
    for i, r in enumerate(res):
        ax.text(left[i] + lost[i] + 0.01, i, f"{r.score:.2f}   gold {gold[job][r.name]}", va="center",
                fontsize=8, color=INK2)
    ax.set_xlim(0, 0.82)
    ax.set_xlabel("Contribution to final score")
    ax.set_title("Score decomposition — Backend Developer (Python), top 10 of 30")
    ax.legend(ncols=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.14))
    ax.grid(axis="y", visible=False)
    save(fig, "fig_decomposition.png")


def alignment_heatmap():
    """Requirement × resume-line cosine matrix for one candidate (MiniLM)."""
    if not semantic.available():
        print("skip heatmap: no model")
        return
    jd = read_document(ROOT / "samples/holdout/jobs/backend_python.txt")
    cv = read_document(ROOT / "samples/holdout/resumes/diya_backend.txt")
    reqs = semantic.requirement_lines(jd)
    weighted = semantic.content_lines(cv)
    lines = [ln for ln, _ in weighted]
    trust = np.array([w for _, w in weighted])
    sims = (semantic._embed_many(reqs) @ semantic._embed_many(lines).T) * trust[None, :]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    im = ax.imshow(sims, cmap="Blues", vmin=0, vmax=0.75, aspect="auto")
    best = sims.argmax(axis=1)
    for i in range(sims.shape[0]):
        for j in range(sims.shape[1]):
            ax.text(j, i, f"{sims[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if sims[i, j] > 0.5 else INK,
                    fontweight="bold" if j == best[i] else "normal")
        ax.add_patch(plt.Rectangle((best[i] - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=2))
    ax.set_yticks(range(len(reqs)), [textwrap.shorten(r, 38) for r in reqs], fontsize=7.5)
    ax.set_xticks(range(len(lines)), [f"L{j + 1}{'*' if trust[j] < 1 else ''}" for j in range(len(lines))],
                  fontsize=7.5)
    ax.grid(False)
    ax.set_xlabel("Resume lines (L1…Ln; * = claim line, similarity × 0.6)")
    ax.set_title(f"Requirement × resume-line cosine, 'diya_backend' vs Backend Developer\n"
                 f"orange = best line per requirement;  S_sem = mean of row maxima = "
                 f"{np.clip(sims.max(1), 0, 1).mean():.3f}", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    save(fig, "fig_alignment_heatmap.png")
    (ROOT / "report" / "figures" / "heatmap_lines.txt").write_text(
        "\n".join(f"L{j + 1}: {ln}" for j, ln in enumerate(lines)), encoding="utf-8")


def bootstrap():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, split, title in [(axes[0], "dev", "Development (rounds 1+2)"),
                             (axes[1], "test", "Final test (round 3)")]:
        gold = load_gold(split)
        scored = {j: [_scores(gold, j, *ABLATIONS[c]) for c in (FULL, BASELINE)] for j in gold}
        rng = np.random.default_rng(7)
        diffs = []
        for _ in range(1000):
            d = []
            for j, rel in gold.items():
                names = list(rel)
                pool = [names[i] for i in rng.integers(0, len(names), len(names))]
                sub = {f"{n}#{i}": rel[n] for i, n in enumerate(pool)}
                nd = [ndcg_at_k(sorted(sub, key=lambda k, s=s: -s[k.split("#")[0]]), sub) for s in scored[j]]
                d.append(nd[0] - nd[1])
            diffs.append(np.mean(d))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        ax.hist(diffs, bins=30, color=BLUE, alpha=0.85, edgecolor="white")
        ax.axvline(0, color=INK, lw=1.2)
        ax.axvspan(lo, hi, color=ORANGE, alpha=0.12)
        ax.set_title(f"{title}\n95% CI [{lo:+.3f}, {hi:+.3f}]")
        ax.set_xlabel("NDCG@5 gain over TF-IDF")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Bootstrap resamples")
    save(fig, "fig_bootstrap.png")


def tuning():
    folds = load("eval/results.json")["tuning"]["cv_folds"]
    jobs = [f["held_out"].replace("_", " ").title() for f in folds]
    vals = [f["held_out_NDCG@5"] for f in folds]
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    bars = ax.bar(jobs, vals, color=MAGENTA, width=0.55, edgecolor="white")
    value_labels(ax, bars, dy=0.015)
    ax.axhline(load("eval/results.json")["ablation"][FULL]["NDCG@5"], color=BLUE, lw=2,
               label="Fixed prior weights (dev NDCG@5)")
    ax.axhline(np.mean(vals), color=MAGENTA, lw=1.2, ls="--", label=f"Tuned, mean held-out = {np.mean(vals):.3f}")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Held-out NDCG@5")
    ax.set_title("Leave-one-job-out grid search: tuned weights generalise worse")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_tuning.png")


if __name__ == "__main__":
    claims()
    ablation_test()
    rounds()
    ndcg_at_k_curves()
    per_job_heatmap()
    agreement()
    confusion()
    score_by_grade()
    scatter_test()
    decomposition()
    alignment_heatmap()
    bootstrap()
    tuning()
