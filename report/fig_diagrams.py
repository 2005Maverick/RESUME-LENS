"""Architecture and method diagrams for the report.   python report/fig_diagrams.py"""
from __future__ import annotations

import numpy as np

from fig_common import (AQUA, BLUE, INK, INK2, MAGENTA, ORANGE, RED, VIOLET, YELLOW, arrow,
                        box, canvas, diamond, label, plt, save)


def architecture():
    """Five-layer architecture with the artefact each layer produces."""
    fig, ax = canvas(11, 8.2)
    lanes = [("INPUT", 6.75, BLUE), ("PRE-\nPROCESSING", 5.25, ORANGE),
             ("SIGNALS", 3.55, AQUA), ("SCORING", 2.05, YELLOW), ("PRESENTATION", 0.55, VIOLET)]
    for name, y, col in lanes:
        ax.add_patch(plt.Rectangle((0.05, y - 0.15), 10.9, 1.3 if name != "SIGNALS" else 1.55,
                                   fc="#fafaf8", ec="#e4e3df", lw=0.8))
        ax.text(0.55, y + (0.5 if name != "SIGNALS" else 0.62), name, ha="center", va="center",
                fontsize=7.5, color=col, fontweight="bold", rotation=90 if "\n" not in name else 0)
    # input
    for x, t in [(1.2, "Job description\nplain text / pasted"), (3.6, "Resumes\n.txt  |  .pdf (pypdf)"),
                 (6.0, "Skill taxonomy (JSON)\n46 skills, 76 aliases,\n17 implication rules"),
                 (8.5, "all-MiniLM-L6-v2\nsentence encoder,\n384-d vectors")]:
        box(ax, x, 6.75, 2.2, 0.95, t, BLUE, size=8)
    # preprocessing
    for x, t in [(1.2, "Unicode NFKD + lower-case\nbullet / whitespace clean-up"),
                 (3.6, "Tokeniser (regex)\nkeeps c++, c#, node.js, ci/cd"),
                 (6.0, "Line classifier\nevidence | list | summary"),
                 (8.5, "JD parser\nRequired / Preferred, 'X or Y'")]:
        box(ax, x, 5.25, 2.2, 0.95, t, ORANGE, size=8)
    # signals
    sig = [(1.2, "S_skill\nevidence-weighted coverage\nof requirement groups"),
           (3.6, "S_text\nTF-IDF (1–2 grams,\nsublinear tf) cosine"),
           (6.0, "S_sem\nmean over requirements of\nmax cosine to a resume line"),
           (8.5, "E (experience fit)\nmin(years / asked, 1)\nunknown → 1, fresher → 0")]
    for x, t in sig:
        box(ax, x, 3.55, 2.2, 1.2, t, AQUA, size=7.8)
    # scoring
    box(ax, 1.2, 2.05, 4.6, 0.95,
        "base = 0.45·S_skill + 0.10·S_text + 0.45·S_sem\n(a signal missing at run time is dropped;\nthe other weights are renormalised)",
        YELLOW, size=8)
    box(ax, 6.0, 2.05, 2.2, 0.95, "× gate\n1 − 0.3 + 0.3·E", YELLOW, size=8.5, bold=True)
    box(ax, 8.5, 2.05, 2.2, 0.95, "Verdict bands\n0.20 / 0.33 / 0.47\n(calibrated on dev)", YELLOW, size=8)
    # presentation
    for x, t in [(1.2, "Shortlist cards\nsegmented score bars"),
                 (3.6, "Candidate deep-dive\nhighlights + alignment table"),
                 (6.0, "Evaluation tab\n3 rounds, κ, CIs"), (8.5, "CLI · CSV export\nevaluate.py")]:
        box(ax, x, 0.55, 2.2, 0.95, t, VIOLET, size=8)
    # flows
    for x in (2.3, 4.7, 7.1, 9.6):
        arrow(ax, (x, 6.75), (x, 6.2))
        arrow(ax, (x, 5.25), (x, 4.75))
    arrow(ax, (7.1, 5.25), (2.3, 4.75), color=ORANGE, ls="--", rad=0.08)
    arrow(ax, (7.1, 5.25), (9.6, 4.75), color=ORANGE, ls="--")
    for x, tx in [(2.3, 2.3), (4.7, 3.5), (7.1, 4.7)]:
        arrow(ax, (x, 3.55), (tx, 3.0))
    arrow(ax, (9.6, 3.55), (7.1, 3.0))
    arrow(ax, (5.8, 2.52), (6.0, 2.52))
    arrow(ax, (8.2, 2.52), (8.5, 2.52))
    for x in (2.3, 4.7, 7.1, 9.6):
        arrow(ax, (9.6 if x == 9.6 else 7.1, 2.05), (x, 1.5), color=INK2, lw=0.9)
    label(ax, 4.75, 4.95, "line trust weights → skills, semantic, years", size=6.8, color=ORANGE)
    save(fig, "fig_architecture.png")


def dfd():
    """Data-flow diagrams: level 0 (context) and level 1."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw={"width_ratios": [1, 1.6]})
    for ax in axes:
        ax.axis("off")
    ax = axes[0]
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 5)
    ax.add_patch(plt.Circle((2.5, 2.5), 0.95, fc="#eef4fc", ec=BLUE, lw=1.4))
    ax.text(2.5, 2.5, "0.0\nResumeLens\nsystem", ha="center", va="center", fontsize=9, fontweight="bold")
    for (x, y), t in [((0.1, 4.0), "Recruiter"), ((0.1, 0.4), "Candidates"), ((3.6, 4.0), "Embedding\nmodel hub"),
                      ((3.6, 0.4), "Annotators\n(evaluation)")]:
        ax.add_patch(plt.Rectangle((x, y), 1.3, 0.7, fc="white", ec=INK, lw=1.2))
        ax.text(x + 0.65, y + 0.35, t, ha="center", va="center", fontsize=8)
    arrow(ax, (1.0, 4.0), (1.9, 3.2)); label(ax, 0.2, 3.45, "job ad,\nweights", size=7)
    arrow(ax, (1.9, 3.0), (1.25, 4.0), rad=0.3); label(ax, 1.75, 3.8, "ranked list\n+ reasons", size=7)
    arrow(ax, (0.9, 1.1), (1.85, 1.9)); label(ax, 0.15, 1.55, "resumes\n(TXT/PDF)", size=7)
    arrow(ax, (4.1, 4.0), (3.2, 3.2)); label(ax, 3.75, 3.45, "MiniLM weights\n(one-time)", size=7)
    arrow(ax, (4.1, 1.1), (3.2, 1.85)); label(ax, 3.75, 1.5, "gold grades", size=7)
    ax.set_title("(a) Level 0 — context diagram", fontsize=10)

    ax.set_aspect("equal")
    ax = axes[1]
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 5)
    ax.set_aspect("equal")
    procs = [(1.0, 3.9, "1.0\nIngest &\nextract text"), (3.0, 3.9, "2.0\nPre-process\n& classify"),
             (5.0, 3.9, "3.0\nExtract\nsignals"), (7.0, 3.9, "4.0\nScore &\nrank"),
             (7.0, 1.0, "5.0\nExplain &\npresent"), (5.0, 1.0, "6.0\nEvaluate\n(offline)")]
    for x, y, t in procs:
        ax.add_patch(plt.Circle((x, y), 0.62, fc="#eaf8f2", ec=AQUA, lw=1.3))
        ax.text(x, y, t, ha="center", va="center", fontsize=7.5)
    for a, b in [((1.62, 3.9), (2.38, 3.9)), ((3.62, 3.9), (4.38, 3.9)), ((5.62, 3.9), (6.38, 3.9)),
                 ((7.0, 3.28), (7.0, 1.62)), ((6.55, 3.47), (5.45, 1.43))]:
        arrow(ax, a, b)
    stores = [((1.7, 2.3), "D1  skills.json (taxonomy)"), ((4.25, 2.3), "D2  embedding cache"),
              ((0.6, 0.75), "D3  gold labels / results")]
    for (x, y), t in stores:
        ax.plot([x, x + 2.1], [y + 0.45, y + 0.45], color=INK, lw=1)
        ax.plot([x, x + 2.1], [y, y], color=INK, lw=1)
        ax.text(x + 0.08, y + 0.22, t, va="center", fontsize=7.2)
    arrow(ax, (3.0, 2.75), (3.0, 3.28), ls="--")       # D1 -> 2.0 (JD parser)
    arrow(ax, (3.5, 2.75), (4.55, 3.45), ls="--")      # D1 -> 3.0 (skill NER)
    arrow(ax, (5.0, 2.75), (5.0, 3.28), ls="--", style="<|-|>")  # D2 <-> 3.0
    arrow(ax, (2.7, 0.97), (4.38, 1.0), ls="--")       # D3 -> 6.0
    label(ax, 1.45, 4.65, "text", size=7); label(ax, 3.35, 4.65, "tokens, line labels", size=7)
    label(ax, 5.45, 4.65, "4 signals per pair", size=7); label(ax, 7.1, 2.45, "ranked\nresults", size=7)
    label(ax, 5.25, 2.0, "scores", size=7)
    ax.set_title("(b) Level 1 — processes and data stores", fontsize=10)
    save(fig, "fig_dfd.png")


def classifier_flow():
    fig, ax = canvas(10.5, 5.2)
    box(ax, 0.1, 2.2, 1.5, 0.8, "next resume\nline", INK2, bold=True)
    diamond(ax, 2.9, 2.6, 2.2, 1.3, "Heading?\n(known name or\n'Xxx:' ≤ 4 words)")
    box(ax, 2.0, 4.15, 1.8, 0.75, "set current section\n→ label 'heading'", ORANGE, size=7.5)
    diamond(ax, 5.6, 2.6, 2.4, 1.4, "Inline 'Skills:' or\nkeyword list?\n≥4 items, ≤3 words avg")
    box(ax, 4.7, 4.15, 1.8, 0.75, "label = list\nweight 0.6", ORANGE, size=7.5)
    diamond(ax, 8.4, 2.6, 2.1, 1.3, "Inline\n'Objective:'?")
    box(ax, 7.5, 4.15, 1.8, 0.75, "label = summary\nweight 0.6", YELLOW, size=7.5)
    box(ax, 7.35, 0.3, 2.1, 0.85, "label = current section\n(evidence → weight 1.0)", AQUA, size=7.5)
    arrow(ax, (1.6, 2.6), (1.8, 2.6))
    arrow(ax, (2.9, 3.25), (2.9, 4.15)); label(ax, 3.0, 3.55, "yes")
    arrow(ax, (4.0, 2.6), (4.4, 2.6)); label(ax, 4.05, 2.7, "no")
    arrow(ax, (5.6, 3.3), (5.6, 4.15)); label(ax, 5.7, 3.55, "yes")
    arrow(ax, (6.8, 2.6), (7.35, 2.6)); label(ax, 6.9, 2.7, "no")
    arrow(ax, (8.4, 3.25), (8.4, 4.15)); label(ax, 8.5, 3.55, "yes")
    arrow(ax, (8.4, 1.95), (8.4, 1.15)); label(ax, 8.5, 1.5, "no")
    label(ax, 0.1, 0.95, "Section names → label\nSkills, Tools, Tech stack, Certifications → list\n"
                         "Objective, Summary, Profile → summary\nExperience, Projects, Education … → evidence",
          size=7.5, color=INK)
    save(fig, "fig_classifier_flow.png")


def skill_graph():
    """Alias normalisation (left) and one-hop implication graph (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    ax.axis("off")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 4.6)
    ax.set_title("(a) n-gram lookup + alias normalisation", fontsize=10)
    sent = ["Built", "NLP", "apps", "with", "scikit", "learn", "on", "k8s"]
    x = 0.05
    pos = []
    for t in sent:
        w = 0.2 + 0.085 * len(t)
        pos.append((x, w))
        ax.text(x + w / 2, 3.95, t, ha="center", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="#f6f6f4", ec="#d6d5d0"))
        x += w + 0.06
        if x > 4.9:
            break
    spans = [((1,), "nlp", "natural language\nprocessing"), ((4, 5), "scikit learn", "scikit-learn"),
             ((7,), "k8s", "kubernetes")]
    for i, (idx, alias, canon) in enumerate(spans):
        x0 = pos[idx[0]][0]
        x1 = pos[idx[-1]][0] + pos[idx[-1]][1]
        cx = (x0 + x1) / 2
        ax.plot([x0, x0, x1, x1], [3.75, 3.65, 3.65, 3.75], color=BLUE, lw=1.2)
        ax.text(cx, 3.2, f"alias '{alias}'", ha="center", fontsize=7.5, color=INK2)
        tx = 0.85 + i * 1.65
        arrow(ax, (cx, 3.05), (tx, 2.35), color=BLUE, lw=0.9)
        box(ax, tx - 0.75, 1.55, 1.5, 0.8, canon, BLUE, size=7.5)
    label(ax, 0.05, 0.6, "Taxonomy keys are tokenised the same way as text; the matcher tries\n"
                         "n = 4 … 1 at each position and keeps the longest hit (greedy).\n"
                         "Ambiguous aliases (go, rest, express, cv) were removed on purpose.",
          size=7.5, color=INK)

    ax = axes[1]
    ax.axis("off")
    ax.set_xlim(0, 5.5)
    ax.set_ylim(0, 4.6)
    ax.set_title("(b) Implication graph (one hop, × 0.8)", fontsize=10)
    src = ["pandas", "numpy", "scikit-learn", "pytorch", "tensorflow", "transformers",
           "django / flask / fastapi", "react / node.js / typescript", "kubernetes", "power bi / tableau"]
    dst = {"python": 3.95, "machine learning": 3.25, "deep learning": 2.55,
           "natural language\nprocessing": 1.85, "javascript": 1.15, "docker": 0.6, "data analysis": 0.1}
    edges = {"pandas": ["python"], "numpy": ["python"], "scikit-learn": ["python", "machine learning"],
             "pytorch": ["python", "deep learning"], "tensorflow": ["python", "deep learning"],
             "transformers": ["natural language\nprocessing", "deep learning"],
             "django / flask / fastapi": ["python"], "react / node.js / typescript": ["javascript"],
             "kubernetes": ["docker"], "power bi / tableau": ["data analysis"]}
    for i, s in enumerate(src):
        y = 4.15 - i * 0.43
        ax.text(1.55, y, s, ha="right", va="center", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.2", fc="#eaf8f2", ec=AQUA))
        for d in edges[s]:
            ax.plot([1.6, 3.4], [y, dst[d]], color=AQUA, lw=0.9, alpha=0.8)
    for d, y in dst.items():
        ax.text(3.45, y, d, ha="left", va="center", fontsize=7.8,
                bbox=dict(boxstyle="round,pad=0.2", fc="#eef4fc", ec=BLUE))
    save(fig, "fig_skill_graph.png")


def protocol():
    fig, ax = canvas(11.2, 2.9)
    stages = [("Round 1 · 60 pairs\n3 jobs × 20 resumes", "DEVELOPMENT", BLUE),
              ("Build v1\nweights fixed\nbefore labels", "", INK2),
              ("Round 2 · 60 pairs\nnew job + 10 resumes", "v1 TEST → FAILS\n0.660 vs TF-IDF 0.685", RED),
              ("Error analysis → v2\nclaims vs evidence,\nneutral unknown years", "round 2 → development", ORANGE),
              ("Round 3 · 70 pairs\nnew job + 10 resumes", "v2 FINAL TEST\nrun once, frozen", AQUA)]
    x = 0.1
    for i, (t, note, col) in enumerate(stages):
        box(ax, x, 1.15, 1.95, 1.05, t, col, bold=i in (0, 2, 4), size=8)
        if note:
            ax.text(x + 0.975, 0.95, note, ha="center", va="top", fontsize=7.5,
                    color=col if col != INK2 else INK2, fontweight="bold")
        if i < len(stages) - 1:
            arrow(ax, (x + 1.95, 1.67), (x + 2.25, 1.67))
        x += 2.25
    ax.text(0.1, 2.75, "Each round: resumes written by an agent that never saw the scorer · two independent "
                       "blind labellers (0–3) · adjudicator · Cohen's κ", fontsize=8.5, va="top", color=INK)
    save(fig, "fig_protocol.png")


def modules():
    fig, ax = canvas(10.5, 4.6)
    nodes = {"app.py\n(Streamlit UI)": (0.2, 3.5, VIOLET), "cli.py": (2.4, 3.5, VIOLET),
             "evaluate.py\n(metrics, bootstrap, CV)": (4.6, 3.5, VIOLET),
             "eval/build_gold.py\n(κ, adjudication)": (7.6, 3.5, VIOLET),
             "ui/components.py\n(HTML, escaping)": (0.2, 1.9, INK2), "matcher.py\nextract / score / rank": (3.0, 1.9, BLUE),
             "io_utils.py\nTXT / PDF": (6.0, 1.9, BLUE), "skills.py\nNER + implication": (0.9, 0.3, BLUE),
             "semantic.py\nMiniLM alignment": (3.2, 0.3, BLUE), "sections.py\nline classifier": (5.5, 0.3, BLUE),
             "preprocess.py\ntokens, years": (7.8, 0.3, BLUE)}
    cen = {}
    for t, (x, y, c) in nodes.items():
        box(ax, x, y, 2.1, 0.85, t, c, size=7.8)
        cen[t.split("\n")[0]] = (x + 1.05, y + 0.42)
    deps = [("app.py", "ui/components.py"), ("app.py", "matcher.py"), ("app.py", "io_utils.py"),
            ("cli.py", "matcher.py"), ("evaluate.py", "matcher.py"), ("evaluate.py", "io_utils.py"),
            ("ui/components.py", "skills.py"), ("matcher.py", "skills.py"), ("matcher.py", "semantic.py"),
            ("matcher.py", "sections.py"), ("matcher.py", "preprocess.py")]
    for a, b in deps:
        (x0, y0), (x1, y1) = cen[a], cen[b]
        arrow(ax, (x0, y0 - 0.42), (x1, y1 + 0.43), lw=0.8, rad=0.0)
    # same-layer dependencies curve underneath the row
    for a, rad in [("skills.py", 0.25), ("semantic.py", 0.35)]:
        (x0, y0), (x1, _) = cen[a], cen["sections.py"]
        arrow(ax, (x0, 0.3), (x1 - 0.2, 0.3), lw=0.8, rad=rad, color=AQUA)
    label(ax, 3.3, -0.72, "green: same-layer use of sections.py (line trust weights)", size=7, color=AQUA)
    ax.set_ylim(-0.85, 4.6)
    label(ax, 7.6, 2.95, "Package resumelens/ (blue) has no UI\ndependencies: it is importable,\n"
                         "testable and reusable on its own.", size=7.5, color=INK)
    save(fig, "fig_modules.png")


def gate_curve():
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    r = np.linspace(0, 1.4, 200)
    fit = np.minimum(r, 1)
    for g, col, lab in [(0.0, "#9a9994", "g = 0 (ignore experience)"), (0.3, BLUE, "g = 0.3 (v2, from guideline)"),
                        (0.5, ORANGE, "g = 0.5 (v1)"), (1.0, RED, "g = 1 (hard knock-out)")]:
        ax.plot(r, 1 - g + g * fit, color=col, lw=2.2 if g == 0.3 else 1.6, label=lab)
    ax.axvline(1, color=INK2, lw=0.8, ls=":")
    ax.text(1.02, 0.08, "meets the ask", fontsize=8, color=INK2)
    ax.set_xlabel("years found / years asked")
    ax.set_ylabel("score multiplier")
    ax.set_ylim(0, 1.08)
    ax.set_title("Experience gate: multiplier = 1 − g + g·min(years/asked, 1)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "fig_gate_curve.png")


if __name__ == "__main__":
    architecture()
    dfd()
    classifier_flow()
    skill_graph()
    protocol()
    modules()
    gate_curve()
