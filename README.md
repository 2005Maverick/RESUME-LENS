# ResumeLens — Explainable NLP Resume ↔ Job Matching

B.Tech final-year NLP project, School of Computer Science, UPES Dehradun.
**Team:** Pranav Singh Puri, Aniruddh Vijayvargia · **Guide:** Mr. Sushil Ghildiyal ·
**Code:** <https://github.com/2005Maverick/RESUME-LENS>
 Paste a job ad, add resumes (TXT/PDF). ResumeLens ranks
the candidates and **splits every score into the evidence behind it**: which required skills
were shown in real work, which resume line supports each requirement, and whether the
experience asked for is there.

> Evaluation numbers below are filled from `eval/*/results.json`. See the **Evaluation**
> section and `docs/VIVA.md` for how they were produced and what they do and do not prove.

## The problem

Recruiters skim hundreds of resumes per opening. Keyword filters (and plain TF-IDF) are easy
to game by pasting the job ad into a resume, and they never explain themselves. ResumeLens
combines three NLP signals and treats **claims** differently from **evidence**.

## Pipeline

```
Resume (TXT/PDF) ─► text extraction ─► line classifier: evidence | skill-list | objective/summary
                                            │
          ┌─────────────────────────────────┼─────────────────────────────────┐
   Skill NER (dictionary +           Sentence embeddings              Years of experience
   aliases + implication)            (MiniLM): each job               ("3+ yrs", "four years",
   evidence-weighted coverage        requirement ↔ best resume        "since 2019", "Fresher";
   of required / preferred           line, BERTScore-style            skill lists ignored)
   skill groups ("X or Y")           max alignment                            │
          │                                 │                                 │
          └──────── 0.45 × skill + 0.10 × TF-IDF + 0.45 × semantic ───────────┘
                                            │
                    × experience gate: (1 − 0.3 + 0.3 × min(years / asked, 1))
                                            ▼
                      ranked shortlist + per-candidate explanation
```

| NLP technique | File |
|---|---|
| Normalisation, tokenisation keeping `c++`, `node.js`, `ci/cd` | `resumelens/preprocess.py` |
| Discourse/section structure: claim vs evidence line classification | `resumelens/sections.py` |
| Dictionary NER, alias normalisation, longest n-gram match, skill implication (pandas ⇒ Python) | `resumelens/skills.py`, `data/skills.json` |
| Coordination handling ("PyTorch **or** TensorFlow" = one requirement) | `skills.py` |
| Vector-space model: TF-IDF (1–2 grams, sublinear tf), cosine | `resumelens/matcher.py` |
| Sentence embeddings (all-MiniLM-L6-v2) + max-similarity alignment | `resumelens/semantic.py` |
| Rule-based information extraction (years, number words, date ranges) | `preprocess.py` |
| IR evaluation: NDCG@5, P@1, Spearman, paired bootstrap CI, ablation, CV | `evaluate.py` |
| Annotation: guideline, two blind labellers, adjudication, Cohen's κ | `eval/` |

## Evaluation — how it was done

1. **Data.** 4 + 1 job ads and 40 fictional resumes, written by a separate agent that never saw
   the scoring code, with deliberately hard cases: keyword stuffers, paraphrasers, career
   switchers, over/under-experienced candidates.
2. **Labels.** Each (job, resume) pair graded 0–3 by **two independent blind labellers** following
   `eval/guideline.md`; disagreements settled by an adjudicator. Agreement is reported as
   Cohen's quadratic-weighted κ.
3. **Three rounds, never tuning on a test set:**

| Round | Pairs | Role | Labeller κ |
|---|---|---|---|
| 1 (`eval/`) | 60 | development | 0.96 |
| 2 (`eval/dev2/`) | 60 | **v1's test set** → after v1 failed, became development data | 0.95 |
| 3 (`eval/test/`) | 70 | **final test** for the frozen v2, run once | 0.86 |

### What the first test taught us (v1 → v2)

v1 scored well on round 1 but **failed on round 2** (NDCG@5 0.660 — worse than TF-IDF's 0.685).
Diagnosis (`eval/dev2/results_v1_as_test.json`):

- The experience gate had only *seemed* to stop keyword stuffers, because round 1's stuffer was a
  fresher. Round 2's stuffer pasted "2+ years" into his skills list and ranked **#1**.
- Unstated years were punished like a fresher, sinking a strong researcher to #8.
- The gate could halve a score, harsher than the labelling guideline ("about one grade").

v2 fixed the causes, not the symptoms: one **claim-vs-evidence** rule now discounts skill lists
and objectives in *every* signal (skills, semantic, years); unknown years are neutral; the gate
strength (0.3) is derived from the guideline. Then a brand-new round 3 was labelled for the
final test.

### Results

**Final test (round 3, 70 pairs, 5 jobs, run once on the frozen v2)** — `python evaluate.py --split test`

| Model | NDCG@5 | P@1 | Spearman |
|---|---|---|---|
| TF-IDF only (baseline) | 0.904 | 0.80 | 0.677 |
| Skills only | 0.894 | 0.80 | 0.716 |
| Semantic only | 0.849 | 0.60 | 0.723 |
| Full, no experience gate | 0.910 | 0.80 | 0.750 |
| **Full model (v2)** | **0.910** | **0.80** | **0.761** |

Honest reading: v2 ranks the *whole* pool best (Spearman 0.76 vs 0.68), but on top-5 quality it
only **ties** TF-IDF. The NDCG@5 gain's 95% bootstrap CI is [−0.21, +0.14], so no significant
difference. This test set is easy at the top (4 of 5 jobs have 10 candidates; TF-IDF already
reaches 0.90), and labeller agreement was lower (κ 0.86, 79% exact; most splits were 0-vs-1
"adjacent field" calls).

**Development data (rounds 1+2, 120 pairs)** — `python evaluate.py`: v2 NDCG@5 **0.935** vs
TF-IDF 0.702, P@1 1.00 vs 0.25, gain CI [+0.016, +0.433]. These numbers are optimistic: this
data was used for error analysis.

**v1 on its own test (round 2)**: NDCG@5 0.660 vs TF-IDF 0.685 → the failure that led to v2.

**Weight tuning** (`--tune`, leave-one-job-out): tuned weights scored 0.819 on held-out jobs vs
0.935 for the fixed prior, so the fixed prior is kept.

Takeaway for the report: the claim-vs-evidence design clearly beats keyword matching on the
hard, adversarial cases (stuffers, paraphrasers) and improves whole-list ranking. On an easy
test set it is **no worse** than TF-IDF at the top, while also explaining itself.

**Limitations (say these before an examiner does):** fictional resumes; 5 job ads is few, so
confidence intervals are wide; the skill dictionary is hand-built (46 skills, 76 aliases, 17 implication rules); labels come from
LLM annotators following a written guideline, not from recruiters; a short sentence with many
commas can be mistaken for a keyword list (found after the final test, recorded as an
expected-failure test rather than silently fixed). The honest next step is 100+
real anonymised resumes labelled by two people.

## Run it

```powershell
git clone https://github.com/2005Maverick/RESUME-LENS.git
cd RESUME-LENS
pip install -r requirements.txt
streamlit run app.py                                   # web app
python cli.py samples/jobs/ml_engineer.txt samples/resumes
python evaluate.py                                     # dev table (+ --tune for weight search)
python evaluate.py --split test                        # final test table
python -m pytest -q                                    # unit + behaviour tests
```

The first run downloads the MiniLM model (~90 MB) once. Without it, ResumeLens still runs
on skills + TF-IDF and says so in the sidebar.

## Layout

```
resumelens/   preprocess · sections · skills · semantic · matcher · io_utils
ui/           HTML components for the Streamlit app
data/         skills.json (taxonomy, aliases, implications)
samples/      jobs + resumes (round 1), holdout/ (round 2), test/ (round 3)
eval/         guideline, items, labels A/B, adjudication, gold, results — per round
app.py  cli.py  evaluate.py  tests/  docs/VIVA.md
```
