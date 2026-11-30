"""ResumeLens web app.   Run:  streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from resumelens import semantic
from resumelens.io_utils import load_folder, pdf_bytes_to_text
from resumelens.matcher import DEFAULT_GATE, DEFAULT_WEIGHTS, extract_features, score_features
from ui.components import (CSS, SIGNAL_NAMES, alignment_rows, candidate_card,
                           highlighted_resume, legend)

ROOT = Path(__file__).resolve().parent
SAMPLES, EVAL = ROOT / "samples", ROOT / "eval"

st.set_page_config(page_title="ResumeLens", page_icon="🔎", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner="Reading resumes and running the NLP pipeline…")
def cached_features(jd_text: str, resumes: tuple[tuple[str, str], ...]):
    return extract_features(jd_text, dict(resumes))


@st.cache_resource(show_spinner="Loading the sentence-embedding model…")
def semantic_ready() -> bool:
    return semantic.available()


def read_upload(f) -> str:
    data = f.read()
    return pdf_bytes_to_text(data) if f.name.lower().endswith(".pdf") else data.decode("utf-8", "replace")


def reset_weights() -> None:
    for k, v in DEFAULT_WEIGHTS.items():
        st.session_state[f"w_{k}"] = v
    st.session_state["gate"] = DEFAULT_GATE


# ---------------- sidebar: inputs & model controls ----------------
with st.sidebar:
    st.subheader("Job & candidates")
    use_samples = st.toggle("Use sample data", value=True)
    if use_samples:
        sets = [SAMPLES, SAMPLES / "holdout", SAMPLES / "test"]
        job_files = {p.stem: p for s in sets for p in (s / "jobs").glob("*.txt")}
        job = st.selectbox("Job", sorted(job_files), format_func=lambda s: s.replace("_", " ").title())
        jd_text = job_files[job].read_text(encoding="utf-8")
        resumes = {k: v for s in sets for k, v in load_folder(s / "resumes").items()}
    else:
        jd_text = st.text_area("Job description", height=200, placeholder="Paste the job ad…")
        resumes = {}
        for f in st.file_uploader("Resumes (.txt / .pdf)", type=["txt", "pdf"],
                                  accept_multiple_files=True) or []:
            try:
                resumes[Path(f.name).stem] = read_upload(f)
            except ValueError as exc:
                st.warning(f"{f.name}: {exc}")

    st.subheader("Model")
    sem_ok = semantic_ready()
    if "w_skill" not in st.session_state:
        reset_weights()
    raw = {k: st.slider(SIGNAL_NAMES[k], 0.0, 1.0, key=f"w_{k}", step=0.05,
                        disabled=(k == "semantic" and not sem_ok)) for k in DEFAULT_WEIGHTS}
    gate = st.slider("Experience gate", 0.0, 1.0, key="gate", step=0.05,
                     help="0 = ignore years of experience; 1 = no experience → score 0")
    st.button("Reset to default weights", on_click=reset_weights, use_container_width=True)
    if not sem_ok:
        st.caption("Semantic model unavailable — running on skills + wording only.")

st.markdown('<div class="rl-head"><h1>ResumeLens</h1><p>Explainable resume screening: '
            "every score is split into the evidence behind it.</p></div>", unsafe_allow_html=True)

if not jd_text.strip() or not resumes:
    st.info("Add a job description and at least one resume to start.")
    st.stop()

total = sum(raw.values())
if total == 0:
    st.warning("Give at least one signal a weight above zero.")
    st.stop()
weights = {k: v / total for k, v in raw.items() if v > 0}

feats = cached_features(jd_text, tuple(sorted(resumes.items())))
results = score_features(feats, weights, gate)

tab_rank, tab_one, tab_eval, tab_how = st.tabs(
    ["Shortlist", "Candidate deep-dive", "Evaluation", "How it works"])

# ---------------- shortlist ----------------
with tab_rank:
    left, right = st.columns([3, 1])
    with left:
        st.markdown(legend(), unsafe_allow_html=True)
        for i, r in enumerate(results, 1):
            st.markdown(candidate_card(i, r), unsafe_allow_html=True)
    with right:
        st.metric("Candidates", len(results))
        st.metric("Strong / good", sum(r.verdict in ("Strong match", "Good match") for r in results))
        with st.expander("Job description"):
            st.text(jd_text)
        csv = pd.DataFrame([{"rank": i, "candidate": r.name, "score": r.score, "verdict": r.verdict,
                             "missing_required": "; ".join(r.missing_required)}
                            for i, r in enumerate(results, 1)]).to_csv(index=False)
        st.download_button("Download shortlist (CSV)", csv, "shortlist.csv", "text/csv",
                           use_container_width=True)

# ---------------- deep-dive ----------------
with tab_one:
    pick = st.selectbox("Candidate", [r.name for r in results],
                        format_func=lambda n: f"{n}  ·  {next(r.score for r in results if r.name == n):.2f}")
    r = next(x for x in results if x.name == pick)
    st.markdown(candidate_card([x.name for x in results].index(pick) + 1, r), unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Resume** — <mark class='req'>required</mark> <mark class='pref'>preferred</mark> "
                    "<mark class='other'>other</mark> <mark class='other listed'>only listed</mark>",
                    unsafe_allow_html=True)
        st.markdown(highlighted_resume(resumes[pick], r), unsafe_allow_html=True)
    with c2:
        st.markdown("**Requirement alignment** (sentence embeddings)")
        st.markdown(alignment_rows(r), unsafe_allow_html=True)
        st.markdown("**Shared key terms (TF-IDF)**  \n" + (", ".join(r.top_terms) or "—"))
        if r.missing_required:
            st.warning("Missing required: " + ", ".join(r.missing_required))

# ---------------- evaluation ----------------
def show_split(folder: Path, title: str, blurb: str, results_name: str = "results.json") -> None:
    res_file, agr_file = folder / results_name, folder / "agreement.json"
    st.markdown(f"#### {title}")
    st.caption(blurb)
    if not res_file.exists():
        st.info(f"Not run yet (expected {res_file.relative_to(ROOT)}).")
        return
    res = json.loads(res_file.read_text(encoding="utf-8"))
    if agr_file.exists():
        agr = json.loads(agr_file.read_text(encoding="utf-8"))
        a, b, c = st.columns(3)
        a.metric("Blind-labelled pairs", agr["items"])
        b.metric("Labeller agreement", f"{agr['exact_agreement']:.0%}")
        c.metric("Cohen's κ (quadratic)", f"{agr['cohen_kappa_quadratic']:.2f}")
    table = pd.DataFrame(res["ablation"]).T  # no pandas .style: it needs jinja2
    st.dataframe(table, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in table})
    bs = res["bootstrap_vs_tfidf"]
    st.caption(f"Full model vs TF-IDF baseline — NDCG@5 gain, 95% bootstrap CI "
               f"[{bs['ci95'][0]:+.3f}, {bs['ci95'][1]:+.3f}]; better in {bs['p_better']:.0%} "
               "of 1000 resamples.")
    if "tuning" in res:
        st.caption(f"Grid-searched weights, leave-one-job-out: held-out NDCG@5 = "
                   f"{res['tuning']['cv_mean_NDCG@5']:.3f} (the fixed prior weights do as well, so we keep them).")


with tab_eval:
    st.markdown("Three labelling rounds, two blind labellers each. **A test set is used once**; "
                "when v1 failed its test, that set became development data and a new test was built.")
    show_split(EVAL / "test", "Final test — v2, run once after freezing",
               "New DevOps job ad + 10 new resumes, never seen while building v2. This is the headline.")
    show_split(EVAL / "dev2", "Round 2 — v1's test, where v1 failed",
               "v1 lost to plain TF-IDF here: the experience gate was fooled by a stuffer who pasted "
               "'2+ years' into his skills list, and it punished unstated years. This drove v2.",
               "results_v1_as_test.json")
    show_split(EVAL, "Development data (rounds 1 + 2) — v2",
               "Used for error analysis and verdict thresholds, so these numbers are optimistic.")

# ---------------- how it works ----------------
with tab_how:
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box style="rounded,filled" fillcolor="#ffffff" color="#c9ced6"
  fontname="Helvetica" fontsize=11]; edge [color="#9aa3ad"];
  JD [label="Job ad"]; CV [label="Resume\\n(TXT / PDF)"];
  N [label="Normalise +\\ntokenise"]; S [label="Skill NER\\n+ evidence"]; T [label="TF-IDF\\ncosine"];
  E [label="Sentence embeddings\\nrequirement alignment"]; Y [label="Years of\\nexperience"];
  C [label="Weighted sum\\n× experience gate" fillcolor="#e3f2ec"]; O [label="Ranked shortlist\\n+ explanations"];
  JD -> N; CV -> N; N -> S; N -> T; N -> E; N -> Y; S -> C; T -> C; E -> C; Y -> C; C -> O; }
""")
    st.latex(r"\text{score} = \big(w_s\,\text{skill} + w_t\,\text{tfidf} + w_m\,\text{semantic}\big)"
             r"\times\big(1-g+g\cdot\text{exp\_fit}\big)")
    st.markdown("- **Skill NER**: dictionary of 46 skills with 76 aliases; a skill used in a job or "
                "project counts fully, one only *listed* counts 0.6.\n"
                "- **Semantic**: each job requirement is matched to its most similar resume line "
                "(MiniLM embeddings, BERTScore-style max alignment).\n"
                "- **Experience gate**: multiplies the score, so copying the job ad cannot hide "
                "missing experience.\n- **Skill implication**: using pandas implies Python "
                "(counted at 0.8 strength).\n- Every number is checked against blind-labelled data "
                "— see the Evaluation tab.")
