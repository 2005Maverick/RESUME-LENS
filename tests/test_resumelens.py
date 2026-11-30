import pytest

from evaluate import ndcg_at_k
from resumelens import rank
from resumelens.preprocess import extract_years, tokenize
from resumelens import semantic
from resumelens.skills import (extract_skill_evidence, extract_skills, find_skill_spans,
                               split_jd_skills)
from ui.components import candidate_card, highlighted_resume


# ---------- preprocessing ----------
def test_tokenize_keeps_tech_tokens():
    toks = tokenize("Built APIs in C++, C# and Node.js with CI/CD.")
    assert {"c++", "c#", "node.js", "ci/cd"} <= set(toks)


def test_tokenize_rejects_non_string():
    with pytest.raises(TypeError):
        tokenize(None)


@pytest.mark.parametrize("text,expected", [
    ("1.5 years of internship", 1.5),
    ("3+ yrs and 2 years", 3.0),
    ("Fresher", 0.0),          # stated: zero years
    ("Python developer", None),  # not stated: unknown
    ("2 weeks course", None),
])
def test_extract_years(text, expected):
    assert extract_years(text) == expected


# ---------- skill extraction ----------
def test_aliases_and_multiword_skills():
    skills = extract_skills("Worked on NLP and deep learning with sklearn, k8s and JS")
    assert skills == {"natural language processing", "deep learning",
                      "scikit-learn", "kubernetes", "javascript"}


def test_no_false_positive_on_common_words():
    # "go", "rest", "express", "cv" are normal English here, not skills
    assert extract_skills("Let's go rest, express ideas and send my CV") == set()


def test_or_becomes_one_requirement_group():
    groups = split_jd_skills("Requirements:\n- PyTorch or TensorFlow\n- Python")
    assert frozenset({"pytorch", "tensorflow"}) in groups["required"]
    assert frozenset({"python"}) in groups["required"]


def test_preferred_section_detected():
    groups = split_jd_skills("Requirements:\n- Python\n\nNice to have:\n- Docker")
    assert groups["preferred"] == [frozenset({"docker"})]


def test_listed_only_skill_is_weaker_evidence():
    ev = extract_skill_evidence("Skills: Python, Docker\nBuilt a Python ETL service.")
    assert ev["python"] == 1.0 and ev["docker"] == 0.6


# ---------- matching ----------
JD = "Requirements:\n- Python and SQL\n- 2+ years of experience\nNice to have:\n- Docker"
OFFLINE = {"weights": {"skill": 0.7, "text": 0.3}, "use_semantic": False}


def test_better_resume_ranks_first_and_explains():
    res = rank(JD, {
        "good": "3 years building Python services with SQL and Docker.",
        "bad": "Graphic designer using Photoshop.",
    }, **OFFLINE)
    assert [r.name for r in res] == ["good", "bad"]
    assert res[0].missing_required == [] and res[1].missing_required == ["python", "sql"]
    assert 0.0 <= res[1].score <= res[0].score <= 1.0


def test_experience_gate_penalises_fresher_but_not_unknown():
    res = {r.name: r for r in rank(JD, {
        "senior": "Python and SQL for 3 years.",
        "fresher": "Fresher. Python and SQL.",
    }, **OFFLINE)}
    assert res["senior"].score > res["fresher"].score
    unknown = rank(JD, {"u": "Python and SQL."}, **OFFLINE)[0]
    assert unknown.multiplier == 1.0  # not stated is not punished


def test_keyword_stuffer_loses_to_real_experience():
    """Copying the job ad must not beat a candidate who shows the work."""
    res = rank(JD, {
        "stuffer": "Skills: Python, SQL, Docker. Requirements: Python and SQL, experience. Fresher.",
        "real": "Data engineer, 3 years: built Python pipelines loading SQL warehouses.",
    }, **OFFLINE)
    assert res[0].name == "real"


def test_missing_semantic_signal_is_dropped_not_crashing():
    res = rank(JD, {"a": "Python, 3 years"}, weights={"skill": 0.5, "semantic": 0.5},
               use_semantic=False)
    assert set(res[0].contributions) == {"skill"}


@pytest.mark.parametrize("kwargs", [
    {"weights": {"skill": 0.9, "text": 0.9}},
    {"weights": {"skill": 1.5, "text": -0.5}},
    {"weights": {"magic": 1.0}},
    {"experience_gate": 2.0},
])
def test_bad_parameters_rejected(kwargs):
    with pytest.raises(ValueError):
        rank(JD, {"a": "python"}, use_semantic=False, **kwargs)


def test_empty_inputs_rejected():
    with pytest.raises(ValueError):
        rank("   ", {"a": "python"})
    with pytest.raises(ValueError):
        rank(JD, {})


# ---------- semantic (skipped if the model is not downloaded) ----------
needs_model = pytest.mark.skipif(not semantic.available(), reason="embedding model not available")


@needs_model
def test_semantic_catches_paraphrase_tfidf_misses():
    jd = "Requirements:\n- Deep learning for text"
    res = {r.name: r for r in rank(jd, {
        "para": "Trained neural network language models on news articles.",
        "off": "Managed payroll and employee onboarding.",
    }, weights={"semantic": 1.0}, experience_gate=0.0)}
    assert res["para"].signals["semantic"] > res["off"].signals["semantic"] + 0.15
    assert res["para"].alignments[0].best_line.startswith("Trained")


# ---------- UI safety ----------
def test_skill_spans_map_back_to_original_text():
    t = "Built NLP apps with Scikit-Learn and CI/CD"
    assert [t[a:b] for a, b, _ in find_skill_spans(t)] == ["NLP", "Scikit-Learn", "CI/CD"]


def test_ui_escapes_html_in_resume_and_name():
    res = rank(JD, {"<script>x</script>": "Python <b>SQL</b> 3 years"}, **OFFLINE)[0]
    html = candidate_card(1, res) + highlighted_resume("Python <b>SQL</b> 3 years", res)
    assert "<script>" not in html and "<b>" not in html


# ---------- evaluation ----------
def test_ndcg_perfect_and_worst():
    rel = {"a": 3, "b": 1, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], rel) == pytest.approx(1.0)
    assert ndcg_at_k(["c", "b", "a"], rel) < 0.6


# ---------- experience & skill-implication rules ----------
@pytest.mark.parametrize("text,expected", [
    ("I have worked for about four years in analytics", 4.0),
    ("Developer (July 2023 - present)", 3.0),
    ("Working here since 2021", 5.0),
    ("Mumbai | 1 year experience\nDeveloper (2023 - present)", 1.0),  # stated total wins
    ("B.Tech CSE, IIT Bombay (2022 - present)", None),               # education is not work
])
def test_extract_years_extended(text, expected):
    assert extract_years(text, current_year=2026) == expected


def test_pandas_implies_python_at_lower_strength():
    ev = extract_skill_evidence("Cleaned messy files with pandas every day.")
    assert ev["pandas"] == 1.0 and ev["python"] == pytest.approx(0.8)


def test_explicit_skill_beats_implied():
    ev = extract_skill_evidence("Wrote Python scripts and pandas reports.")
    assert ev["python"] == 1.0


# ---------- claim vs evidence (v2) ----------
from resumelens.sections import classify_lines, is_keyword_list, years_text


def test_keyword_list_detected_but_sentences_are_not():
    assert is_keyword_list("Python, Django, FastAPI, REST APIs, PostgreSQL, Docker")
    assert not is_keyword_list("Built Django REST APIs for loan applications, serving 600k users.")


@pytest.mark.xfail(strict=True, reason="KNOWN LIMITATION (found after the final test, model "
                   "frozen): a short sentence with many commas looks like a keyword list. "
                   "Fix idea for v3: require no verb before calling a line a list.")
def test_comma_heavy_sentence_is_not_a_list():
    assert not is_keyword_list("Built Django APIs, cut latency by 4x, and wrote tests, docs.")


def test_skills_section_is_list_and_objective_is_summary():
    labels = dict(classify_lines("Objective\nBackend developer role\nSkills\nPython, SQL\n"
                                 "Experience\nBuilt Python APIs for payments."))
    assert labels["Backend developer role"] == "summary"
    assert labels["Python, SQL"] == "list"
    assert labels["Built Python APIs for payments."] == "evidence"


def test_years_pasted_into_skills_list_are_ignored():
    text = "Skills\nPython, Django, 2+ years of professional experience, Docker\nEducation: B.Com"
    assert extract_years(years_text(text)) is None


def test_stuffed_resume_skills_count_as_claims():
    ev = extract_skill_evidence("Experience\nPython, Django, FastAPI, Docker, Linux, AWS")
    assert all(v == pytest.approx(0.6) for k, v in ev.items() if k in {"django", "docker"})
