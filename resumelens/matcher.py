"""Hybrid resume <-> job-description matching.

Three signals, each in [0, 1]:
  skill     evidence-weighted coverage of the JD's skill requirements
  text      TF-IDF cosine (word 1-2 grams, sublinear tf)            - lexical
  semantic  requirement-to-line embedding alignment (MiniLM)         - meaning

base  = w_skill*skill + w_text*text + w_semantic*semantic
score = base * (1 - gate + gate * experience_fit)

Experience is a multiplicative *gate*, like an ATS knock-out rule: missing
"N+ years" scales the whole match down, and copying the JD's wording cannot
buy that back.

Features are computed once (`extract_features`) and scored cheaply
(`score_features`), so weight search and UI sliders do not recompute NLP.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import semantic
from .preprocess import extract_years, tokenize
from .sections import years_text
from .skills import (SkillGroup, Taxonomy, extract_skill_evidence, group_label,
                     load_taxonomy, split_jd_skills)

SIGNALS = ("skill", "text", "semantic")
# Fixed BEFORE any labels existed (equal skill/meaning, a little wording, half gate).
# `evaluate.py --tune` grid-searches alternatives with leave-one-job-out CV; the
# tuned weights jumped between folds (3 jobs is too few to learn from), so we
# keep this simple prior rather than an overfitted optimum. See README.
DEFAULT_WEIGHTS = {"skill": 0.45, "text": 0.10, "semantic": 0.45}
# v2: the labelling guideline says short experience lowers a fit by "about one grade"
# (of 0-3), i.e. ~30% - so the gate can remove at most 30%. v1 used 0.5 and
# over-punished on test set 1 (see README, "What the first test taught us").
DEFAULT_GATE = 0.3
PREFERRED_WEIGHT = 0.5  # a preferred skill counts half a required one


@dataclass(frozen=True)
class Features:
    """Everything the scorer needs for one (job, resume) pair."""
    name: str
    signals: dict[str, float | None]
    experience_fit: float
    matched_required: list[str]
    missing_required: list[str]
    matched_preferred: list[str]
    missing_preferred: list[str]
    extra_skills: list[str]
    skill_evidence: dict[str, float]
    top_terms: list[str]
    alignments: list[semantic.Alignment]
    years_found: float | None
    years_asked: float | None


@dataclass(frozen=True)
class MatchResult:
    features: Features
    score: float
    contributions: dict[str, float] = field(default_factory=dict)
    multiplier: float = 1.0

    def __getattr__(self, item):  # result.matched_required etc. read through
        if item == "features":  # not set yet (e.g. while unpickling): avoid recursion
            raise AttributeError(item)
        return getattr(self.features, item)

    @property
    def verdict(self) -> str:
        # Thresholds calibrated on the DEV gold set: midpoints between the median
        # scores of adjacent grades (0: .13, 1: .26, 2: .40, 3: .51); never on hold-out.
        if self.score >= 0.47:
            return "Strong match"
        if self.score >= 0.33:
            return "Good match"
        if self.score >= 0.20:
            return "Partial match"
        return "Weak match"


def _group_credit(group: SkillGroup, evidence: dict[str, float]) -> float:
    return max((evidence.get(s, 0.0) for s in group), default=0.0)


def _skill_coverage(evidence: dict[str, float], req: list[SkillGroup],
                    pref: list[SkillGroup]) -> float:
    """Evidence-weighted share of requirement groups met; preferred weigh half."""
    total = len(req) + PREFERRED_WEIGHT * len(pref)
    if total == 0:
        return 0.0
    got = (sum(_group_credit(g, evidence) for g in req)
           + PREFERRED_WEIGHT * sum(_group_credit(g, evidence) for g in pref))
    return got / total


def _split(found: set[str], groups: list[SkillGroup]) -> tuple[list[str], list[str]]:
    matched = sorted(set().union(*(g & found for g in groups))) if groups else []
    missing = sorted(group_label(g) for g in groups if not g & found)
    return matched, missing


def _experience_fit(found: float | None, asked: float | None) -> float:
    if asked is None:
        return 1.0  # JD does not ask, so nobody is penalised
    if found is None:
        return 1.0  # not stated: we only penalise what we can see (a fresher says so -> 0)
    return min(found / asked, 1.0)


def _analyzer(text: str) -> list[str]:
    toks = tokenize(text)
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]


def _tfidf(jd: str, resumes: list[str]) -> tuple[np.ndarray, list[list[str]]]:
    """Cosine of each resume to the JD, plus the top shared terms."""
    vec = TfidfVectorizer(analyzer=_analyzer, sublinear_tf=True)
    matrix = vec.fit_transform([jd, *resumes])  # rows are L2-normalised
    jd_vec = matrix[0]
    sims = (matrix[1:] @ jd_vec.T).toarray().ravel()
    vocab = np.array(vec.get_feature_names_out())
    top_terms = []
    for i in range(1, matrix.shape[0]):
        contrib = matrix[i].multiply(jd_vec).toarray().ravel()
        idx = [j for j in np.argsort(contrib)[::-1][:8] if contrib[j] > 0]
        top_terms.append(vocab[idx].tolist())
    return sims, top_terms


def extract_features(jd_text: str, resumes: dict[str, str], use_semantic: bool = True,
                     taxonomy: Taxonomy | None = None) -> list[Features]:
    """Run all NLP once for a job and its candidate pool."""
    if not jd_text.strip():
        raise ValueError("job description is empty")
    if not resumes:
        raise ValueError("no resumes given")
    tax = taxonomy or load_taxonomy()
    groups = split_jd_skills(jd_text, tax)
    req, pref = groups["required"], groups["preferred"]
    jd_all = set().union(*req, *pref)
    years_asked = extract_years(jd_text)
    names = list(resumes)
    sims, terms = _tfidf(jd_text, [resumes[n] for n in names])

    feats = []
    for i, name in enumerate(names):
        text = resumes[name]
        evidence = extract_skill_evidence(text, tax)
        found = set(evidence)
        sem = semantic.align(jd_text, text) if use_semantic else None
        years = extract_years(years_text(text))  # ignore "2+ years" pasted into skill lists
        m_req, x_req = _split(found, req)
        m_pref, x_pref = _split(found, pref)
        feats.append(Features(
            name=name,
            signals={"skill": _skill_coverage(evidence, req, pref), "text": float(sims[i]),
                     "semantic": sem[0] if sem else None},
            experience_fit=_experience_fit(years, years_asked),
            matched_required=m_req, missing_required=x_req,
            matched_preferred=m_pref, missing_preferred=x_pref,
            extra_skills=sorted(found - jd_all), skill_evidence=evidence,
            top_terms=terms[i], alignments=sem[1] if sem else [],
            years_found=years, years_asked=years_asked,
        ))
    return feats


def _active_weights(weights: dict[str, float], feats: list[Features]) -> dict[str, float]:
    """Drop signals that are unavailable (e.g. no embedding model) and renormalise."""
    live = {k: w for k, w in weights.items()
            if w > 0 and all(f.signals.get(k) is not None for f in feats)}
    total = sum(live.values())
    if total == 0:
        raise ValueError("no available signal has a positive weight")
    return {k: w / total for k, w in live.items()}


def validate_params(weights: dict[str, float], gate: float) -> None:
    if set(weights) - set(SIGNALS):
        raise ValueError(f"unknown signals {set(weights) - set(SIGNALS)}")
    if min(weights.values()) < 0 or abs(sum(weights.values()) - 1.0) > 1e-6:
        raise ValueError(f"weights must be >= 0 and sum to 1, got {weights}")
    if not 0.0 <= gate <= 1.0:
        raise ValueError("experience_gate must be between 0 and 1")


def score_features(feats: list[Features], weights: dict[str, float] | None = None,
                   experience_gate: float = DEFAULT_GATE) -> list[MatchResult]:
    """Cheap scoring step: combine precomputed signals, best-first."""
    w = dict(weights) if weights is not None else dict(DEFAULT_WEIGHTS)
    validate_params(w, experience_gate)
    w = _active_weights(w, feats)
    out = []
    for f in feats:
        contrib = {k: wk * f.signals[k] for k, wk in w.items()}
        mult = 1 - experience_gate + experience_gate * f.experience_fit
        out.append(MatchResult(f, round(sum(contrib.values()) * mult, 4),
                               {k: round(v, 4) for k, v in contrib.items()}, round(mult, 4)))
    return sorted(out, key=lambda r: r.score, reverse=True)


def rank(jd_text: str, resumes: dict[str, str], weights: dict[str, float] | None = None,
         experience_gate: float = DEFAULT_GATE, use_semantic: bool = True,
         taxonomy: Taxonomy | None = None) -> list[MatchResult]:
    """Score every resume against the JD and return them best-first."""
    if weights is not None:
        validate_params(weights, experience_gate)
    feats = extract_features(jd_text, resumes, use_semantic, taxonomy)
    return score_features(feats, weights, experience_gate)
