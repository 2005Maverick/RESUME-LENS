"""Semantic requirement alignment with sentence embeddings.

Whole-document embeddings blur a resume into one vector (and MiniLM truncates
at 256 tokens). Instead we align each job *requirement line* with its most
similar resume line (greedy max-similarity alignment, as in BERTScore,
Zhang et al., ICLR 2020) and average over requirements:

    semantic = mean_r  max_l  cos(emb(r), emb(l))

This catches paraphrases TF-IDF misses ("neural networks" ~ "deep learning")
and tells the user *which* resume line supports each requirement.

The model is optional: if sentence-transformers or the model is unavailable,
the signal is switched off and the rest of the system still works.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .sections import classify_lines, line_weight

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MIN_LINE_CHARS = 12
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Alignment:
    requirement: str
    best_line: str
    similarity: float


@lru_cache(maxsize=1)
def _model():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(MODEL_NAME)
    except Exception as exc:  # missing package, no network, no cache
        log.warning("semantic signal disabled: %s", exc)
        return None


def available() -> bool:
    return _model() is not None


_CACHE: dict[str, np.ndarray] = {}  # line -> unit vector; lines repeat across runs


def _embed_many(lines: list[str]) -> np.ndarray:
    missing = list(dict.fromkeys(ln for ln in lines if ln not in _CACHE))
    if missing:  # batch-encode new lines once, then serve from cache
        vecs = _model().encode(missing, normalize_embeddings=True, batch_size=64)
        _CACHE.update(zip(missing, vecs))
    return np.vstack([_CACHE[ln] for ln in lines])


def content_lines(text: str) -> list[tuple[str, float]]:
    """(line, trust weight) for meaningful lines; claims (lists, objectives) weigh less."""
    out = []
    for raw, label in classify_lines(text):
        line = re.sub(r"^[\s\-*•▪●◦]+", "", raw).strip()
        if label != "heading" and len(line) >= MIN_LINE_CHARS and not line.endswith(":"):
            out.append((line, line_weight(label)))
    return out


def requirement_lines(jd_text: str) -> list[str]:
    """Bulleted JD lines are the requirements; fall back to all content lines."""
    bullets = [re.sub(r"^[\s\-*•]+", "", ln).strip() for ln in jd_text.splitlines()
               if re.match(r"^\s*[-*•]", ln)]
    return [b for b in bullets if len(b) >= 4] or [ln for ln, _ in content_lines(jd_text)]


def align(jd_text: str, resume_text: str) -> tuple[float, list[Alignment]] | None:
    """Return (semantic score in [0,1], per-requirement alignments) or None.

    Similarity to a claim line (skills list, objective) is multiplied by its
    trust weight, so copying the job ad into an Objective cannot max this out.
    """
    if not available():
        return None
    reqs, weighted = requirement_lines(jd_text), content_lines(resume_text)
    if not reqs or not weighted:
        return 0.0, []
    lines = [ln for ln, _ in weighted]
    trust = np.array([w for _, w in weighted])
    sims = (_embed_many(reqs) @ _embed_many(lines).T) * trust[None, :]
    best = sims.argmax(axis=1)
    aligns = [Alignment(r, lines[j], float(sims[i, j])) for i, (r, j) in enumerate(zip(reqs, best))]
    score = float(np.clip(sims.max(axis=1), 0, 1).mean())
    return score, aligns
