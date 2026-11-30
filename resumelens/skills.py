"""Skill extraction with a curated taxonomy + alias matching (dictionary NER).

Each canonical skill has aliases ("js" -> "javascript", "ml" -> "machine
learning"). Matching is done on n-grams (1..4 tokens) so multi-word skills
like "natural language processing" are found as one entity.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .preprocess import normalise, tokenize
from .sections import classify_lines, line_weight

TAXONOMY_PATH = Path(__file__).resolve().parent.parent / "data" / "skills.json"

REQUIRED_HEADINGS = ("requirement", "must have", "must-have", "qualification",
                     "what you need", "responsibilit", "you have", "skills")
PREFERRED_HEADINGS = ("nice to have", "nice-to-have", "preferred", "bonus",
                      "good to have", "plus")


@dataclass(frozen=True)
class Taxonomy:
    alias_to_skill: dict[str, str]
    skill_to_category: dict[str, str]
    max_ngram: int
    implies: dict[str, tuple[str, ...]] = None  # "pandas" -> ("python",)


IMPLIED_WEIGHT = 0.8  # using pandas is strong but indirect evidence of Python


@lru_cache(maxsize=4)
def load_taxonomy(path: str = str(TAXONOMY_PATH)) -> Taxonomy:
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    implies = {k: tuple(v) for k, v in raw.pop("_implies", {}).items()}
    alias_to_skill: dict[str, str] = {}
    skill_to_category: dict[str, str] = {}
    for category, skills in raw.items():
        for skill, aliases in skills.items():
            skill_to_category[skill] = category
            for alias in [skill, *aliases]:
                key = " ".join(tokenize(alias, drop_stop_words=False))
                if not key:
                    raise ValueError(f"empty alias for skill {skill!r}")
                alias_to_skill[key] = skill
    unknown = {s for k, v in implies.items() for s in (k, *v)} - set(skill_to_category)
    if unknown:
        raise ValueError(f"_implies mentions unknown skills: {sorted(unknown)}")
    max_ngram = max(len(a.split()) for a in alias_to_skill)
    return Taxonomy(alias_to_skill, skill_to_category, max_ngram, implies)


def extract_skills(text: str, taxonomy: Taxonomy | None = None) -> set[str]:
    """Return canonical skills mentioned in text (longest match wins)."""
    tax = taxonomy or load_taxonomy()
    tokens = tokenize(text, drop_stop_words=False)
    found: set[str] = set()
    i = 0
    while i < len(tokens):
        for n in range(min(tax.max_ngram, len(tokens) - i), 0, -1):
            gram = " ".join(tokens[i:i + n])
            if gram in tax.alias_to_skill:
                found.add(tax.alias_to_skill[gram])
                i += n
                break
        else:
            i += 1
    return found


def extract_skill_evidence(text: str, taxonomy: Taxonomy | None = None) -> dict[str, float]:
    """Map skill -> evidence strength.

    1.0 if the skill appears in a line about work/projects (used in context),
    CLAIM_WEIGHT (0.6) if it only appears in skill lists, keyword lists or an
    objective/summary (see sections.py). Implied skills get IMPLIED_WEIGHT of
    their source. This stops keyword-stuffed resumes beating real experience.
    """
    tax = taxonomy or load_taxonomy()
    evidence: dict[str, float] = {}
    for line, label in classify_lines(text):
        weight = line_weight(label)
        for skill in extract_skills(line, tax):
            evidence[skill] = max(evidence.get(skill, 0.0), weight)
    for skill, weight in list(evidence.items()):  # one hop: pandas -> python
        for implied in (tax.implies or {}).get(skill, ()):
            evidence[implied] = max(evidence.get(implied, 0.0), weight * IMPLIED_WEIGHT)
    return evidence


_SPAN_CACHE: dict[int, re.Pattern] = {}


def _span_regex(tax: Taxonomy) -> re.Pattern:
    if id(tax) in _SPAN_CACHE:
        return _SPAN_CACHE[id(tax)]
    aliases = sorted(tax.alias_to_skill, key=len, reverse=True)  # longest first
    parts = [r"[\s\-]+".join(re.escape(t) for t in a.split()) for a in aliases]
    pattern = re.compile(r"(?<![a-z0-9])(" + "|".join(parts) + r")(?![a-z0-9+#])", re.I)
    _SPAN_CACHE[id(tax)] = pattern
    return pattern


def find_skill_spans(text: str, taxonomy: Taxonomy | None = None) -> list[tuple[int, int, str]]:
    """(start, end, canonical skill) for each skill mention in the ORIGINAL text, for highlighting."""
    tax = taxonomy or load_taxonomy()
    spans = []
    for m in _span_regex(tax).finditer(text):
        key = " ".join(tokenize(m.group(0), drop_stop_words=False))
        if key in tax.alias_to_skill:
            spans.append((m.start(), m.end(), tax.alias_to_skill[key]))
    return spans


def _heading_kind(line: str) -> str | None:
    clean = normalise(line).rstrip(":")
    if len(clean.split()) > 6:
        return None
    if any(h in clean for h in PREFERRED_HEADINGS):
        return "preferred"
    if any(h in clean for h in REQUIRED_HEADINGS):
        return "required"
    return None


SkillGroup = frozenset  # a requirement satisfied by ANY skill in the group


def _line_groups(line: str, tax: Taxonomy) -> list[SkillGroup]:
    """'PyTorch or TensorFlow' -> one group {pytorch, tensorflow}; else one group per skill."""
    skills = extract_skills(line, tax)
    if len(skills) > 1 and re.search(r"\bor\b", line, re.I):
        return [frozenset(skills)]
    return [frozenset([s]) for s in skills]


def split_jd_skills(jd_text: str, taxonomy: Taxonomy | None = None) -> dict[str, list[SkillGroup]]:
    """Split JD requirements into required vs preferred skill groups.

    Section headings ("Requirements:", "Nice to have:") set the section;
    skills outside any recognised section count as required (conservative).
    A line saying 'preferred' / 'a plus' inline is preferred too.
    """
    tax = taxonomy or load_taxonomy()
    required: list[SkillGroup] = []
    preferred: list[SkillGroup] = []
    section = "required"
    for line in jd_text.splitlines():
        kind = _heading_kind(line)
        if kind:
            section = kind
        inline_pref = re.search(r"\b(preferred|nice to have|bonus|a plus)\b", line, re.I)
        target = preferred if (section == "preferred" or inline_pref) else required
        for group in _line_groups(line, tax):
            if group not in required and group not in target:
                target.append(group)
    req_skills = set().union(*required) if required else set()
    preferred = [g for g in preferred if not g & req_skills]
    return {"required": required, "preferred": preferred}


def group_label(group: SkillGroup) -> str:
    return " or ".join(sorted(group))
