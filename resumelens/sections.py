"""Claim vs. evidence: classify each resume line.

A recruiter trusts "Built FastAPI services handling 2M requests" more than a
line in a Skills list or an Objective that repeats the job ad. Each line gets
one label:
  list      Skills / Tools section, an inline "Skills: ..." line, or a keyword
            list (4+ comma-separated items averaging <= 3 words each)
  summary   Objective / Summary / Profile section: self-description
  evidence  everything else - sentences about work, projects, results

Skill coverage and semantic alignment discount `list` and `summary` lines
(CLAIM_WEIGHT). Years of experience ignore only `list` lines - a summary
saying "3 years of experience" is normal, but "2+ years" inside a pasted
skills list is not a fact about the candidate.
"""
from __future__ import annotations

import re

CLAIM_WEIGHT = 0.6

LIST_HEADINGS = {"skills", "key skills", "technical skills", "tools", "technologies",
                 "tech stack", "core competencies", "certificates", "certifications"}
SUMMARY_HEADINGS = {"objective", "career objective", "summary", "profile", "about me"}
OTHER_HEADINGS = {"experience", "work experience", "employment", "projects", "education",
                  "publications", "achievements", "responsibilities", "internships"}
INLINE_LIST_RE = re.compile(r"^\s*(skills|tools|technologies|tech stack|key skills)\b[^:]*:", re.I)
INLINE_SUMMARY_RE = re.compile(r"^\s*(objective|career objective)\s*:", re.I)


def _heading(line: str) -> str | None:
    clean = re.sub(r"[^a-z ]", " ", line.lower())
    clean = " ".join(clean.split())
    known = LIST_HEADINGS | SUMMARY_HEADINGS | OTHER_HEADINGS
    if not clean or (clean not in known and not (line.strip().endswith(":") and len(clean.split()) <= 4)):
        return None
    if clean in LIST_HEADINGS:
        return "list"
    if clean in SUMMARY_HEADINGS:
        return "summary"
    return "evidence"


def is_keyword_list(line: str) -> bool:
    parts = [p.strip() for p in re.split(r"[,;|]", line) if p.strip()]
    if len(parts) < 4:
        return False
    return sum(len(p.split()) for p in parts) / len(parts) <= 3.0


def classify_lines(text: str) -> list[tuple[str, str]]:
    """[(line, label)] with label in {'list', 'summary', 'evidence', 'heading'}."""
    out, section = [], "evidence"
    for line in text.splitlines():
        kind = _heading(line)
        if kind:
            section = kind
            out.append((line, "heading"))
        elif INLINE_LIST_RE.match(line) or is_keyword_list(line):
            out.append((line, "list"))
        elif INLINE_SUMMARY_RE.match(line):
            out.append((line, "summary"))
        else:
            out.append((line, section))
    return out


def line_weight(label: str) -> float:
    return 1.0 if label in ("evidence", "heading") else CLAIM_WEIGHT


def years_text(text: str) -> str:
    """Lines usable for years of experience: everything except skill lists."""
    return "\n".join(line for line, label in classify_lines(text) if label != "list")
