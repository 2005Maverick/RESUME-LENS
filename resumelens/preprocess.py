"""Text cleaning and tokenisation.

Kept dependency-free on purpose (no NLTK data downloads needed): we use
scikit-learn's English stop-word list and a light rule-based normaliser.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Tokens like "c++", "c#", "node.js", ".net", "ci/cd" must survive tokenisation.
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#./-]*[a-z0-9+#]|[a-z0-9]")
YEARS_RE = re.compile(r"(?<![\d.])(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)

STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | {
    "experience", "work", "working", "using", "strong", "good", "knowledge",
    "ability", "team", "role", "candidate", "required", "preferred", "plus",
}


def normalise(text: str) -> str:
    """Lower-case, strip accents, unify whitespace and bullets."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.lower()
    text = re.sub(r"[••▪●◦*]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str, drop_stop_words: bool = True) -> list[str]:
    """Split normalised text into tokens, keeping tech tokens like c++ intact."""
    tokens = TOKEN_RE.findall(normalise(text))
    tokens = [t.rstrip(".") for t in tokens]
    if drop_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return tokens


MONTHS_RE = re.compile(r"(?<![\d.])(\d{1,3})\s*(?:months?|mos?)\b", re.IGNORECASE)
SINCE_RE = re.compile(r"\bsince\s+((?:19|20)\d{2})\b", re.IGNORECASE)
OPEN_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*(?:-|–|to)\s*(?:present|current|now|date)\b",
                           re.IGNORECASE)
# Degree words only: "Research Associate, a university institute (2022 - present)" is work.
EDUCATION_RE = re.compile(r"\b(b\.?\s?tech|m\.?\s?tech|b\.?e\b|degree|bachelor|master|b\.?sc|"
                          r"m\.?sc|b\.?des|b\.?com|mba|ph\.?d|student|semester)", re.IGNORECASE)
FRESHER_RE = re.compile(r"\b(fresher|fresh graduate|no (?:work )?experience)\b", re.IGNORECASE)


NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_WORD_RE = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b(?=\s*\+?\s*(?:years?|yrs?|months?))",
                            re.IGNORECASE)


def _number_words_to_digits(text: str) -> str:
    """'about four years' -> 'about 4 years' (only before a time unit)."""
    return NUMBER_WORD_RE.sub(lambda m: str(NUMBER_WORDS[m.group(1).lower()]), text)


def extract_years(text: str, current_year: int | None = None) -> float | None:
    """Years of experience from explicit mentions, or None.

    Understands "3+ years", "1.5 yrs", "four years", "18 months"; if no total
    is stated, falls back to "since 2019" / "2021 - present". Date ranges on
    education lines are ignored ("B.Tech 2022 - present" is not work).
    """
    year_now = current_year or date.today().year
    text = _number_words_to_digits(text)
    explicit = [float(m) for m in YEARS_RE.findall(text)]
    explicit += [int(m) / 12 for m in MONTHS_RE.findall(text)]
    if explicit:  # a stated total beats dates, which can overlap or be stale
        return round(max(explicit), 1)
    found = []
    for line in text.splitlines():
        if EDUCATION_RE.search(line):
            continue
        for start in SINCE_RE.findall(line) + OPEN_RANGE_RE.findall(line):
            if int(start) <= year_now:
                found.append(float(year_now - int(start)))
    if found:
        return round(max(found), 1)
    return 0.0 if FRESHER_RE.search(text) else None  # None = not stated (unknown)
