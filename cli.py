"""Rank resumes against a job description from the terminal.

    python cli.py samples/jobs/ml_engineer.txt samples/resumes [--no-semantic]
"""
from __future__ import annotations

import argparse
import sys

from resumelens import rank
from resumelens.io_utils import load_folder, read_document


def fmt(v: float | None) -> str:
    return "  -  " if v is None else f"{v:5.2f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ResumeLens: rank resumes for a job")
    ap.add_argument("job", help="job description (.txt or .pdf)")
    ap.add_argument("resumes", help="folder of resumes (.txt / .pdf)")
    ap.add_argument("--no-semantic", action="store_true", help="skip the embedding model")
    args = ap.parse_args(argv)

    try:
        results = rank(read_document(args.job), load_folder(args.resumes),
                       use_semantic=not args.no_semantic)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"\n{'#':<3}{'Candidate':<22}{'Score':>6}  {'Skill':>5} {'Words':>5} {'Mean.':>5} {'Exp':>5}  Verdict")
    print("-" * 78)
    for i, r in enumerate(results, 1):
        s = r.signals
        print(f"{i:<3}{r.name:<22}{r.score:>6.2f}  {fmt(s['skill'])} {fmt(s['text'])} "
              f"{fmt(s['semantic'])} {r.experience_fit:5.2f}  {r.verdict}")
    best = results[0]
    print(f"\nTop: {best.name}")
    print(f"  matched required : {', '.join(best.matched_required) or '-'}")
    print(f"  missing required : {', '.join(best.missing_required) or '-'}")
    for a in best.alignments[:3]:
        print(f"  '{a.requirement}'  <-  '{a.best_line[:60]}'  ({a.similarity:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
