"""Build the project report (.docx), then let Word update fields and export a PDF.

    python report/build_report.py [output_dir]
"""
from __future__ import annotations

import sys
from pathlib import Path

from docx_helpers import Numbering, header_footer, new_document
from report_part1 import chapter1, chapter2, chapter3, chapter4, front_matter
from report_part2 import appendices, chapter5, chapter6, chapter7, chapter8, chapter9, references

OUT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
NAME = "ResumeLens_Project_Report"


def build() -> Path:
    doc = new_document()
    num = Numbering()
    header_footer(doc, "ResumeLens — Explainable Resume–Job Matching  ·  B.Tech NLP Project Report")
    front_matter(doc, num)
    for chapter in (chapter1, chapter2, chapter3, chapter4, chapter5, chapter6, chapter7, chapter8,
                    chapter9, references, appendices):
        chapter(doc, num)
    doc.core_properties.title = "ResumeLens: Explainable Resume–Job Matching"
    doc.core_properties.author = "Pranav Singh Puri; Aniruddh Vijayvargia"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{NAME}.docx"
    doc.save(path)
    return path


def word_finalise(path: Path) -> Path:
    """Open in Word: update TOC / list of figures / SEQ fields, save, export PDF."""
    import win32com.client as win32
    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(path))
        doc.Fields.Update()
        for i in range(1, doc.TablesOfContents.Count + 1):
            doc.TablesOfContents(i).Update()
        for i in range(1, doc.TablesOfFigures.Count + 1):
            doc.TablesOfFigures(i).Update()
        doc.Save()
        pdf = path.with_suffix(".pdf")
        doc.ExportAsFixedFormat(str(pdf), 17)  # wdExportFormatPDF
        pages = doc.ComputeStatistics(2)  # wdStatisticPages
        words = doc.ComputeStatistics(0)
        doc.Close(False)
        print(f"pages={pages} words={words}")
        return pdf
    finally:
        word.Quit()


if __name__ == "__main__":
    p = build()
    print("wrote", p)
    print("pdf", word_finalise(p))
