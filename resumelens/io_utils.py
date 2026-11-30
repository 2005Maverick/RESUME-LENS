"""Read resumes from .txt or .pdf."""
from __future__ import annotations

from pathlib import Path

SUPPORTED = {".txt", ".pdf"}


def read_document(path: str | Path) -> str:
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED:
        raise ValueError(f"unsupported file type {p.suffix!r}; use .txt or .pdf")
    if p.suffix.lower() == ".pdf":
        return pdf_bytes_to_text(p.read_bytes())
    return p.read_text(encoding="utf-8", errors="replace")


def pdf_bytes_to_text(data: bytes) -> str:
    from io import BytesIO

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(data))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if not text.strip():
        raise ValueError("PDF has no extractable text (scanned image?)")
    return text


def load_folder(folder: str | Path) -> dict[str, str]:
    """Map file stem -> text for every supported file in a folder."""
    files = sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in SUPPORTED)
    if not files:
        raise FileNotFoundError(f"no .txt/.pdf files in {folder}")
    return {f.stem: read_document(f) for f in files}
