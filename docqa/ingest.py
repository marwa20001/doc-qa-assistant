"""Load documents and split them into overlapping chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    heading: str
    text: str


SUPPORTED = {".txt", ".md", ".pdf"}


def read_document(path: Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:  # optional dependency
            raise RuntimeError("install pypdf to read PDF files") from e
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="replace")


def _sections(text: str):
    """Split Markdown into (heading, body) sections; plain text is one section."""
    heading, buf = "", []
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            if buf:
                yield heading, "\n".join(buf)
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if buf:
        yield heading, "\n".join(buf)


def chunk_text(doc: str, text: str, max_words: int = 120, overlap: int = 30) -> list[Chunk]:
    """Chunk within sections so a chunk never mixes two topics; overlap keeps
    sentences that straddle a boundary retrievable from either side."""
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    chunks = []
    for heading, body in _sections(text):
        words = body.split()
        if not words:
            continue
        start = 0
        while True:
            piece = words[start : start + max_words]
            chunks.append(Chunk(f"{doc}#{len(chunks)}", doc, heading, " ".join(piece)))
            if start + max_words >= len(words):
                break
            start += max_words - overlap
    return chunks


def load_folder(folder, **kw) -> list[Chunk]:
    out = []
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            out.extend(chunk_text(p.stem, read_document(p), **kw))
    return out
