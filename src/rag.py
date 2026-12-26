"""RAG over Vicky's 100 Days of ML notes.

Scaffold-grade retrieval: TF-IDF over paragraph chunks (scikit-learn).
Fast, dependency-light, no API keys needed. Upgrade path: swap
TfidfVectorizer for embeddings without changing the public functions.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from . import config


@dataclass
class Chunk:
    source: str   # e.g. "007 - Gradient Descent - ....md"
    text: str


@dataclass
class Hit:
    source: str
    text: str
    score: float


_index: dict | None = None


def _chunk_markdown(text: str, target: int = config.CHUNK_TARGET_CHARS) -> list[str]:
    """Split markdown into paragraph chunks, merging tiny ones."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 2 <= target or not buf:
            buf = f"{buf}\n\n{p}".strip()
        else:
            chunks.append(buf)
            buf = p
    if buf:
        chunks.append(buf)
    return chunks


def _load_notes(notes_dir: Path) -> list[tuple[str, str]] | None:
    """Return (filename, text) pairs from notes_dir/*.md, else from the
    sibling notes.zip (data/notes.zip) read in memory — the zip is how the
    134 notes ship in the repo (GitHub web upload caps at 100 files).
    Returns None when neither source exists."""
    if notes_dir.is_dir():
        mds = [p for p in sorted(notes_dir.glob("*.md"))
               if p.name.lower() != "index.md"]
        if mds:
            return [(p.name, p.read_text(encoding="utf-8", errors="ignore"))
                    for p in mds]
    notes_zip = notes_dir.parent / "notes.zip"
    if notes_zip.is_file():
        notes: list[tuple[str, str]] = []
        total = 0
        with zipfile.ZipFile(notes_zip) as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                name = Path(info.filename).name  # basename only; never extracted
                if info.is_dir() or not name.lower().endswith(".md"):
                    continue
                if name.lower() == "index.md":
                    continue
                total += info.file_size
                if total > 50 * 1024 * 1024:  # sanity cap vs zip bombs
                    raise ValueError(f"{notes_zip} expands past 50 MB; refusing.")
                text = zf.read(info).decode("utf-8", errors="ignore")
                notes.append((name, text))
        if notes:
            return notes
    return None


def build_index(notes_dir: Path | None = None) -> dict:
    """Load built-in notes (data/notes/*.md, or data/notes.zip) and index."""
    global _index
    notes_dir = notes_dir or config.NOTES_DIR
    loaded = _load_notes(notes_dir)
    if loaded is None:
        if notes_dir != config.NOTES_DIR or config.NOTES_DIR_CONFIGURED:
            raise FileNotFoundError(
                f"Notes dir not found: {notes_dir}. "
                "Set NOTES_DIR env var or copy notes into data/notes/."
            )
        chunks: list[Chunk] = []
    else:
        chunks = []
        for name, text in loaded:
            for c in _chunk_markdown(text):
                chunks.append(Chunk(source=name, text=c))

    if not chunks:
        _index = {"chunks": [], "vectorizer": None, "matrix": None}
        return _index

    vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
    matrix = vectorizer.fit_transform(c.text for c in chunks)
    _index = {"chunks": chunks, "vectorizer": vectorizer, "matrix": matrix}
    print(f"[rag] indexed {len(chunks)} chunks from {notes_dir}")
    return _index


def build_index_from_texts(notes: list[tuple[str, str]]) -> dict:
    """Build a throwaway TF-IDF index from in-memory (name, text) notes."""
    chunks: list[Chunk] = []
    for name, text in notes:
        for c in _chunk_markdown(text):
            chunks.append(Chunk(source=name, text=c))
    if not chunks:
        return {"chunks": [], "vectorizer": None, "matrix": None}
    vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
    matrix = vectorizer.fit_transform(c.text for c in chunks)
    return {"chunks": chunks, "vectorizer": vectorizer, "matrix": matrix}


def retrieve_from(index: dict, query: str, k: int | None = None) -> list[Hit]:
    if not index or not index["chunks"]:
        return []
    k = k or config.TOP_K
    vec = index["vectorizer"].transform([query])
    scores = linear_kernel(vec, index["matrix"]).flatten()
    top = scores.argsort()[::-1][:k]
    chunks: list[Chunk] = index["chunks"]
    return [
        Hit(source=chunks[i].source, text=chunks[i].text, score=float(scores[i]))
        for i in top
        if scores[i] > 0
    ]


def retrieve(query: str, k: int | None = None) -> list[Hit]:
    """Return the top-k most relevant chunks from the built-in notes."""
    global _index
    if _index is None:
        build_index()
    assert _index is not None
    return retrieve_from(_index, query, k)


def index_stats() -> dict:
    global _index
    if _index is None:
        build_index()
    assert _index is not None
    chunks: list[Chunk] = _index["chunks"]
    return {
        "chunks": len(chunks),
        "files": len({c.source for c in chunks}),
        "notes_dir": str(config.NOTES_DIR),
        "available": bool(chunks),
    }
