"""HTTP API.

    DOCQA_CORPUS=corpus uvicorn docqa.api:app --reload
"""

from __future__ import annotations

import os
import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .answer import make_answerer
from .ingest import chunk_text, load_folder
from .retrieve import BM25


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=4, ge=1, le=10)


class Document(BaseModel):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[\w\- .]+$")
    text: str = Field(min_length=1, max_length=500_000)


class Index:
    def __init__(self):
        self.lock = threading.Lock()
        folder = os.environ.get("DOCQA_CORPUS")
        self.chunks = load_folder(folder) if folder and os.path.isdir(folder) else []
        self.bm25 = BM25(self.chunks) if self.chunks else None

    def add(self, name: str, text: str) -> int:
        new = chunk_text(name, text)
        with self.lock:
            self.chunks = [c for c in self.chunks if c.doc != name] + new
            self.bm25 = BM25(self.chunks)
        return len(new)


app = FastAPI(title="Document Q&A", version=__version__)
index = Index()


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(index.chunks), "documents": len({c.doc for c in index.chunks})}


@app.post("/documents")
def add_document(doc: Document):
    return {"document": doc.name, "chunks_added": index.add(doc.name, doc.text)}


@app.post("/ask")
def ask(q: Question):
    if index.bm25 is None:
        raise HTTPException(409, "no documents indexed yet; POST /documents first")
    hits = index.bm25.search(q.question, q.k)
    try:
        return make_answerer(index.bm25.idf).answer(q.question, hits)
    except Exception as e:  # network or provider error: fall back rather than fail
        from .answer import ExtractiveAnswerer

        res = ExtractiveAnswerer(idf=index.bm25.idf).answer(q.question, hits)
        res["warning"] = f"LLM call failed ({type(e).__name__}); extractive answer returned"
        return res
