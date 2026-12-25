"""BM25 ranking implemented from scratch, plus a TF-IDF cosine baseline."""

from __future__ import annotations

import math
import re
from collections import Counter

from .ingest import Chunk

STOPWORDS = set("""a an and are as at be by for from has have how i in is it its of on or that the this
to was were what when where which who why will with does do did can you your my me we our than then
there their them they these those not no yes into over under about after before so if""".split())


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", text.lower())
    return [_stem(t) for t in tokens if t not in STOPWORDS]


def _stem(t: str) -> str:
    """Very light suffix stripping so 'detectors' matches 'detector'."""
    for suf in ("ing", "ies", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


class BM25:
    """Okapi BM25 (Robertson and Zaragoza, 2009). Heading text is indexed with the body."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("no chunks to index")
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokenize(c.heading + " " + c.doc.replace("-", " ") + " " + c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lengths) / len(self.lengths)
        df = Counter(t for d in self.docs for t in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for d, dl in zip(self.docs, self.lengths):
            s = 0.0
            for t in q:
                tf = d.get(t)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        s = self.scores(query)
        order = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return [(self.chunks[i], s[i]) for i in order if s[i] > 0]


class TfidfRetriever:
    """Baseline: scikit-learn TF-IDF vectors with cosine similarity."""

    def __init__(self, chunks: list[Chunk]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.chunks = chunks
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
        self.matrix = self.vec.fit_transform(c.heading + " " + c.text for c in chunks)

    def search(self, query: str, k: int = 5):
        sims = (self.matrix @ self.vec.transform([query]).T).toarray().ravel()
        order = sims.argsort()[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in order if sims[i] > 0]
