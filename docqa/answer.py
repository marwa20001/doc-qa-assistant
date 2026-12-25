"""Turn retrieved chunks into an answer with numbered citations.

Two answerers share one interface, ``answer(question, hits) -> dict``:

* ``ExtractiveAnswerer`` (default, offline): returns the sentences from the
  retrieved chunks that best match the question. It never invents text.
* ``LLMAnswerer`` (optional): sends the question and the retrieved chunks to a
  large language model over HTTP and asks for an answer grounded only in
  those chunks. Configured with environment variables, so no key is stored
  in code:

  ``DOCQA_PROVIDER``  ``anthropic`` or ``openai`` (any OpenAI-compatible endpoint)
  ``DOCQA_MODEL``     model name offered by the provider
  ``DOCQA_API_KEY``   API key
  ``DOCQA_BASE_URL``  optional, for OpenAI-compatible servers (e.g. a local model)
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

from .retrieve import tokenize

NOT_FOUND = "I could not find this in the documents."

SYSTEM_PROMPT = (
    "Answer the question using only the numbered sources provided. Cite sources as [1], [2]. "
    f"If the sources do not contain the answer, reply exactly: {NOT_FOUND} Keep the answer under 120 words."
)


def _sources(hits):
    return [{"n": i + 1, "id": c.id, "doc": c.doc, "heading": c.heading, "score": round(s, 3)}
            for i, (c, s) in enumerate(hits)]


def clean_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"[`*]+", "", text)
    text = re.sub(r"\|?\s*-{3,}\s*\|?", " ", text)  # table rules
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Sentences, table rows and list items, each as one candidate."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\s\|\s\|\s|\s-\s(?=[A-Z*])", clean_markdown(text))
    return [p.strip(" |-") for p in parts if len(p.split()) >= 3]


class ExtractiveAnswerer:
    """Pick the sentences that share the rarest question words.

    Each candidate sentence is scored by the summed IDF of question terms it
    contains (from the BM25 index when given), with a small penalty for
    lower-ranked chunks and for very long sentences.
    """

    def __init__(self, max_sentences: int = 2, idf: dict | None = None, min_score: float = 1.0):
        self.max_sentences, self.idf, self.min_score = max_sentences, idf or {}, min_score

    def answer(self, question: str, hits) -> dict:
        q = set(tokenize(question))
        candidates = []
        for n, (chunk, _) in enumerate(hits, start=1):
            for sent in split_sentences(chunk.text):
                terms = q & set(tokenize(sent))
                score = sum(self.idf.get(t, 1.0) for t in terms)
                score *= 1 - 0.08 * (n - 1)
                score /= 1 + max(0, len(sent.split()) - 40) / 40
                if score >= self.min_score:
                    candidates.append((score, sent, n))
        if not candidates:
            return {"answer": NOT_FOUND, "sources": _sources(hits), "mode": "extractive"}
        best = sorted(candidates, key=lambda c: -c[0])[: self.max_sentences]
        text = " ".join(f"{s} [{n}]" for _, s, n in best)
        return {"answer": text, "sources": _sources(hits), "mode": "extractive"}


class LLMAnswerer:
    def __init__(self, provider=None, model=None, api_key=None, base_url=None, timeout: float = 60):
        self.provider = provider or os.environ.get("DOCQA_PROVIDER", "")
        self.model = model or os.environ.get("DOCQA_MODEL", "")
        self.api_key = api_key or os.environ.get("DOCQA_API_KEY", "")
        self.base_url = base_url or os.environ.get("DOCQA_BASE_URL", "")
        self.timeout = timeout
        if self.provider not in ("anthropic", "openai"):
            raise ValueError("DOCQA_PROVIDER must be 'anthropic' or 'openai'")
        if not self.model:
            raise ValueError("set DOCQA_MODEL to a model name offered by your provider")

    @staticmethod
    def build_prompt(question: str, hits) -> str:
        blocks = [f"[{i}] ({c.doc} / {c.heading or 'intro'})\n{c.text}" for i, (c, _) in enumerate(hits, start=1)]
        return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"

    def _request(self, prompt: str):
        if self.provider == "anthropic":
            url = (self.base_url or "https://api.anthropic.com") + "/v1/messages"
            body = {"model": self.model, "max_tokens": 400, "system": SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": prompt}]}
            headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        else:
            url = (self.base_url or "https://api.openai.com/v1") + "/chat/completions"
            body = {"model": self.model, "max_tokens": 400,
                    "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]}
            headers = {"Authorization": f"Bearer {self.api_key}"}
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    @staticmethod
    def parse(provider: str, data: dict) -> str:
        if provider == "anthropic":
            return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()
        return data["choices"][0]["message"]["content"].strip()

    def answer(self, question: str, hits) -> dict:
        if not hits:
            return {"answer": NOT_FOUND, "sources": [], "mode": "llm"}
        text = self.parse(self.provider, self._request(self.build_prompt(question, hits)))
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        return {"answer": text, "sources": _sources(hits), "cited": cited, "mode": "llm"}


def make_answerer(idf: dict | None = None):
    """LLM answerer when DOCQA_PROVIDER is set, extractive otherwise."""
    return LLMAnswerer() if os.environ.get("DOCQA_PROVIDER") else ExtractiveAnswerer(idf=idf)
