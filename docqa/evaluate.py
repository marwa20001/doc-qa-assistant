"""Retrieval evaluation: does the right document appear in the top-k results?

    python -m docqa.evaluate corpus eval/questions.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .ingest import load_folder
from .retrieve import BM25, TfidfRetriever


def doc_ranks(retriever, questions, depth=10):
    ranks = []
    for item in questions:
        docs = []
        for chunk, _ in retriever.search(item["q"], depth):
            if chunk.doc not in docs:
                docs.append(chunk.doc)
        ranks.append(docs.index(item["doc"]) + 1 if item["doc"] in docs else None)
    return ranks


def section_ranks(retriever, questions, depth=10):
    ranks = []
    for item in questions:
        found = None
        for i, (chunk, _) in enumerate(retriever.search(item["q"], depth), start=1):
            if chunk.doc == item["doc"] and chunk.heading.startswith(item["section"]):
                found = i
                break
        ranks.append(found)
    return ranks


def answer_accuracy(questions, bm25, k=4):
    """Share of extractive answers that contain the expected fact (case-insensitive)."""
    from .answer import ExtractiveAnswerer

    ans = ExtractiveAnswerer(idf=bm25.idf)
    ok, misses = 0, []
    for item in questions:
        text = ans.answer(item["q"], bm25.search(item["q"], k))["answer"]
        if item["expect"].lower() in text.lower():
            ok += 1
        else:
            misses.append(item["q"])
    return ok / len(questions), misses


def metrics(ranks) -> dict:
    n = len(ranks)
    return {
        "recall@1": sum(r == 1 for r in ranks) / n,
        "recall@3": sum(r is not None and r <= 3 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("questions")
    ap.add_argument("--out", default="results/retrieval.json")
    args = ap.parse_args(argv)
    chunks = load_folder(args.corpus)
    qs = [json.loads(line) for line in Path(args.questions).read_text().splitlines() if line.strip()]
    res = {"questions": len(qs), "chunks": len(chunks)}
    bm25 = BM25(chunks)
    for name, r in [("bm25", bm25), ("tfidf_cosine", TfidfRetriever(chunks))]:
        res[name] = {"document": metrics(doc_ranks(r, qs)), "section": metrics(section_ranks(r, qs))}
    acc, misses = answer_accuracy(qs, bm25)
    res["extractive_answer_accuracy"] = acc
    res["extractive_answer_misses"] = misses
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    for name in ("bm25", "tfidf_cosine"):
        for level in ("document", "section"):
            m = res[name][level]
            print(f"{name:13} {level:9} recall@1={m['recall@1']:.2f} recall@3={m['recall@3']:.2f} MRR={m['mrr']:.3f}")
    print(f"extractive answers containing the expected fact: {acc:.0%}")


if __name__ == "__main__":
    main()
