"""Ask questions from the terminal.

    python -m docqa corpus "How does flowscope detect a SYN flood?"
    python -m docqa corpus           # interactive
"""

from __future__ import annotations

import argparse
import sys

from .answer import make_answerer
from .ingest import load_folder
from .retrieve import BM25


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="docqa")
    ap.add_argument("folder")
    ap.add_argument("question", nargs="?")
    ap.add_argument("-k", type=int, default=4)
    args = ap.parse_args(argv)
    chunks = load_folder(args.folder)
    if not chunks:
        print("no .txt, .md or .pdf files found", file=sys.stderr)
        return 2
    bm25 = BM25(chunks)
    answerer = make_answerer(bm25.idf)

    def run(q):
        res = answerer.answer(q, bm25.search(q, args.k))
        print(res["answer"])
        for s in res["sources"]:
            print(f"  [{s['n']}] {s['doc']} / {s['heading'] or 'intro'} (score {s['score']})")

    if args.question:
        run(args.question)
        return 0
    print(f"{len(chunks)} chunks from {len({c.doc for c in chunks})} documents. Empty line to quit.")
    for line in iter(lambda: input("? ").strip(), ""):
        run(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
