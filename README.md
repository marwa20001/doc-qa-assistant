# Document Q&A Assistant: Search and Cited Answers

[![tests](https://github.com/marwa20001/doc-qa-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/marwa20001/doc-qa-assistant/actions/workflows/tests.yml)

Ask questions in plain English over your own documents (Markdown, text or PDF) and get an answer **with numbered citations to the exact sections it came from**. It runs fully offline with an extractive answerer, and can optionally call a large language model to write the answer, while still limiting it to the retrieved sources.

This is the retrieval-augmented generation (RAG) pattern built from the ground up: the ranking function, chunking, prompt, citation check and evaluation are all in this repository, so each step can be inspected and measured.

## How it works

```
documents ──► section-aware chunking ──► BM25 index ──► top-k chunks ──► answerer ──► answer + [n] citations
                (120 words, 30 overlap)    (from scratch)                  │
                                                                           ├── extractive (offline, default)
                                                                           └── LLM (Anthropic or any OpenAI-compatible API)
```

* **Chunking** splits by Markdown heading first, so a chunk never mixes two topics, then into overlapping windows.
* **Retrieval**: Okapi BM25 implemented in about 40 lines, with a light stemmer; a scikit-learn TF-IDF cosine retriever is included as a baseline.
* **Extractive answerer**: scores each sentence, table row or list item in the retrieved chunks by the IDF of the question terms it contains, and returns the best two with citations. It cannot invent facts; when nothing matches it says *"I could not find this in the documents."*
* **LLM answerer** (optional): sends the question and the numbered chunks with an instruction to answer only from them and cite sources; the reply's citations are checked against the sources actually sent. If the API call fails, the service falls back to the extractive answer and says so.

## Use it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest

python -m docqa corpus "What prefix does a point-to-point link get?"
# Point-to-point links asking for 2 hosts get a /31 (RFC 3021) instead of wasting a /30; ... [1]
#   [1] subnet-planner / Design decisions (score 11.614)

python -m docqa corpus            # interactive mode
DOCQA_CORPUS=corpus uvicorn docqa.api:app --reload   # API at http://127.0.0.1:8000/docs
```

To let a language model write the answers, set:

```bash
export DOCQA_PROVIDER=anthropic          # or: openai (also works with local OpenAI-compatible servers)
export DOCQA_MODEL=<model name from your provider>
export DOCQA_API_KEY=<your key>
export DOCQA_BASE_URL=http://localhost:8080/v1   # optional, for self-hosted models
```

Keys are read from the environment and never stored in code.

### API

| Method | Path | Body |
|---|---|---|
| GET | `/health` | |
| POST | `/documents` | `{"name": "handbook", "text": "..."}` adds or replaces a document |
| POST | `/ask` | `{"question": "...", "k": 4}` returns `answer`, `sources`, `mode` |

## Evaluation

The included `corpus/` folder holds the documentation of my other eight portfolio projects (uplift modelling, churn API, intrusion detection, packet analysis, subnet planning, SSH log analysis, forecasting, IoT anomaly detection). There are 32 questions about it, each labelled with the correct document, section and a key fact the answer must contain (`eval/questions.jsonl`).

```bash
python -m docqa.evaluate corpus eval/questions.jsonl
```

| Retriever | Right document @1 | Right section @1 | Right section @3 | Section MRR |
|---|---|---|---|---|
| **BM25** | 1.00 | **0.53** | **0.81** | **0.681** |
| TF-IDF cosine | 1.00 | 0.47 | 0.72 | 0.621 |

The offline extractive answerer included the expected fact in **62%** of answers (20 of 32).

How to read this:

* Finding the right document is easy here (8 documents on different topics). Finding the right **section** is the real test, and BM25 beats TF-IDF by 6 to 9 points.
* Most extractive misses are questions that need a number from a results table or a short synthesis ("Which model won on Quebec car sales?"); this is where the LLM answerer is meant to help.
* The questions were written with the corpus at hand, so wording overlaps more than it would with real users. Treat the numbers as a regression test for changes, not as a general benchmark.

Full output: [`results/retrieval.json`](results/retrieval.json).

## Tests

```bash
pytest -q    # 9 tests
```

Covers tokenisation, section-aware chunking and overlap, ranking for both retrievers, extractive answers and the not-found case, LLM prompt construction and response parsing (with the HTTP call mocked), the API including input validation, and the fallback when the LLM endpoint is unreachable.

## Limitations

* BM25 matches words, not meaning: a question phrased with different vocabulary can miss. Adding dense embeddings and combining both rankings is the natural next step.
* PDF text extraction (via the optional `pypdf`) loses tables and layout.
* The API keeps the index in memory; a persistent store would be needed for large collections.

## License

MIT
