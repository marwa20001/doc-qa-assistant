import pytest
from fastapi.testclient import TestClient

from docqa.answer import NOT_FOUND, ExtractiveAnswerer, LLMAnswerer, make_answerer
from docqa.ingest import Chunk, chunk_text, load_folder
from docqa.retrieve import BM25, TfidfRetriever, tokenize

DOC = """# Router guide
Intro text about routers.

## OSPF
OSPF is a link-state routing protocol. It uses areas and the Dijkstra algorithm to compute shortest paths.

## VLANs
A VLAN splits one switch into several broadcast domains. Trunks carry many VLANs with 802.1Q tags.
"""


def test_tokenize_and_stem():
    assert tokenize("The detectors are detecting floods") == ["detector", "detect", "flood"]
    assert "802.1q" in tokenize("802.1Q tags")


def test_chunking_respects_sections_and_overlap():
    chunks = chunk_text("guide", DOC, max_words=10, overlap=3)
    assert {c.heading for c in chunks} == {"Router guide", "OSPF", "VLANs"}
    ospf = [c for c in chunks if c.heading == "OSPF"]
    assert len(ospf) >= 2
    assert ospf[0].text.split()[-3:] == ospf[1].text.split()[:3]
    with pytest.raises(ValueError):
        chunk_text("x", DOC, max_words=5, overlap=5)


def test_bm25_ranks_relevant_section_first():
    chunks = chunk_text("guide", DOC)
    for retriever in (BM25(chunks), TfidfRetriever(chunks)):
        top = retriever.search("Which algorithm does OSPF use?", 2)[0][0]
        assert top.heading == "OSPF"
    assert BM25(chunks).search("quantum chromodynamics") == []
    with pytest.raises(ValueError):
        BM25([])


def test_extractive_answer_and_not_found():
    bm25 = BM25(chunk_text("guide", DOC))
    ans = ExtractiveAnswerer(idf=bm25.idf)
    res = ans.answer("What do trunks carry?", bm25.search("What do trunks carry?"))
    assert "802.1Q" in res["answer"] and "[1]" in res["answer"]
    assert res["sources"][0]["heading"] == "VLANs"
    assert ans.answer("zebra?", [])["answer"] == NOT_FOUND


def test_llm_answerer_prompt_and_parsing(monkeypatch):
    hits = [(Chunk("g#0", "guide", "OSPF", "OSPF uses Dijkstra."), 3.2)]
    llm = LLMAnswerer(provider="anthropic", model="some-model", api_key="k")
    prompt = llm.build_prompt("What does OSPF use?", hits)
    assert "[1] (guide / OSPF)" in prompt and "Question: What does OSPF use?" in prompt
    monkeypatch.setattr(llm, "_request", lambda p: {"content": [{"type": "text", "text": "Dijkstra [1]."}]})
    res = llm.answer("What does OSPF use?", hits)
    assert res["answer"] == "Dijkstra [1]." and res["cited"] == [1]
    assert LLMAnswerer.parse("openai", {"choices": [{"message": {"content": " hi "}}]}) == "hi"
    with pytest.raises(ValueError):
        LLMAnswerer(provider="other", model="m")
    with pytest.raises(ValueError):
        LLMAnswerer(provider="openai", model="")


def test_make_answerer_defaults_to_extractive(monkeypatch):
    monkeypatch.delenv("DOCQA_PROVIDER", raising=False)
    assert isinstance(make_answerer(), ExtractiveAnswerer)


def test_load_folder(tmp_path):
    (tmp_path / "a.md").write_text(DOC)
    (tmp_path / "b.txt").write_text("plain text file about switches")
    (tmp_path / "c.bin").write_bytes(b"\x00")
    docs = {c.doc for c in load_folder(tmp_path)}
    assert docs == {"a", "b"}


def test_api(monkeypatch):
    monkeypatch.delenv("DOCQA_PROVIDER", raising=False)
    monkeypatch.delenv("DOCQA_CORPUS", raising=False)
    import importlib

    import docqa.api as api

    importlib.reload(api)
    c = TestClient(api.app)
    assert c.post("/ask", json={"question": "anything?"}).status_code == 409
    assert c.post("/documents", json={"name": "guide", "text": DOC}).json()["chunks_added"] == 3
    r = c.post("/ask", json={"question": "What do trunks carry?", "k": 2}).json()
    assert r["mode"] == "extractive" and "802.1Q" in r["answer"]
    assert c.get("/health").json()["documents"] == 1
    assert c.post("/documents", json={"name": "../etc", "text": "x"}).status_code == 422


def test_api_falls_back_when_llm_fails(monkeypatch):
    monkeypatch.setenv("DOCQA_PROVIDER", "openai")
    monkeypatch.setenv("DOCQA_MODEL", "m")
    monkeypatch.setenv("DOCQA_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    import docqa.api as api

    api.index.add("guide", DOC)
    r = TestClient(api.app).post("/ask", json={"question": "What do trunks carry?"}).json()
    assert "warning" in r and r["mode"] == "extractive"
