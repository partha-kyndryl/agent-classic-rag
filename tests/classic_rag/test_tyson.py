import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from classic_rag import system
from classic_rag.answer import evidence_block, parent_evidence
from classic_rag.chunking import chunk_document
from classic_rag.index import Index, rung_config, snapshot_path
from classic_rag.retrieve import bm25_search, dense_search, parse_rerank, rrf
from common.corpus import Corpus
from common.ledger import Ledger
from common.llm import LLM
from common.prompts import ANSWER_RULES
from common.questions import Question
from common.records import read_jsonl
from evaluation import run
from tests.contract.conftest import FakeBedrock, cfg, mini_corpus


@pytest.fixture
def work(cfg, mini_corpus):
    root = Path(cfg["paths"]["work_corpus"])
    shutil.copytree(mini_corpus, root)
    return root


class ScriptedBedrock(FakeBedrock):
    def __init__(self):
        super().__init__(in_tok=30, out_tok=5)
        self.reply = lambda _: '{"answer": "PostgreSQL", "citations": ["kb_doc_a#p1"]}'

    def converse(self, **kwargs):
        self.text = self.reply(kwargs["messages"][0]["content"][0]["text"])
        return super().converse(**kwargs)


@pytest.fixture
def bedrock(cfg, monkeypatch):
    client = ScriptedBedrock()
    monkeypatch.setattr(system, "LLM", lambda config: LLM(config, client=client))
    return client


def question(text="What database is used?"):
    return Question("q1", text, "l1", "l1", "dev")


def test_chunk_ranges_overlap_and_oversized_paragraphs():
    text = "\n\n".join(letter * 6 for letter in "abcdef")
    chunks = chunk_document("d", "reports", text, chunk_tokens=6, overlap=0.1)
    assert [(c.p_start, c.p_end) for c in chunks] == [(0, 2), (2, 4), (4, 5)]
    assert chunks[0].parts[-1] == chunks[1].parts[0] == (2, "cccccc")
    assert all(len(c.text) <= 24 for c in chunks)

    chunks = chunk_document("d", "reports", "a" * 35 + "\n\nfollow", 4, 0.1)
    assert [(c.p_start, c.p_end) for c in chunks] == [(0, 0), (0, 0), (0, 1)]
    assert "".join(text for chunk in chunks for number, text in chunk.parts if number == 0) == "a" * 35


def test_rrf_uses_ranks_independently_of_input_score():
    ranked = rrf([[(3, .98), (1, .79)], [(2, 15), (1, 10)]], 60)
    assert [key for key, _ in ranked] == [1, 2, 3]
    assert ranked[0][1] == pytest.approx(2 / 62)


@pytest.mark.parametrize(("response", "expected"), [
    ("```json\n[\"30\", 30, -1, 20]\n```", [30, 20, 10]),
    ("prose", [10, 20, 30]),
    ('{"chunk_ids": [30]}', [10, 20, 30]),
    ('[true, {}, "unknown"]', [10, 20, 30]),
])
def test_parse_rerank(response, expected):
    assert parse_rerank(response, [10, 20, 30]) == expected


def test_build_idempotence_and_context_cache(cfg, work, bedrock):
    ledger = Ledger(cfg)
    system.build(cfg, "R1", ledger)
    path = snapshot_path(cfg, rung_config("R1"))
    mtime = path.stat().st_mtime_ns
    call_count = len(bedrock.calls)
    system.build(cfg, "R2", ledger)
    assert path.stat().st_mtime_ns == mtime
    assert len(bedrock.calls) == call_count

    bedrock.reply = lambda _: "Database migration context."
    system.build(cfg, "R3", ledger)
    contextual_path = snapshot_path(cfg, rung_config("R3"))
    assert contextual_path != path
    index = Index.load(contextual_path)
    assert all(c.search_text.startswith("Database migration context.\n\n") for c in index.chunks.values())
    contextual_count = sum("messages" in call for call in bedrock.calls)
    assert contextual_count == len(index.chunks)

    (work / "faults/kb_doc_c.md").write_text("Incident revised.")
    system.build(cfg, "R4", ledger)
    assert sum("messages" in call for call in bedrock.calls) == contextual_count + 1
    assert bm25_search(Index.load(contextual_path).lexical, "migration", 8)


def test_sync_modify_delete_and_add(cfg, work, bedrock):
    ledger = Ledger(cfg)
    path = snapshot_path(cfg, rung_config("R1"))
    changed = work / "knowledge_base/kb_doc_a.md"
    gone = work / "reports/rpt_b.md"
    added = work / "faults/new.md"
    changed.write_text("\n\n".join(f"Oldterm {i} " + "a" * 2000 for i in range(5)))
    system.build(cfg, "R1", ledger)
    before = Index.load(path)
    old_ids = {key for key, c in before.chunks.items() if c.doc_id == "kb_doc_a"}
    assert len(old_ids) == 5
    llm = LLM(cfg, client=bedrock)
    record = system.answer(question("Oldterm"), "R1", cfg, llm, ledger)
    assert "Oldterm 0" in Path(record.trace_path).read_text()

    changed.write_text("Freshterm lives here.")
    gone.unlink()
    added.write_text("A new incident.")
    changes = [SimpleNamespace(op=op, path=p) for op, p in
               [("modify", changed), ("delete", gone), ("add", added.relative_to(work))]]
    bedrock.calls.clear()
    system.sync(changes, cfg, "R1", ledger)
    assert len(bedrock.calls) == 2
    system.sync(changes, cfg, "R1", ledger)
    assert len(bedrock.calls) == 2

    after = Index.load(path)
    assert not old_ids.intersection(after.chunks)
    assert not old_ids.intersection(after.lexical.terms)
    assert not old_ids.intersection(dense_id for dense_id, _ in dense_search(after, [0.1, 0.2], 100))
    assert not bm25_search(after.lexical, "oldterm", 8)
    [(fresh, _)] = bm25_search(after.lexical, "freshterm", 8)
    assert after.chunks[fresh].text == "Freshterm lives here."
    assert set(after.manifest["docs"]) == {"kb_doc_a", "kb_doc_c", "new"}
    assert after.dense.ntotal == 3
    vector = after.dense.reconstruct(fresh)
    assert np.linalg.norm(vector) == pytest.approx(1.0)
    system.build(cfg, "R1", ledger)
    assert len(bedrock.calls) == 2
    record = system.answer(question("Freshterm"), "R1", cfg, llm, ledger)
    trace = json.loads(Path(record.trace_path).read_text())
    assert "[kb_doc_a#p0] Freshterm lives here." in trace["final_prompt"]["user"]
    assert "Oldterm" not in trace["final_prompt"]["user"]


def test_evidence_format_and_parent_cap(work):
    assert evidence_block("d", "reports", [(17, "First"), (18, "Second")]) == (
        "--- d (reports) ---\n[d#p17] First\n[d#p18] Second"
    )
    (work / "reports/rpt_b.md").write_text("Header\n\n" + "x" * 100_000)
    evidence = parent_evidence(Corpus(work), ["rpt_b", "kb_doc_a"], 24000)
    assert len(evidence) == 96000
    assert evidence.startswith("--- rpt_b (reports) ---\n[rpt_b#p0] Header\n[rpt_b#p1] ")
    assert "kb_doc_a" not in evidence


def test_r5_merges_parent_rankings_and_totals(cfg, work, bedrock):
    ledger = Ledger(cfg)
    bedrock.reply = lambda _: "Context."
    system.build(cfg, "R5", ledger)
    index = Index.load(snapshot_path(cfg, rung_config("R5")))
    ids = {c.doc_id: str(key) for key, c in index.chunks.items()}

    def reply(prompt):
        if prompt.startswith("Split"):
            return '["database", "incident"]'
        if prompt.startswith("Rank"):
            order = ["kb_doc_a", "rpt_b"] if "Question: database" in prompt else ["kb_doc_c", "rpt_b"]
            return json.dumps([ids[doc_id] for doc_id in order])
        return '{"answer": "PostgreSQL", "citations": ["kb_doc_a#p1"]}'

    bedrock.calls.clear()
    bedrock.reply = reply
    record = system.answer(question(), "R5", cfg, LLM(cfg, client=bedrock), ledger)
    with open(record.trace_path) as trace_file:
        trace = json.load(trace_file)
    assert trace["sub_queries"] == ["database", "incident"]
    assert trace["evidence_ids"] == ["kb_doc_a", "kb_doc_c", "rpt_b"]
    assert trace["final_prompt"]["system"] == ANSWER_RULES
    prompt = trace["final_prompt"]["user"]
    assert prompt.count("--- kb_doc_a (knowledge_base) ---") == 1
    assert "[kb_doc_a#p1] Uses PostgreSQL." in prompt
    assert prompt.index("kb_doc_a") < prompt.index("kb_doc_c") < prompt.index("rpt_b")
    assert all({"dense", "bm25", "fused", "reranked"} <= stages.keys() for stages in trace["retrieval"])
    assert trace["response_text"] == reply("")
    assert record.answer == "PostgreSQL"
    assert record.citations == ["kb_doc_a#p1"]
    assert record.system == "tyson"
    assert record.llm_calls == len(bedrock.calls) == 6
    assert record.tool_calls == 0
    assert record.input_tokens == 4 * 30 + 2 * 10
    assert record.output_tokens == 4 * 5
    prices = cfg["pricing_per_mtok"]
    models = cfg["models"]
    generation = sum(2 * (30 * prices[models[m]]["input"] + 5 * prices[models[m]]["output"])
                     for m in ("answer", "rerank"))
    assert record.cost_usd == pytest.approx((generation + 20 * prices[models["embed"]]["input"]) / 1e6)
    assert bedrock.calls[-1]["system"] == [{"text": ANSWER_RULES}]
    with open(cfg["paths"]["ops_ledger"]) as log:
        rows = [json.loads(line) for line in log]
    assert sum(row["cost_usd"] for row in rows if row["phase"] == "query") == pytest.approx(record.cost_usd)
    assert {row["operation"] for row in rows if row["phase"] == "query"} >= {
        "decompose", "embed_query", "dense_search", "bm25_search", "fuse", "rerank", "answer_llm",
    }


def test_evaluation_runner_wiring_with_fake_llm(cfg, work, bedrock, tmp_path, monkeypatch):
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([vars(question())]))
    cfg["paths"]["questions"] = str(questions)
    monkeypatch.setattr(run, "load_config", lambda: cfg)
    monkeypatch.setattr(run, "LLM", lambda config: LLM(config, client=bedrock))
    bedrock.reply = lambda _: "INSUFFICIENT_EVIDENCE"
    out = tmp_path / "answers.jsonl"
    run.main(["--system", "tyson", "--rung", "R0", "--split", "dev", "--limit", "1", "--out", str(out)])
    [record] = read_jsonl(out)
    assert record.abstained
    assert record.answer == "INSUFFICIENT_EVIDENCE"
    assert record.llm_calls == 2
