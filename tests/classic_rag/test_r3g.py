import json

import pytest

from classic_rag import system
from classic_rag.index import Index, rung_config, snapshot_path
from common.guides import GuideError
from common.ledger import Ledger
from common.llm import LLM
from common.prompts import ANSWER_RULES
from tests.classic_rag.test_tyson import ScriptedBedrock, bedrock, question, work
from tests.contract.conftest import cfg, mini_corpus
from tests.contract.test_guides import write_guides


@pytest.fixture
def guides_root(cfg, tmp_path):
    root = tmp_path / "guides"
    cfg["guides"]["out"] = str(root)
    return write_guides(root)


@pytest.fixture
def built(cfg, work, bedrock, guides_root):
    """R3's contextual index, shared by R3G (same index_name, no rebuild for R3G)."""
    ledger = Ledger(cfg)
    bedrock.reply = lambda _: "Context."
    system.build(cfg, "R3", ledger)
    bedrock.calls.clear()
    return ledger


def test_r3g_reuses_r3_index_without_rebuilding(cfg, built):
    r3_path = snapshot_path(cfg, rung_config("R3"))
    r3g_path = snapshot_path(cfg, rung_config("R3G"))
    assert r3g_path == r3_path
    mtime_before = r3g_path.stat().st_mtime_ns

    record = system.answer(question(), "R3G", cfg, LLM(cfg, client=ScriptedBedrock()), built)

    assert r3g_path.stat().st_mtime_ns == mtime_before
    assert record.answer == "PostgreSQL"


def test_r3g_rewrites_and_merges_rankings(cfg, built):
    bedrock = ScriptedBedrock()

    def reply(prompt):
        if prompt.startswith("Rewrite the question"):
            return '["Zeleneon storage"]'
        return '{"answer": "PostgreSQL", "citations": ["kb_doc_a#p1"]}'

    bedrock.reply = reply
    record = system.answer(question("What does Zeleneon store?"), "R3G", cfg, LLM(cfg, client=bedrock), built)
    trace = json.loads(open(record.trace_path).read())
    assert trace["sub_queries"] == ["What does Zeleneon store?", "Zeleneon storage"]
    assert trace["rewrites"] == ["Zeleneon storage"]
    assert [stage["query"] for stage in trace["retrieval"]] == trace["sub_queries"]
    index = Index.load(snapshot_path(cfg, rung_config("R3G")))
    assert {index.chunks[key].doc_id for key in trace["evidence_ids"]} == {"kb_doc_a", "rpt_b", "kb_doc_c"}


def test_r3g_garbage_rewrite_falls_back_to_question_alone(cfg, built):
    bedrock = ScriptedBedrock()

    def reply(prompt):
        if prompt.startswith("Rewrite the question"):
            return "not json"
        return '{"answer": "PostgreSQL", "citations": ["kb_doc_a#p1"]}'

    bedrock.reply = reply
    record = system.answer(question("What does Zeleneon store?"), "R3G", cfg, LLM(cfg, client=bedrock), built)
    trace = json.loads(open(record.trace_path).read())
    assert trace["rewrites"] == []
    assert trace["sub_queries"] == ["What does Zeleneon store?"]
    assert len(trace["retrieval"]) == 1


def test_r3g_answer_prompt_carries_guide_card_glossary_and_catalog(cfg, built):
    bedrock = ScriptedBedrock()
    bedrock.reply = lambda _: '{"answer": "PostgreSQL", "citations": ["kb_doc_a#p1"]}'
    record = system.answer(question("What does Zeleneon store?"), "R3G", cfg, LLM(cfg, client=bedrock), built)
    trace = json.loads(open(record.trace_path).read())
    system_text = trace["final_prompt"]["system"]
    user_text = trace["final_prompt"]["user"]
    assert system_text.startswith(ANSWER_RULES)
    assert "Three custodians." in system_text
    assert all(f"## {s}" in system_text for s in ["Domain overview", "Sample questions"])
    assert system_text.count("## Domain overview") == 3  # one card per custodian
    assert trace["briefing_chars"] == len(system_text)
    assert trace["glossary_entries"] == ["Zeleneon"]
    assert "Zeleneon: Internal service backed by PostgreSQL, owned by Ann." in user_text
    assert "Bo's weekly report: week 3 of the migration is done." in user_text
    assert "department: Platform Ops Dept" in user_text


def test_r3g_answer_marks_the_guide_briefing_as_a_cache_prefix(cfg, built):
    # The briefing is the same for every question; without a cache point it was written to the
    # prompt cache on every call and never read back (issue #61).
    bedrock = ScriptedBedrock()
    record = system.answer(question("What does Zeleneon store?"), "R3G", cfg, LLM(cfg, client=bedrock), built)
    answer_call = bedrock.calls[-1]
    briefing = json.loads(open(record.trace_path).read())["final_prompt"]["system"]
    assert answer_call["system"] == [{"text": briefing}, {"cachePoint": {"type": "default"}}]
    assert "What does Zeleneon store?" not in briefing


def test_r3g_missing_guides_raises_clear_error(cfg, built):
    cfg["guides"]["out"] = str(cfg["paths"]["runs"]) + "/no_such_guides"
    with pytest.raises(GuideError):
        system.answer(question(), "R3G", cfg, LLM(cfg, client=ScriptedBedrock()), built)
