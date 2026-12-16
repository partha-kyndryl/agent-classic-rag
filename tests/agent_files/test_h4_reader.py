import json

import pytest

from common.ledger import Ledger
from common.llm import LLM
from agent_files import agent
from agent_files.system import SKILLS_DIR, _rung_params

from .conftest import ScriptedBedrock, resp_text, resp_tool_use
from .test_working_memory import FakeCoordinator


def _reader_traces(trace):
    return [t for t in trace if t.get("reader")]


def test_reader_keep_lands_in_notebook_and_shows_in_next_context(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: "[doc#p1] relevant text here")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t1"),
        resp_text(json.dumps({"keep": [{"pointer": "doc#p1", "note": "why it matters"}],
                               "leads": []})),
        resp_text('{"answer": "a", "citations": ["doc#p1"]}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H4")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    round3_messages = fake.calls[2]["messages"]
    context_text = round3_messages[0]["content"][0]["text"]
    assert "doc#p1: why it matters | evidence: relevant text here" in context_text
    assert result["answer"] == "a"


def test_reader_pointer_not_in_read_result_is_ignored(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: "[doc#p1] some text")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t1"),
        resp_text(json.dumps({"keep": [{"pointer": "doc#p99", "note": "n"}], "leads": []})),
        resp_text("INSUFFICIENT_EVIDENCE"),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H4")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    reader_trace = _reader_traces(result["trace"])[0]
    assert reader_trace["kept"] == []
    read_trace = next(t for t in result["trace"] if t.get("tool") == "kb__read_document")
    assert read_trace["result_text"].endswith("reader kept: none | leads: none")


def test_garbage_reader_output_keeps_nothing_without_raising(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: "[doc#p1] some text")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t1"),
        resp_text("not json at all"),
        resp_text("INSUFFICIENT_EVIDENCE"),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H4")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    reader_trace = _reader_traces(result["trace"])[0]
    assert reader_trace["kept"] == []
    assert reader_trace["leads"] == []
    assert reader_trace["raw_output"] == "not json at all"


def test_reader_keep_resets_unproductive_counter_and_totals_include_reader(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: (
        json.dumps({"total_hits": 0, "hits": []}) if name == "kb__search"
        else "[doc#p1] some text"))
    fake = ScriptedBedrock([
        resp_tool_use("kb__search", {"pattern": "x"}, tool_use_id="t1"),
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t2"),
        resp_text(json.dumps({"keep": [{"pointer": "doc#p1", "note": "n"}], "leads": []})),
        resp_text('{"answer": "a", "citations": ["doc#p1"]}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H4")
    params = dict(params, max_unproductive_rounds=2)

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    # Without the reader-keep reset, round 2's read (no counter reset) would push the
    # unproductive count to the limit and force round 3's answer instead of letting it run free.
    assert result["trace"][-1] == {"stop_reason": "answered"}
    assert result["answer"] == "a"

    # 3 "answer" model calls + 1 "rerank" reader call, each scripted with 10 in / 5 out tokens.
    assert result["input_tokens"] == 40
    assert result["output_tokens"] == 20
    price_answer, price_rerank = cfg["pricing_per_mtok"][cfg["models"]["answer"]], \
        cfg["pricing_per_mtok"][cfg["models"]["rerank"]]
    expected_cost = (3 * (10 * price_answer["input"] + 5 * price_answer["output"])
                      + (10 * price_rerank["input"] + 5 * price_rerank["output"])) / 1e6
    assert result["cost_usd"] == pytest.approx(expected_cost)


def test_h3_run_with_same_script_makes_no_reader_call(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: "[doc#p1] some text")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t1"),
        resp_tool_use("keep", {"pointer": "doc#p1", "note": "n"}, tool_use_id="t2"),
        resp_text('{"answer": "a", "citations": ["doc#p1"]}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    assert result["llm_calls"] == 3  # the script has no spare response for a reader call
    assert _reader_traces(result["trace"]) == []


def test_reader_output_after_inline_reasoning_is_parsed():
    raw = '<reasoning>p1 names the owner {not json}</reasoning>{"keep": [{"pointer": "doc#p1", "note": "owner"}], "leads": []}'
    assert agent._parse_reader_output(raw) == ([{"pointer": "doc#p1", "note": "owner"}], [])
    assert agent._parse_reader_output("no json here") == ([], [])
