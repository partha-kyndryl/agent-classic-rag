import json
import subprocess
import sys

import pytest

from common.ledger import Ledger
from common.prompts import ANSWER_RULES, parse_answer
from common.records import AnswerRecord, read_jsonl, write_jsonl

from .conftest import ROOT


def rec(**kw):
    base = dict(question_id="s7so-l1-0004", system="tyson", rung="R0", split="dev",
                answer="PostgreSQL", citations=["kb_doc_a#p1", "kb_doc_c"], abstained=False,
                llm_calls=1, tool_calls=0, input_tokens=10, output_tokens=5, cost_usd=0.0,
                latency_s=0.1, model="openai.gpt-oss-120b-1:0", error=None, trace_path=None)
    base.update(kw)
    return AnswerRecord(**base)


def test_answer_record_roundtrip(tmp_path):
    p = tmp_path / "r.jsonl"
    write_jsonl(p, [rec(), rec(question_id="q2")])
    assert [r.question_id for r in read_jsonl(p)] == ["s7so-l1-0004", "q2"]


def test_citation_format_is_validated():
    with pytest.raises(ValueError):
        rec(citations=["see the incident doc"])
    with pytest.raises(ValueError):
        rec(system="other")


def test_shared_prompt_and_parser():
    assert "INSUFFICIENT_EVIDENCE" in ANSWER_RULES and "#p" in ANSWER_RULES
    a, c, abst = parse_answer('```json\n{"answer": "PostgreSQL", "citations": ["kb_doc_a#p1"]}\n```')
    assert (a, c, abst) == ("PostgreSQL", ["kb_doc_a#p1"], False)
    assert parse_answer('{"answer": "INSUFFICIENT_EVIDENCE", "citations": []}')[2] is True
    a, c, abst = parse_answer("no json here")
    assert (a, c, abst) == ("no json here", [], False)


def test_ledger_records_operations(cfg):
    led = Ledger(cfg)
    with led.op("tyson", "build", "embed_corpus", component="titan-embeddings",
                trigger="per_change", artifacts=["runs/tyson/index.faiss"], stale_risk=True) as o:
        o.cost_usd = 0.05
    led.log("holyfield", "query", "search", component="mcp:reports", trigger="per_question")
    rows = [json.loads(line) for line in open(cfg["paths"]["ops_ledger"])]
    assert rows[0]["operation"] == "embed_corpus" and rows[0]["cost_usd"] == 0.05
    assert rows[0]["wall_s"] >= 0 and rows[0]["stale_risk"] is True
    assert rows[1]["phase"] == "query" and rows[1]["system"] == "holyfield"
    with pytest.raises(ValueError):
        led.log("tyson", "deploy", "x", component="y", trigger="once")


def test_run_cli_drives_a_system_module(tmp_path):
    out = tmp_path / "out.jsonl"
    r = subprocess.run([sys.executable, "-m", "evaluation.run", "--system-module",
                        "tests.contract.dummy_system", "--rung", "D0", "--split", "dev",
                        "--limit", "2", "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rows = list(read_jsonl(out))
    assert len(rows) == 2 and rows[0].rung == "D0"
    progress = [line for line in r.stderr.splitlines() if line.startswith("[run] ")]
    assert [line.split()[1] for line in progress] == ["1/2", "2/2"]
    assert rows[0].question_id in progress[0] and "$" in progress[0]


def test_parser_handles_bare_abstention_non_objects_and_bad_citations():
    assert parse_answer("INSUFFICIENT_EVIDENCE") == ("INSUFFICIENT_EVIDENCE", [], True)
    assert parse_answer('{"answer": "INSUFFICIENT_EVIDENCE", "citations": ["kb_doc_a#p1"]}') == (
        "INSUFFICIENT_EVIDENCE", [], True)
    assert parse_answer('["a", "b"]') == ('["a", "b"]', [], False)
    a, c, abst = parse_answer('{"answer": ["Ann", "Bo"], "citations": '
                              '["kb_doc_a#p1", "kb_doc_a#p1-3", "see doc", 7, "rpt_b"]}')
    assert (a, c, abst) == (["Ann", "Bo"], ["kb_doc_a#p1", "rpt_b"], False)


def test_answer_rules_ask_for_lists_as_json_arrays():
    assert "JSON array" in ANSWER_RULES


def test_parser_takes_last_answer_object_after_inline_reasoning():
    # gpt-oss on Bedrock sometimes writes reasoning as plain text before the JSON answer.
    text = ('<reasoning>Doc says {"x": 1}. Answer: "A". Cite kb_doc_a#p5.'
            '{"answer":"Bryford","citations":["kb_doc_a#p5"]}')
    assert parse_answer(text) == ("Bryford", ["kb_doc_a#p5"], False)
    two = '{"answer": "draft", "citations": []} then {"answer": ["A", "B"], "citations": ["rpt_b"]}'
    assert parse_answer(two) == (["A", "B"], ["rpt_b"], False)


def test_parser_trailing_abstain_token_after_reasoning():
    assert parse_answer("<reasoning>nothing found</reasoning>\nINSUFFICIENT_EVIDENCE")[2] is True
    assert parse_answer('<reasoning>x</reasoning>{"answer": "INSUFFICIENT_EVIDENCE"}')[2] is True


def test_parser_object_without_answer_key_is_not_an_answer():
    text = '{"doc_id": "rpt_b", "paragraph": 7, "snippet": "..."}'
    assert parse_answer(text) == (text, [], False)


def test_run_cli_can_swap_the_answer_model(tmp_path):
    out = tmp_path / "out.jsonl"
    r = subprocess.run([sys.executable, "-m", "evaluation.run", "--system-module",
                        "tests.contract.dummy_system", "--rung", "D0", "--split", "dev",
                        "--limit", "1", "--answer-model", "us.openai.gpt-6.2-sol",
                        "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert next(read_jsonl(out)).model == "us.openai.gpt-6.2-sol"


def test_run_can_swap_the_rerank_model(tmp_path, monkeypatch):
    from evaluation import run
    from tests.contract import dummy_system
    seen = {}
    original = dummy_system.answer

    def answer(question, rung, cfg, llm, ledger):
        seen["models"] = dict(cfg["models"])
        return original(question, rung, cfg, llm, ledger)

    monkeypatch.setattr(dummy_system, "answer", answer)
    monkeypatch.setenv("DUMMY_TRACE_ROOT", str(tmp_path))
    run.main(["--system-module", "tests.contract.dummy_system", "--rung", "D0", "--split", "dev",
              "--limit", "1", "--answer-model", "us.openai.gpt-6.2-sol",
              "--rerank-model", "us.openai.gpt-6-luna", "--out", str(tmp_path / "o.jsonl")])
    assert seen["models"]["answer"] == "us.openai.gpt-6.2-sol"
    assert seen["models"]["rerank"] == "us.openai.gpt-6-luna"
