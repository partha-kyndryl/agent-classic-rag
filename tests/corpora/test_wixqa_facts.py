"""WixQA gold facts: prose answers split into atomic facts, written as scorer packets. A scripted
Bedrock stand-in replies in order, so no model or AWS call is made."""
import json

import pytest

from common.config import load_config
from common.llm import LLM
from corpora.wixqa import schema
from corpora.wixqa.facts import SYSTEM, build_packets, split_facts


class ScriptedBedrock:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def converse(self, **kw):
        self.calls.append(json.loads(json.dumps(kw)))
        text = self.replies.pop(0)
        return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}},
                "usage": {"inputTokens": 100, "outputTokens": 10}, "stopReason": "end_turn"}


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config()
    cfg["budget"]["spend_log"] = str(tmp_path / "spend.jsonl")
    return cfg


def _llm(cfg, replies):
    fake = ScriptedBedrock(replies)
    return LLM(cfg, client=fake, retry_sleep_s=0), fake


def _split(cfg, replies, qid="wix-e-001"):
    llm, fake = _llm(cfg, replies)
    facts = split_facts("How do I add products?", "Go to Products and click +.", llm,
                        cfg["models"]["judge"], qid)
    return facts, fake


def test_facts_are_parsed_from_a_reply_wrapped_in_prose_and_fences(cfg):
    reply = 'Here are the facts:\n```json\n["Products are added on the Products page.", "Click +."]\n```\nDone [1].'
    facts, _ = _split(cfg, [reply])
    assert facts == ["Products are added on the Products page.", "Click +."]


def test_the_question_answer_and_purpose_reach_the_model(cfg, tmp_path):
    _, fake = _split(cfg, ['["Click +."]'])
    call = fake.calls[0]
    assert "How do I add products?" in json.dumps(call["messages"])
    assert "Go to Products and click +." in json.dumps(call["messages"])
    assert call["system"] == [{"text": SYSTEM}]
    assert call["inferenceConfig"]["maxTokens"] >= cfg["inference"]["max_output_tokens"]
    rows = [json.loads(line) for line in open(cfg["budget"]["spend_log"])]
    assert rows[0]["purpose"] == "wixqa:facts:wix-e-001"


def test_a_bad_reply_is_retried_once(cfg):
    facts, fake = _split(cfg, ["sorry, no list here", '["Click +."]'])
    assert facts == ["Click +."] and len(fake.calls) == 2


@pytest.mark.parametrize("bad", ["[]", "no array at all"])
def test_a_second_bad_reply_raises_naming_the_question(cfg, bad):
    with pytest.raises(ValueError, match="wix-e-001"):
        _split(cfg, [bad, bad])


def test_more_than_six_facts_are_truncated(cfg):
    facts, _ = _split(cfg, [json.dumps([f"Fact {i}." for i in range(8)])])
    assert facts == [f"Fact {i}." for i in range(6)]


def _gold(path, ids):
    rows = [{"id": qid, "question": f"Question {qid}?", "answer": f"Answer {qid}.",
             "evidence": ["adding-products", "store-basics"]} for qid in ids]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_build_packets_writes_valid_packets_in_input_order(cfg, tmp_path):
    gold, out = tmp_path / "gold.jsonl", tmp_path / "out" / "packets.jsonl"
    _gold(gold, ["wix-e-001", "wix-e-002", "wix-e-003"])
    llm, _ = _llm(cfg, ['["A."]', '["B.", "C."]', '["D."]'])
    build_packets(gold, out, llm, cfg["models"]["judge"])
    packets = [json.loads(line) for line in out.read_text().splitlines()]
    assert [p["id"] for p in packets] == ["wix-e-001", "wix-e-002", "wix-e-003"]
    assert [len(p["required_facts"]) for p in packets] == [1, 2, 1]
    assert all(schema.validate_packet(p) == [] for p in packets)
    assert packets[1]["gold_answer"] == "Answer wix-e-002."
    assert packets[1]["required_facts"][0]["required_evidence"] == ["adding-products", "store-basics"]


def test_a_rerun_skips_ids_already_written(cfg, tmp_path):
    gold, out = tmp_path / "gold.jsonl", tmp_path / "packets.jsonl"
    _gold(gold, ["wix-e-001", "wix-e-002"])
    llm, _ = _llm(cfg, ['["A."]', '["B."]'])
    build_packets(gold, out, llm, cfg["models"]["judge"])

    _gold(gold, ["wix-e-001", "wix-e-002", "wix-e-003"])
    llm, fake = _llm(cfg, ['["C."]'])
    build_packets(gold, out, llm, cfg["models"]["judge"])
    assert len(fake.calls) == 1
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == [
        "wix-e-001", "wix-e-002", "wix-e-003"]
