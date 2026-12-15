import json

import pytest

from common.config import load_config
from common.llm import LLM
from common.records import AnswerRecord
from evaluation.judge import Judge
from evaluation.score import score_record


class FakeBedrock:
    def __init__(self, text='{"verdict": "yes", "reason": "Same fact."}'):
        self.calls = []
        self.text = text

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "output": {"message": {"content": [{"text": self.text}]}},
            "usage": {"inputTokens": 10, "outputTokens": 5},
        }


def make_llm(tmp_path, client, config=None):
    cfg = config or load_config()
    cfg["paths"]["runs"] = str(tmp_path)
    cfg["budget"]["spend_log"] = str(tmp_path / "spend.jsonl")
    return LLM(cfg, client=client)


def test_blind_prompt_and_persistent_cache(tmp_path):
    client = FakeBedrock()
    llm = make_llm(tmp_path, client)
    judge = Judge(llm)
    record = AnswerRecord(
        question_id="q1", system="holyfield", rung="secret-rung", split="test",
        answer="The request had expired.", citations=["private_doc#p0"], abstained=False,
        llm_calls=3, tool_calls=4, input_tokens=20, output_tokens=10, cost_usd=12.34,
        latency_s=5, model="fake",
    )
    packet = {"answer_status": "answerable", "scoring_mode": "fact_match",
              "expected_answer_type": "short_answer", "question_text": "Why did it fail?",
              "required_facts": [{"fact_preview": "The request timed out.", "points": 1}]}
    result = score_record(record, packet, tier="l1", bucket="l1", paragraph_count=lambda _: 1,
                          judge=judge)
    assert result.judged and result.correct
    assert len(client.calls) == 1
    call, = client.calls
    assert call["modelId"] == llm.cfg["models"]["judge"]
    assert json.loads(call["messages"][0]["content"][0]["text"]) == {
        "question": "Why did it fail?",
        "gold_fact": "The request timed out.",
        "candidate_answer": record.answer,
    }
    for private in (record.system, record.rung, record.citations[0], str(record.cost_usd)):
        assert private not in json.dumps(call)

    new_judge = Judge(make_llm(tmp_path, client))
    assert new_judge(packet["question_text"], "The request timed out.", record.answer)
    assert len(client.calls) == 1
    assert new_judge.spend_usd == 0
    logged, = (tmp_path / "spend.jsonl").read_text().splitlines()
    assert json.loads(logged)["purpose"] == "judge"
    assert json.loads(logged)["cost"] == judge.spend_usd > 0


def test_cache_differentiates_models_and_caches_no(tmp_path):
    client = FakeBedrock('```json\n{"verdict":"no","reason":"Different subject."}\n```')
    llm = make_llm(tmp_path, client)
    assert Judge(llm)("Q", "F", "A") is False
    assert Judge(llm)("Q", "F", "A") is False
    assert len(client.calls) == 1

    other = load_config()
    other["models"]["judge"] = other["models"]["rerank"]
    assert Judge(make_llm(tmp_path, client, other))("Q", "F", "A") is False
    assert len(client.calls) == 2


def test_invalid_verdict_can_be_retried(tmp_path):
    client = FakeBedrock('{"verdict": "maybe", "reason": "Unclear"}')
    judge = Judge(make_llm(tmp_path, client))
    with pytest.raises(ValueError, match="yes/no verdict"):
        judge("Q", "F", "A")
    client.text = '{"verdict": "no", "reason": "Unclear"}'
    assert judge("Q", "F", "A") is False
    assert len(client.calls) == 2
