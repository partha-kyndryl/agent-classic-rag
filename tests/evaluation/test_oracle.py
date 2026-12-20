import json

import pytest

from common.config import load_config
from common.llm import LLM
from tests.contract.conftest import FakeBedrock

from evaluation import oracle


@pytest.fixture
def mini_corpus(tmp_path):
    root = tmp_path / "source"
    for genre, name, text in [
        ("knowledge_base", "kb_doc_a", "## Zeleneon\n\nUses PostgreSQL.\n\n\nOwner: Ann"),
        ("reports", "rpt_b", "---\nauthors: Bo\n---\n\nWeek 3 done."),
        ("faults", "kb_doc_c", "## Incident\n\n- Responders: Cy"),
    ]:
        (root / genre).mkdir(parents=True, exist_ok=True)
        (root / genre / f"{name}.md").write_text(text)
    return root


@pytest.fixture
def cfg(tmp_path, mini_corpus):
    c = load_config()
    c["paths"]["runs"] = str(tmp_path / "runs")
    c["paths"]["ops_ledger"] = str(tmp_path / "runs/ops_ledger.jsonl")
    c["budget"]["spend_log"] = str(tmp_path / "runs/spend.jsonl")
    c["paths"]["source_corpus"] = str(mini_corpus)
    c["paths"]["entlore"] = str(tmp_path / "entlore")
    c["paths"]["questions"] = str(tmp_path / "selected_questions.json")
    (tmp_path / "selected_questions.json").write_text(json.dumps([
        {"id": "q1", "question": "What database does Zeleneon use, and who handled the incident?",
         "tier": "l2", "bucket": "cross", "split": "test"},
        {"id": "q2", "question": "unanswerable thing", "tier": "l3", "bucket": "unanswerable_single",
         "split": "test"},
    ]))
    (tmp_path / "entlore").mkdir()
    (tmp_path / "entlore" / "golden_packets.jsonl").write_text("\n".join([
        json.dumps({"id": "q1", "required_evidence": ["kb_doc_a"],
                    "required_facts": [{"required_evidence": ["kb_doc_c#p0"]}],
                    "evidence_policy": {"supporting": {"q1:f0": ["rpt_b"], "q1:f1": ["kb_doc_a"]}}}),
        json.dumps({"id": "q2", "required_evidence": [], "required_facts": []}),
    ]) + "\n")
    return c


def test_oracle_prompt_has_every_gold_doc_labelled_and_records_system_oracle(cfg, monkeypatch):
    monkeypatch.setattr(oracle, "load_config", lambda: cfg)
    fake = FakeBedrock(text='{"answer": "PostgreSQL, handled by Cy", "citations": ["kb_doc_a#p1"]}')
    monkeypatch.setattr(oracle, "LLM", lambda c: LLM(c, client=fake))
    out_path = cfg["paths"]["runs"] + "/oracle.jsonl"

    oracle.main(["--split", "test", "--out", out_path])

    rows = [json.loads(line) for line in open(out_path)]
    assert len(rows) == 2
    assert all(r["system"] == "oracle" and r["rung"] == "O0" for r in rows)

    q1_prompt = fake.calls[0]["messages"][0]["content"][0]["text"]
    assert "[kb_doc_a#p0]" in q1_prompt and "[kb_doc_a#p1]" in q1_prompt
    assert "[kb_doc_c#p0]" in q1_prompt
    assert "--- kb_doc_a (knowledge_base) ---" in q1_prompt
    assert "--- kb_doc_c (incidents) ---" in q1_prompt
    # evidence_policy.supporting docs are included (across all its fact-id labels), deduped
    assert "--- rpt_b (reports) ---" in q1_prompt
    assert q1_prompt.count("--- kb_doc_a (knowledge_base) ---") == 1
    assert rows[0]["answer"] == "PostgreSQL, handled by Cy"
    assert rows[0]["citations"] == ["kb_doc_a#p1"]

    q2_prompt = fake.calls[1]["messages"][0]["content"][0]["text"]
    assert "Evidence:\n" in q2_prompt and "---" not in q2_prompt.split("Evidence:\n")[1]


def test_oracle_uses_the_given_answer_model_and_skips_gold_docs_missing_from_the_corpus(cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(oracle, "load_config", lambda: cfg)
    packets = tmp_path / "entlore" / "golden_packets.jsonl"
    packets.write_text(json.dumps({"id": "q1", "required_facts": [
        {"required_evidence": ["kb_doc_a"]}, {"required_evidence": ["added_on_day_2"]}]}) + "\n"
        + json.dumps({"id": "q2", "required_facts": [{"required_evidence": ["added_on_day_2"]}]}) + "\n")
    fake = FakeBedrock(text='{"answer": "PostgreSQL", "citations": ["kb_doc_a#p1"]}')
    monkeypatch.setattr(oracle, "LLM", lambda c: LLM(c, client=fake))
    out_path = cfg["paths"]["runs"] + "/oracle.jsonl"

    oracle.main(["--split", "test", "--out", out_path, "--answer-model", "us.openai.gpt-6.2-sol"])

    rows = [json.loads(line) for line in open(out_path)]
    assert [r["model"] for r in rows] == ["us.openai.gpt-6.2-sol"] * 2
    assert all(c["modelId"] == "us.openai.gpt-6.2-sol" for c in fake.calls)
    assert "--- kb_doc_a" in fake.calls[0]["messages"][0]["content"][0]["text"]
    assert "added_on_day_2" not in fake.calls[0]["messages"][0]["content"][0]["text"]
    assert "---" not in fake.calls[1]["messages"][0]["content"][0]["text"].split("Evidence:\n")[1]
