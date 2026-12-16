import json

import pytest

from common.config import load_config
from common.corpus import paragraphs
from common.ledger import Ledger
from common.llm import LLM
from common.prompts import ANSWER_RULES
from common.questions import Question
from grep_rag import system
from grep_rag.search import deterministic_terms, passages

REPORT = """---
document_type: report
department: Platform Ops Dept
---

## This Week's Work

Line one.
Line two.
Line three.
Line four.
Line five.
Line six.
Line seven.
Volcano scheduler upgraded.
Line nine, for all departments.

Line eleven.
Volcano quota fixed.
"""

KB = "## Notes\n\nThe volcano controller restarted.\n\nUnrelated text about PostgreSQL.\n"
OTHER = "## Other\n\nNothing about the scheduler here. Departments plan work.\n"


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "runs" / "corpus"
    for folder, name, text in [("reports", "report_a", REPORT), ("knowledge_base", "kb_doc_b", KB),
                               ("knowledge_base", "kb_doc_c", OTHER),
                               ("faults", "kb_doc_d", "## Incident\n\nDepartments affected: all.\n")]:
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / f"{name}.md").write_text(text)
    return root


@pytest.fixture
def cfg(tmp_path, corpus):
    c = load_config()
    c["paths"]["runs"] = str(tmp_path / "runs")
    c["paths"]["work_corpus"] = str(corpus)
    c["paths"]["ops_ledger"] = str(tmp_path / "runs/ops_ledger.jsonl")
    c["budget"]["spend_log"] = str(tmp_path / "runs/spend.jsonl")
    return c


class Fake:
    """bedrock-runtime stand-in: reply(system_text, user_text) -> text."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def converse(self, **kw):
        self.calls.append(kw)
        text = self.reply(kw.get("system", [{}])[0].get("text", ""), kw["messages"][0]["content"][0]["text"])
        return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}},
                "usage": {"inputTokens": 100, "outputTokens": 10}, "stopReason": "end_turn"}


def question(text="if Volcano broke, which departments would feel it?"):
    return Question(id="q1", question=text, tier="l3", bucket="cross", split="dev")


def answering(terms):
    def reply(system_text, user_text):
        if system_text == ANSWER_RULES:
            return '{"answer": ["Platform Ops Dept"], "citations": ["report_a#p0"]}'
        return json.dumps({"terms": terms})
    return reply


def test_every_match_gets_plus_minus_n_lines_and_overlapping_windows_merge(corpus):
    found = passages(corpus, ["volcano"], context=2, frontmatter=False)
    report = [p for p in found if p.doc_id == "report_a"]
    # matches on lines 15 and 19: windows 13-17 and 17-20 overlap, so one passage
    assert [(p.start, p.end) for p in report] == [(13, 20)]
    assert {p.doc_id for p in found} == {"report_a", "kb_doc_b"}  # no top-k: every matching file


def test_passages_mark_paragraphs_with_the_scorers_numbering(corpus):
    [kb] = [p for p in passages(corpus, ["volcano"], context=0, frontmatter=False)
            if p.doc_id == "kb_doc_b"]
    assert "[kb_doc_b#p1]" in kb.render()
    assert paragraphs(KB)[1] == "The volcano controller restarted."


def test_frontmatter_is_added_for_matched_files_only(corpus):
    found = passages(corpus, ["volcano"], context=1, frontmatter=True)
    report = [p for p in found if p.doc_id == "report_a"]
    assert report[0].start == 1 and "department: Platform Ops Dept" in report[0].render()
    assert all(p.doc_id != "kb_doc_c" for p in found)


def test_g1_uses_two_llm_calls_and_searches_the_extracted_terms(cfg):
    fake = Fake(answering(["Volcano"]))
    record = system.answer(question(), "G1", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert record.llm_calls == 2 and record.answer == ["Platform Ops Dept"]
    trace = json.loads(open(record.trace_path).read())
    assert trace["terms"] == ["Volcano"] and set(trace["files"]) == {"report_a", "kb_doc_b"}
    extraction_prompt = fake.calls[0]["messages"][0]["content"][0]["text"]
    assert "Volcano" in extraction_prompt.split("spaCy analysis", 1)[1]  # spaCy feeds the LLM
    answer_prompt = fake.calls[1]["messages"][0]["content"][0]["text"]
    assert "Volcano scheduler upgraded." in answer_prompt and "department:" not in answer_prompt
    assert fake.calls[1]["system"][0]["text"] == ANSWER_RULES


def test_g2_adds_frontmatter_to_the_same_search(cfg):
    fake = Fake(answering(["Volcano"]))
    system.answer(question(), "G2", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert "department: Platform Ops Dept" in fake.calls[1]["messages"][0]["content"][0]["text"]


def test_g3_extracts_terms_deterministically_and_makes_one_llm_call(cfg):
    fake = Fake(answering([]))
    record = system.answer(question(), "G3", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert record.llm_calls == 1 and len(fake.calls) == 1
    trace = json.loads(open(record.trace_path).read())
    assert "Volcano" in trace["terms"]


def test_deterministic_terms_keep_names_and_identifiers_and_drop_words_most_documents_use(corpus):
    terms = deterministic_terms("Did Volcano or the qwen30B-v2 job affect departments?", corpus,
                                max_df=0.5)
    assert "Volcano" in terms and "qwen30B-v2" not in terms  # absent from the corpus: dropped
    assert "departments" not in terms                          # in 3 of 4 documents
    assert deterministic_terms("What about the PostgreSQL scheduler?", corpus, max_df=0.5) == \
        ["PostgreSQL", "scheduler"]


def test_keyword_extraction_failure_is_recorded_and_nothing_is_searched(cfg):
    fake = Fake(lambda s, u: "no json here")
    record = system.answer(question(), "G1", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert record.error == "keyword_extraction_failed" and record.llm_calls == 2  # one retry
    assert json.loads(open(record.trace_path).read())["files"] == []


def test_evidence_over_the_context_window_is_reported_not_truncated(cfg):
    cfg["grep"]["context_tokens"] = 50
    fake = Fake(answering(["Volcano"]))
    record = system.answer(question(), "G1", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert record.error.startswith("context_overflow") and len(fake.calls) == 1
    assert json.loads(open(record.trace_path).read())["est_input_tokens"] > 50
