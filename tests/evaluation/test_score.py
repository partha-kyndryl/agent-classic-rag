import csv
import json
from dataclasses import replace

import pytest

from common.config import ROOT, load_config
from common.corpus import Corpus, paragraphs
from common.records import AnswerRecord, write_jsonl
from evaluation import score


@pytest.fixture(scope="module")
def gold_and_corpus():
    paths = load_config()["paths"]
    packets = score.load_packets(ROOT / paths["entlore"] / "golden_packets.jsonl")
    corpus = Corpus(ROOT / paths["source_corpus"])
    return packets, corpus


def answer_record(packet, **overrides):
    return replace(AnswerRecord(
        question_id=packet["id"], system="oracle", rung="R0", split="test",
        answer=packet["gold_answer"], citations=sorted(score.required_evidence(packet)),
        abstained=False, llm_calls=2, tool_calls=3, input_tokens=10, output_tokens=5,
        cost_usd=0.01, latency_s=2.0, model="fake",
    ), **overrides)


def never_judge(*args):
    pytest.fail(f"Unexpected judge call: {args}")


@pytest.mark.parametrize("question_id", ["s7so-l1-0001", "s7so-l1-0004"])
def test_gold_answers_and_evidence(gold_and_corpus, question_id):
    packets, corpus = gold_and_corpus
    packet = packets[question_id]
    result = score.score_record(
        answer_record(packet), packet, tier="l1", bucket="l1",
        paragraph_count=lambda doc_id: len(paragraphs(corpus.read(doc_id))), judge=never_judge,
    )
    assert result.correct == result.partial == 1
    assert result.evidence_recall_doc == result.evidence_recall_para == result.citation_valid == 1
    assert result.citation_gold_overlap == 1
    assert result.judged is False


def test_set_precision_penalty_and_input_formats(gold_and_corpus):
    packets, _ = gold_and_corpus
    packet = packets["s7so-l1-0001"]
    spec = packet["set_scoring"]
    assert score.set_metrics(json.dumps(packet["gold_answer"]), spec) == (1, 1, 1)
    assert score.set_metrics(" LUMFELL DAWSON; Kara Ingram Otis and Leon Yates! ", spec) == (1, 1, 1)
    extra = [*packet["gold_answer"], "Unexpected entity"]
    assert score.set_metrics(extra, spec) == pytest.approx((0.75, 1, 6 / 7))
    assert score.set_metrics(extra, dict(spec, extra_item_penalty=2)) == pytest.approx((0.6, 1, 0.75))


def test_set_matching_assigns_each_item_once():
    spec = {"required_items": [{"project": "Luna Holt"}, {"project": "Luna Landry"}]}
    assert score.set_metrics(["Luna"], spec) == pytest.approx((1, 0.5, 2 / 3))
    assert score.set_metrics(["Luna", "Luna Holt"], spec) == (1, 1, 1)


def test_abstentions_and_confident_wrong(gold_and_corpus):
    packets, _ = gold_and_corpus
    for status in ("answerable", "unanswerable"):
        packet = next(p for p in packets.values() if p["answer_status"] == status)
        result = score.score_record(
            answer_record(packet, abstained=True, citations=[]), packet,
            tier="l1", bucket="test", paragraph_count=lambda _: 0, judge=never_judge,
        )
        assert result.correct == result.partial == (status == "unanswerable")
        assert result.abstained == 1
        assert result.abstained_wrongly == (status == "answerable")
        assert result.confident_wrong == 0
        assert result.citation_valid == result.citation_gold_overlap == 0

    unanswerable = next(p for p in packets.values() if p["answer_status"] == "unanswerable")
    result = score.score_record(
        answer_record(unanswerable, citations=[]), unanswerable, tier="l3", bucket="test",
        paragraph_count=lambda _: 0, judge=never_judge,
    )
    assert result.correct == result.abstained_wrongly == 0
    assert result.confident_wrong == 1


def test_errored_records_are_not_confident_wrong_or_correct(gold_and_corpus):
    packets, _ = gold_and_corpus
    packet = packets["s7so-l1-0001"]
    result = score.score_record(
        answer_record(packet, error="exceeded time limit"), packet, tier="l1", bucket="l1",
        paragraph_count=lambda _: 99, judge=never_judge,
    )
    assert result.errored == 1
    assert result.confident_wrong == 0
    assert result.correct == 0


def test_weighted_fact_fallback_and_count_equality(gold_and_corpus):
    packets, _ = gold_and_corpus
    packet = packets["s7so-l3-0006"]
    kwargs = {"tier": "l3", "bucket": "l3_single", "paragraph_count": lambda _: 99}
    assert score.score_record(answer_record(packet, answer="11.0 people"), packet,
                              judge=never_judge, **kwargs).correct == 1

    judged = []

    def reject(question, fact, answer):
        judged.append((question, fact, answer))
        return False

    result = score.score_record(answer_record(packet, answer="111 people"), packet,
                                judge=reject, **kwargs)
    assert result.correct == 0
    assert result.judged is True
    assert judged == [(packet["question_text"], "11", "111 people")]

    packet = dict(packet, expected_answer_type="structured", required_facts=[
        {"fact_preview": "Alice; Bob", "points": 2},
        {"fact_preview": "Carol; David", "points": 1},
    ])
    result = score.score_record(answer_record(packet, answer="Bob, Alice and Carol"), packet,
                                judge=reject, **kwargs)
    assert result.correct == 0
    assert result.partial == pytest.approx(2 / 3)
    assert judged[-1] == (packet["question_text"], "Carol; David", "Bob, Alice and Carol")


def test_citation_metrics_use_distinct_docs_and_zero_based_work_paragraphs(gold_and_corpus):
    packets, _ = gold_and_corpus
    packet = dict(packets["s7so-l1-0004"], required_evidence=["second#p0"])
    gold, = (pointer for pointer in score.required_evidence(packet) if pointer != "second#p0")
    citations = [gold, "second", "kb_doc_nodate_na_96d6e5e5#p0",
                 "kb_doc_nodate_na_96d6e5e5#p1", "missing#p0"]
    counts = {gold.split("#")[0]: 2, "second": 1, "kb_doc_nodate_na_96d6e5e5": 1}
    result = score.score_record(
        answer_record(packet, citations=citations), packet, tier="l1", bucket="l1",
        paragraph_count=lambda doc_id: counts.get(doc_id, 0), judge=never_judge,
    )
    assert result.evidence_recall_doc == 1
    assert result.evidence_recall_para == 0.5
    assert result.citation_valid == 0.4
    assert result.citation_gold_overlap == 0.75


def test_score_results_uses_source_corpus_unless_overridden(tmp_path):
    cfg = load_config()
    work_root = tmp_path / "work-corpus"
    (work_root / "knowledge_base").mkdir(parents=True)
    (work_root / "knowledge_base" / "work_only.md").write_text("A work-only paragraph.")
    cfg["paths"]["work_corpus"] = str(work_root)
    packet = score.load_packets(ROOT / cfg["paths"]["entlore"] / "golden_packets.jsonl")["s7so-l1-0001"]
    record = answer_record(packet, citations=["work_only#p0"])

    default_score, = score.score_results([record], cfg, never_judge)
    work_score, = score.score_results([record], cfg, never_judge, corpus_root=work_root)

    assert default_score.citation_valid == 0
    assert work_score.citation_valid == 1


def test_cli_writes_scores_and_grouped_summary(gold_and_corpus, tmp_path, monkeypatch):
    packets, corpus = gold_and_corpus
    cfg = load_config()
    cfg["paths"]["work_corpus"] = str(corpus.root)
    cfg["paths"]["runs"] = str(tmp_path)
    monkeypatch.setattr(score, "load_config", lambda: cfg)
    packet = packets["s7so-l1-0001"]
    record = answer_record(packet)
    wrong = replace(record, answer=[], cost_usd=0.02, latency_s=4)
    other_packet = packets["s7so-l1-0004"]
    another = answer_record(other_packet, system="tyson")
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    out = tmp_path / "reports/scores.csv"
    summary = tmp_path / "reports/summary.md"
    write_jsonl(first, [wrong, another])
    write_jsonl(second, [another, answer_record(other_packet)])

    score.main(["--results", str(first), str(second), "--out", str(out), "--summary", str(summary)])

    with out.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert rows[0]["question_id"] == wrong.question_id
    assert rows[0]["confident_wrong"] == "1"
    assert rows[0]["judged"] == "False"
    report = summary.read_text()
    assert "Judge spend for this scoring run (USD) = 0.000000" in report
    assert "## By bucket" in report and "## By tier" in report
    assert "Errored" in report
    assert "citation gold overlap (lower bound)" in report
    assert "| oracle | R0 | test | 2 | 1 | 50.0% |" in report
    assert "| 0.030000 | 0.030000 | 3.000 | 3.800 |" in report


def test_fact_collector_preserves_score():
    packet = {"id": "q", "question_text": "Question?", "answer_status": "answerable",
              "scoring_mode": "fact_match", "expected_answer_type": "text",
              "required_facts": [{"fact_id": "f1", "fact_preview": "alpha", "points": 1},
                                 {"fact_id": "f2", "fact_preview": "beta", "points": 1}]}
    record = answer_record(dict(packet, gold_answer="alpha"), citations=[])
    kwargs = dict(tier="l1", bucket="test", paragraph_count=lambda _: 0, judge=lambda *_: True)
    facts = []
    assert score.score_record(record, packet, facts=facts, **kwargs) == score.score_record(record, packet, **kwargs)
    assert facts == [{"question_id": "q", "fact_id": "f1", "matched": True, "method": "exact"},
                     {"question_id": "q", "fact_id": "f2", "matched": True, "method": "judge"}]
