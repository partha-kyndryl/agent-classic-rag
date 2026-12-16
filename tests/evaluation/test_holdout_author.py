import json
from types import SimpleNamespace

import pytest
import yaml

from common.config import ROOT, load_config
from evaluation import author, holdout, score


def test_holdout_excludes_selected_is_seeded_and_freezes(tmp_path, monkeypatch, capsys):
    cfg = load_config()
    cfg["paths"]["questions"] = str(tmp_path / "used.json")
    cfg["selection"]["holdout"] = {"l1": 1, "l2": 1, "l3": 1, "unanswerable": 1}
    (tmp_path / "used.json").write_text(json.dumps([{"id": "s7so-l1-0001"}]))
    monkeypatch.setattr(holdout, "load_config", lambda: cfg)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    holdout.main(["--seed", "9", "--out", str(a)])
    output = capsys.readouterr().out
    assert "I'm following" not in output
    holdout.main(["--seed", "9", "--out", str(b)])
    assert json.loads(a.read_text()) == json.loads(b.read_text())
    assert "s7so-l1-0001" not in {q["id"] for q in json.loads(a.read_text())}
    with pytest.raises(SystemExit):
        holdout.main(["--seed", "9", "--out", str(a)])


def test_author_writes_scorer_packets_and_rejects_bad_evidence(tmp_path, monkeypatch):
    cfg = load_config()
    cfg["paths"]["source_corpus"] = "data/entlore/corpus"
    monkeypatch.setattr(author, "load_config", lambda: cfg)
    evidence = "kb_doc_2027-06-04_na_b50d28a9#p1"
    source = tmp_path / "author.yaml"
    source.write_text(yaml.safe_dump([
        {"id": "a-set", "question": "Who responded?", "answer": ["Lumfell Dawson"], "evidence": [evidence]},
        {"id": "a-fact", "question": "What?", "answer": "Lumfell Dawson", "evidence": [evidence]},
    ]))
    questions, packets = tmp_path / "q.json", tmp_path / "p.jsonl"
    author.main(["--in", str(source), "--questions-out", str(questions), "--packets-out", str(packets)])
    packet = score.load_packets(packets)
    assert packet["a-set"]["scoring_mode"] == "set_coverage"
    assert packet["a-fact"]["scoring_mode"] == "fact_match"
    assert json.loads(questions.read_text())[0]["split"] == "author"
    from common.records import AnswerRecord
    from common.corpus import Corpus, paragraphs
    corpus = Corpus(ROOT / cfg["paths"]["source_corpus"])
    counts = {doc.id: len(paragraphs(corpus.read(doc.id))) for doc in corpus.docs}
    def record(qid, answer):
        return AnswerRecord(question_id=qid, system="tyson", rung="D0", split="author",
                            answer=answer, citations=[evidence], abstained=False, llm_calls=0,
                            tool_calls=0, input_tokens=0, output_tokens=0, cost_usd=0,
                            latency_s=0, model="fake")
    set_score = score.score_record(record("a-set", ["Lumfell Dawson", "Extra"]), packet["a-set"],
                                   tier="l3", bucket="l3_single", paragraph_count=lambda d: counts.get(d, 0),
                                   judge=lambda *_: False)
    fact_score = score.score_record(record("a-fact", "Lumfell Dawson"), packet["a-fact"],
                                    tier="l3", bucket="l3_single", paragraph_count=lambda d: counts.get(d, 0),
                                    judge=lambda *_: False)
    assert set_score.set_precision == pytest.approx(.5) and set_score.set_recall == 1
    assert fact_score.correct == 1 and fact_score.set_precision is None and fact_score.set_recall is None
    source.write_text(yaml.safe_dump([{"id":"bad", "question":"?", "answer":"x", "evidence":["missing#p0"]}]))
    with pytest.raises(ValueError, match="evidence"):
        author.main(["--in", str(source), "--questions-out", str(questions), "--packets-out", str(packets)])


def test_set_precision_recall_are_exposed():
    precision, recall, _ = score.set_metrics(["Lumfell Dawson", "Extra"], {"required_items": [{"name":"Lumfell Dawson"}]})
    assert precision == pytest.approx(.5) and recall == 1
    precision, recall, _ = score.set_metrics([], {"required_items": [{"name":"Lumfell Dawson"}]})
    assert precision == 0 and recall == 0


def test_run_loads_arbitrary_custom_split_from_override(tmp_path, monkeypatch):
    from evaluation import run
    cfg = load_config()
    custom = tmp_path / "questions.json"
    custom.write_text(json.dumps([{"id": "custom-1", "question": "Q", "tier": "l3",
                                   "bucket": "cross", "split": "author"}]))
    captured = []
    from common.records import AnswerRecord

    def answer(q, rung, *_):
        captured.append((q.id, q.split))
        return AnswerRecord(question_id=q.id, system="x", rung=rung, split=q.split, answer="a",
                            citations=[], abstained=False, llm_calls=0, tool_calls=0,
                            input_tokens=0, output_tokens=0, cost_usd=0.0, latency_s=0.0,
                            model="m")
    system = SimpleNamespace(build=lambda *_: None, answer=answer)
    monkeypatch.setattr(run, "load_config", lambda: cfg)
    monkeypatch.setattr(run, "Ledger", lambda *_: object())
    monkeypatch.setattr(run, "LLM", lambda *_: object())
    monkeypatch.setattr(run.importlib, "import_module", lambda *_: system)
    monkeypatch.setattr(run, "write_jsonl", lambda *_: None)
    run.main(["--system-module", "unused", "--rung", "D0", "--split", "author",
              "--questions", str(custom), "--out", str(tmp_path / "out.jsonl")])
    assert captured == [("custom-1", "author")]


def test_summary_values_sit_under_their_headings():
    from evaluation.score import Score, _summary_table

    s = Score(system="tyson", rung="R3", split="dev", question_id="q", tier="l3", bucket="cross",
              correct=0, partial=0.5, set_precision=0.25, set_recall=0.75, abstained=1, errored=0,
              abstained_wrongly=1, confident_wrong=0, evidence_recall_doc=0.0,
              evidence_recall_para=0.0, citation_valid=0.0, citation_gold_overlap=0.0, llm_calls=1,
              tool_calls=0, input_tokens=1, output_tokens=1, cost_usd=0.0, latency_s=1.0,
              judged=False)
    header, _, row = _summary_table([s])[:3]
    cells = dict(zip(header.strip("| ").split(" | "), row.strip("| ").split(" | ")))
    assert cells["Mean set precision"] == "0.250" and cells["Mean set recall"] == "0.750"
    assert cells["Abstained"] == "1" and cells["Abstained wrongly"] == "1"
