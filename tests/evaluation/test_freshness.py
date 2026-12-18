import json
import sys
import types

import pytest
import yaml

from common.config import ROOT, load_config
from common.corpus import ensure_work_corpus
from common.records import AnswerRecord

from evaluation import freshness


@pytest.fixture
def cfg(tmp_path, mini_corpus):
    c = load_config()
    c["paths"]["runs"] = str(tmp_path / "runs")
    c["paths"]["work_corpus"] = str(tmp_path / "runs/corpus")
    c["paths"]["ops_ledger"] = str(tmp_path / "runs/ops_ledger.jsonl")
    c["budget"]["spend_log"] = str(tmp_path / "runs/spend.jsonl")
    c["paths"]["source_corpus"] = str(mini_corpus)
    c["paths"]["questions"] = str(tmp_path / "selected_questions.json")
    (tmp_path / "selected_questions.json").write_text("""[
        {"id": "q1", "question": "modify q", "tier": "l1", "bucket": "l1", "split": "test"},
        {"id": "q2", "question": "add q", "tier": "l1", "bucket": "l1", "split": "test"},
        {"id": "q3", "question": "delete q", "tier": "l1", "bucket": "l1", "split": "test"}
    ]""")
    return c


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


def _register_fake_system(name):
    """A fake system whose answer() echoes the whole work corpus, so mutations are
    directly observable, and whose sync() logs one ledger row with a known cost."""
    mod = types.ModuleType(name)

    def build(cfg, rung, ledger):
        pass

    def answer(question, rung, cfg, llm, ledger):
        root = ROOT / cfg["paths"]["work_corpus"]
        combined = "\n".join(sorted(p.read_text() for p in root.rglob("*.md")))
        return AnswerRecord(question_id=question.id, system="tyson", rung=rung, split=question.split,
                             answer=combined, citations=[], abstained=False, llm_calls=0, tool_calls=0,
                             input_tokens=0, output_tokens=0, cost_usd=0.0, latency_s=0.0,
                             model=cfg["models"]["answer"])

    def sync(changes, cfg, rung, ledger):
        ledger.log("tyson", "maintain", "sync", component="fake", trigger="per_change", cost_usd=0.01)

    mod.build, mod.answer, mod.sync = build, answer, sync
    sys.modules[name] = mod
    return name


def test_modify_add_delete_sync_and_restore(cfg, mini_corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(freshness, "load_config", lambda: cfg)
    module_name = _register_fake_system("fake_fresh_modify")
    mutations = [
        {"id": "m1", "kind": "modify", "question_id": "q1", "path": "knowledge_base/kb_doc_a.md",
         "old": "Uses PostgreSQL.", "new": "Uses MySQL.", "expect_before": "PostgreSQL",
         "expect_after": "MySQL"},
        {"id": "m2", "kind": "add", "question_id": "q2", "path": "reports/rpt_c.md",
         "content": "---\nauthors: Dee\n---\n\nWeek 4 done.", "expect_before": "zzz-not-present",
         "expect_after": "Week 4 done"},
        {"id": "m3", "kind": "delete", "question_id": "q3", "path": "faults/kb_doc_c.md",
         "expect_before": "Responders: Cy", "expect_after": "Zeleneon"},
    ]
    mutations_path = tmp_path / "mutations.yaml"
    mutations_path.write_text(yaml.safe_dump(mutations))
    out_path = tmp_path / "out.jsonl"

    freshness.main(["--system-module", module_name, "--rung", "F0", "--mutations",
                     str(mutations_path), "--out", str(out_path)])

    rows = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert len(rows) == 3
    for row in rows:
        assert row["fresh_ok"] is True
        assert row["restored_ok"] is True
        assert row["ledger_ops"] == 1
        assert row["sync_cost_usd"] == pytest.approx(0.01)
        assert row["sync_wall_s"] >= 0
        assert row["before"]["question_id"] == row["after"]["question_id"]

    # work corpus is back to its original state after every mutation restores
    work_root = freshness.ROOT / cfg["paths"]["work_corpus"]
    assert (work_root / "knowledge_base/kb_doc_a.md").read_text() == (
        mini_corpus / "knowledge_base/kb_doc_a.md").read_text()
    assert not (work_root / "reports/rpt_c.md").exists()
    assert (work_root / "faults/kb_doc_c.md").read_text() == (
        mini_corpus / "faults/kb_doc_c.md").read_text()

    # the pristine source corpus was never touched
    assert (mini_corpus / "knowledge_base/kb_doc_a.md").read_text().startswith("## Zeleneon")
    assert (mini_corpus / "faults/kb_doc_c.md").exists()


def test_modify_fails_clearly_when_old_is_not_unique(cfg, mini_corpus, tmp_path):
    work_root = ensure_work_corpus(cfg)

    with pytest.raises(ValueError, match="found 0"):
        freshness.apply_change(work_root, {"id": "bad", "kind": "modify",
                                            "path": "knowledge_base/kb_doc_a.md",
                                            "old": "not present anywhere", "new": "x"})

    (work_root / "knowledge_base/kb_doc_a.md").write_text("dup dup")
    with pytest.raises(ValueError, match="found 2"):
        freshness.apply_change(work_root, {"id": "bad2", "kind": "modify",
                                            "path": "knowledge_base/kb_doc_a.md",
                                            "old": "dup", "new": "x"})


def test_fresh_ok_true_when_expect_before_absent(cfg, mini_corpus, tmp_path, monkeypatch):
    """A mutation with no expect_before (e.g. an add, where nothing was there before)
    must not be penalized for the empty string being a substring of every answer."""
    monkeypatch.setattr(freshness, "load_config", lambda: cfg)
    module_name = _register_fake_system("fake_fresh_no_expect_before")
    mutations = [
        {"id": "m2", "kind": "add", "question_id": "q2", "path": "reports/rpt_c.md",
         "content": "---\nauthors: Dee\n---\n\nWeek 4 done.", "expect_after": "Week 4 done"},
    ]
    mutations_path = tmp_path / "mutations.yaml"
    mutations_path.write_text(yaml.safe_dump(mutations))
    out_path = tmp_path / "out.jsonl"

    freshness.main(["--system-module", module_name, "--rung", "F0", "--mutations",
                     str(mutations_path), "--out", str(out_path)])

    rows = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert rows[0]["fresh_ok"] is True


def test_fresh_ok_handles_list_answer(cfg, mini_corpus, tmp_path, monkeypatch):
    """A set-answer system may return a list for AnswerRecord.answer; fresh_ok must
    compare against its JSON form instead of crashing on .lower()."""
    monkeypatch.setattr(freshness, "load_config", lambda: cfg)
    module_name = _register_fake_system("fake_fresh_list_answer")
    mod = sys.modules[module_name]

    def answer(question, rung, cfg, llm, ledger):
        return AnswerRecord(question_id=question.id, system="tyson", rung=rung, split=question.split,
                             answer=["MySQL", "Ann"], citations=[], abstained=False, llm_calls=0,
                             tool_calls=0, input_tokens=0, output_tokens=0, cost_usd=0.0, latency_s=0.0,
                             model=cfg["models"]["answer"])

    mod.answer = answer
    mutations = [
        {"id": "m1", "kind": "modify", "question_id": "q1", "path": "knowledge_base/kb_doc_a.md",
         "old": "Uses PostgreSQL.", "new": "Uses MySQL.", "expect_before": "PostgreSQL",
         "expect_after": "MySQL"},
    ]
    mutations_path = tmp_path / "mutations.yaml"
    mutations_path.write_text(yaml.safe_dump(mutations))
    out_path = tmp_path / "out.jsonl"

    freshness.main(["--system-module", module_name, "--rung", "F0", "--mutations",
                     str(mutations_path), "--out", str(out_path)])

    rows = [json.loads(line) for line in out_path.read_text().splitlines()]
    assert rows[0]["fresh_ok"] is True
    assert rows[0]["after"]["answer"] == ["MySQL", "Ann"]


def test_before_and_after_traces_are_kept_separately(cfg, tmp_path, monkeypatch):
    from common.records import trace_file

    monkeypatch.setattr(freshness, "load_config", lambda: cfg)
    name = _register_fake_system("fake_fresh_traces")
    fake = sys.modules[name]
    echo = fake.answer

    def answer(question, rung, cfg, llm, ledger):
        record = echo(question, rung, cfg, llm, ledger)
        path = trace_file(cfg, "tyson", rung, question.id)
        path.write_text(record.answer)
        record.trace_path = str(path)
        return record

    fake.answer = answer
    mutations = [{"id": "m1", "kind": "modify", "question_id": "q1",
                  "path": "knowledge_base/kb_doc_a.md", "old": "Uses PostgreSQL.",
                  "new": "Uses MySQL."}]
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(mutations))
    out = tmp_path / "fresh_fake_F0.jsonl"

    freshness.main(["--system-module", name, "--rung", "F0", "--mutations", str(tmp_path / "m.yaml"),
                    "--out", str(out)])

    row = json.loads(out.read_text().splitlines()[0])
    before, after = row["before"]["trace_path"], row["after"]["trace_path"]
    assert before != after
    assert "PostgreSQL" in open(before).read() and "MySQL" in open(after).read()


def test_answer_and_rerank_models_can_be_overridden(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(freshness, "load_config", lambda: cfg)
    name = _register_fake_system("fake_fresh_models")
    seen = {}
    sys.modules[name].build = lambda cfg, rung, ledger: seen.update(cfg["models"])
    (tmp_path / "m.yaml").write_text("[]")
    freshness.main(["--system-module", name, "--rung", "F0", "--mutations", str(tmp_path / "m.yaml"),
                    "--answer-model", "us.openai.gpt-6.2-sol", "--rerank-model", "us.openai.gpt-6-luna",
                    "--out", str(tmp_path / "out.jsonl")])
    assert (seen["answer"], seen["rerank"]) == ("us.openai.gpt-6.2-sol", "us.openai.gpt-6-luna")
