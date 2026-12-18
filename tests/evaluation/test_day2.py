"""Day 2 of the scale test: the manifest's additions and deletions are applied to the work corpus
once, then each named system catches up; the run records each system's sync time and cost and can
resume without applying the changes twice."""
import json
import sys
import types

import pytest

from common.config import ROOT
from common.records import AnswerRecord
from evaluation import closedbook, day2

from tests.agent_exec.test_agent_exec import ScriptedBedrock, final
from tests.contract.conftest import cfg  # noqa: F401  shared fixture


def _fake_system(name, cost):
    mod = types.ModuleType(name)
    mod.seen = []

    def sync(changes, cfg, rung, ledger):
        mod.seen.append([(c.op, c.path) for c in changes])
        ledger.log("tyson", "maintain", "sync", component="fake", trigger="per_change", cost_usd=cost)
    mod.sync = sync
    sys.modules[name] = mod
    return mod


@pytest.fixture
def world(cfg, tmp_path, monkeypatch):
    work, arrivals = tmp_path / "work", tmp_path / "day2"
    (work / "commerce/wix_stores").mkdir(parents=True)
    (work / "commerce/wix_stores/old.md").write_text("old")
    (arrivals / "commerce/wix_stores").mkdir(parents=True)
    (arrivals / "commerce/wix_stores/new.md").write_text("new")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps([{"op": "add", "path": "commerce/wix_stores/new.md"},
                                    {"op": "delete", "path": "commerce/wix_stores/old.md"}]))
    cfg["paths"]["work_corpus"] = str(work)
    cfg["paths"]["ops_ledger"] = str(tmp_path / "ops.jsonl")
    monkeypatch.setattr(day2, "load_config", lambda: cfg)
    monkeypatch.setattr(day2, "ensure_work_corpus", lambda c: work)
    return work, arrivals, manifest, tmp_path / "state.json"


def test_changes_are_applied_once_and_every_system_syncs(world):
    work, arrivals, manifest, state = world
    a, b = _fake_system("fake_day2_a", 0.25), _fake_system("fake_day2_b", 0.0)
    args = ["--manifest", str(manifest), "--day2-dir", str(arrivals), "--state", str(state),
            "--sync", "fake_day2_a:R3G", "--sync", "fake_day2_b:E5"]
    day2.main(args)
    assert (work / "commerce/wix_stores/new.md").read_text() == "new"
    assert not (work / "commerce/wix_stores/old.md").exists()
    expected = [("add", "commerce/wix_stores/new.md"), ("delete", "commerce/wix_stores/old.md")]
    assert a.seen == [expected] and b.seen == [expected]
    done = json.loads(state.read_text())
    assert done["applied"] and done["synced"]["fake_day2_a:R3G"]["cost_usd"] == 0.25
    assert done["synced"]["fake_day2_b:E5"]["wall_s"] >= 0
    day2.main(args)  # resume: nothing applied or synced twice
    assert len(a.seen) == 1 and len(b.seen) == 1


def test_a_missing_arrival_stops_before_anything_changes(world):
    work, arrivals, manifest, state = world
    (arrivals / "commerce/wix_stores/new.md").unlink()
    with pytest.raises(FileNotFoundError):
        day2.main(["--manifest", str(manifest), "--day2-dir", str(arrivals), "--state", str(state)])
    assert (work / "commerce/wix_stores/old.md").exists() and not state.exists()


def test_closed_book_answers_without_any_corpus(cfg):
    from common.ledger import Ledger
    from common.llm import LLM
    from common.questions import Question
    fake = ScriptedBedrock([final('{"answer": "Use the Products tab", "citations": []}')])
    q = Question(id="q1", question="How do I add a product?", tier="1doc", bucket="stable", split="test")
    rec = closedbook.answer(q, "C0", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert isinstance(rec, AnswerRecord) and rec.answer == "Use the Products tab" and rec.system == "closedbook"
    sent = fake.calls[0]
    assert "toolConfig" not in sent and "How do I add a product?" in sent["messages"][0]["content"][0]["text"]


def test_closed_book_record_carries_cached_tokens(cfg):
    from common.ledger import Ledger
    from common.llm import LLM
    from common.questions import Question
    fake = ScriptedBedrock([final('{"answer": "x", "citations": []}')],
                           usage={"inputTokens": 10, "cacheReadInputTokens": 30, "outputTokens": 5})
    q = Question(id="q1", question="?", tier="1doc", bucket="stable", split="test")
    rec = closedbook.answer(q, "C0", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert (rec.input_tokens, rec.cache_read_tokens, rec.cache_write_tokens) == (40, 30, 0)
