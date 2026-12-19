"""E7: a corpus-agnostic skill plus field notes the model writes from its own exploration."""
import json
import re

import pytest

from agent_exec import fieldnotes, system
from common.ledger import Ledger
from common.llm import LLM
from tests.agent_exec.test_agent_exec import Q, FakeSandbox, ScriptedBedrock, final, setup, tool  # noqa: F401

BODY = "Para one.\n\nPara two."


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    docs = {
        "billing/invoices/inv-a.md": "---\ntitle: Invoices A\nurl: u\n---\n# Invoices A\n\n" + BODY,
        "billing/invoices/inv-b.md": "---\ntitle: Invoices B\n---\n# Invoices B\n\n" + "x" * 3000,
        "billing/refunds/ref-a.md": "# Refunds\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n![img](i.png)",
        "billing/refunds/ref-b.md": "# Refunds\n\n" + "y " * 4000,
        "people/hr-a.md": "# Leave\n\n```\ncode\n```\n\nSee https://x.y",
        "people/hr-b.md": "# Leave\n\n" + BODY,
        "people/page.html": "<html><h1>Page</h1><table><tr><td>1</td></tr></table></html>",
    }
    for rel, text in docs.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def test_profile_reports_formats_sizes_and_structure(corpus):
    p = fieldnotes.profile(corpus)
    assert p["documents"] == 7
    assert p["file_types"] == {".html": 1, ".md": 6}
    assert p["folders"]["top"] == {"billing": 4, "people": 3}
    assert p["folders"]["leaf"]["billing/invoices"] == 2 and p["folders"]["leaf_count"] == 3
    assert p["chars"]["max"] > p["chars"]["median"] > p["chars"]["min"] > 0
    assert p["front_matter_keys"] == {"title": 2, "url": 1}
    assert p["share_with"]["table"] == pytest.approx(2 / 7) and p["share_with"]["image"] == pytest.approx(1 / 7)
    assert p["share_with"]["code_block"] == pytest.approx(1 / 7) and p["share_with"]["heading"] == 1.0
    assert p["duplicate_titles_share"] == pytest.approx(4 / 7)  # "Refunds" x2, "Leave" x2
    assert set(p["sample_titles"]) == {"billing", "people"}


def test_sample_covers_every_folder_file_type_and_length_band(corpus):
    bands = fieldnotes.length_bands(corpus)
    sample = fieldnotes.stratified_sample(corpus, seed=0)
    rels = {s["path"] for s in sample}
    assert {r.rsplit("/", 1)[0] for r in rels} >= {"billing/invoices", "billing/refunds", "people"}
    assert {r.rsplit(".", 1)[1] for r in rels} == {"md", "html"}
    assert {bands[r] for r in rels} == set(bands.values())
    assert sample == fieldnotes.stratified_sample(corpus, seed=0)


CORPUS_SPECIFIC = re.compile(r"front ?matter|yaml|glossar|catalog|collection|two-hop|codename|custodian|"
                             r"enterprise|department|incident|article|wix|entlore|kb_|bold label|"
                             r"never dump|compact", re.I)


def test_e7_skill_contains_nothing_corpus_specific():
    skill = (system.SKILLS / "E7.md").read_text()
    assert not CORPUS_SPECIFIC.findall(skill)
    assert "field notes" in skill.lower() and "INSUFFICIENT_EVIDENCE" in skill and "doc_id#pN" in skill


@pytest.fixture
def notes(tmp_path):
    d = tmp_path / "notes"
    d.mkdir()
    (d / "field_notes.md").write_text("# Field notes\nRead whole documents once found.")
    (d / "self_test_questions.jsonl").write_text('{"question": "q?", "answer": "a", "doc_id": "kb_doc_a"}\n')
    return d


@pytest.fixture
def e7(setup, notes):
    cfg, sandboxes = setup
    cfg["agent_exec"]["field_notes"] = {"path": str(notes), "sha256": fieldnotes.dir_sha256(notes)}
    return cfg, sandboxes


ANSWER = '{"answer": "PostgreSQL", "citations": ["knowledge_base/kb_doc_a.md#p1"]}'


def test_e7_mounts_the_frozen_notes_and_inlines_them(e7, notes, monkeypatch):
    cfg, _ = e7
    mounts = []
    monkeypatch.setattr(system, "DockerSandbox", lambda c, g, **kw: mounts.append(g) or FakeSandbox())
    fake = ScriptedBedrock([final(ANSWER)])
    rec = system.answer(Q, "E7", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert rec.rung == "E7" and mounts == [notes]
    prompt = fake.calls[0]["system"][0]["text"]
    assert "Read whole documents once found." in prompt and "Corpus Overview Guide" not in prompt
    assert json.load(open(rec.trace_path))["notes_sha256"] == fieldnotes.dir_sha256(notes)


def test_e7_nonotes_mounts_nothing(e7, monkeypatch):
    cfg, _ = e7
    mounts = []
    monkeypatch.setattr(system, "DockerSandbox", lambda c, g, **kw: mounts.append(g) or FakeSandbox())
    fake = ScriptedBedrock([final(ANSWER)])
    system.answer(Q, "E7-nonotes", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert mounts == [None] and "# Field Notes\n" not in fake.calls[0]["system"][0]["text"]


def test_e7_refuses_notes_changed_after_they_were_frozen(e7, notes):
    cfg, _ = e7
    (notes / "field_notes.md").write_text("edited")
    with pytest.raises(ValueError, match="frozen"):
        system.answer(Q, "E7", cfg, LLM(cfg, client=ScriptedBedrock([final(ANSWER)])), Ledger(cfg))


def test_generate_explores_self_tests_then_revises(setup, mini_corpus, tmp_path, monkeypatch):
    cfg, _ = setup
    mounted = []
    fake_box = lambda c, g, **kw: mounted.append(sorted(p.name for p in g.iterdir()) if g else None) or FakeSandbox()
    monkeypatch.setattr(system, "DockerSandbox", fake_box)
    monkeypatch.setattr(fieldnotes, "DockerSandbox", fake_box)
    explored = {"notes": "# Field notes\nDraft.", "self_test": [
        {"question": "Which database?", "answer": "PostgreSQL", "doc_id": "kb_doc_a"},
        {"question": "Who responded?", "answer": "Cy", "doc_id": "kb_doc_c"}]}
    fake = ScriptedBedrock([
        tool('{"command": "cat /guides/profile.json"}'),
        final(json.dumps(explored)),
        final(ANSWER),                                                       # self-test 1: found
        final('{"answer": "Bo", "citations": ["reports/rpt_b.md#p1"]}'),     # self-test 2: missed
        final("# Field notes\nRevised: read whole documents."),
    ])
    out = tmp_path / "run1"
    fieldnotes.generate(cfg, mini_corpus, out, LLM(cfg, client=fake), cfg["models"]["answer"], n_questions=2)
    assert mounted[0] == ["profile.json", "sample.txt"]                    # explorer sees profile + sample
    assert mounted[1] == mounted[2] == ["field_notes.md"]                  # self-test runs on the draft
    text = (out / "field_notes.md").read_text()
    assert text.startswith("# Field notes\nRevised") and "/guides/self_test_questions.jsonl" in text
    assert [json.loads(l)["doc_id"] for l in open(out / "self_test_questions.jsonl")] == ["kb_doc_a", "kb_doc_c"]
    gen = json.load(open(out / "generation.json"))
    assert [t["found"] for t in gen["self_test"]] == [True, False]
    revise = fake.calls[-1]["messages"][0]["content"][0]["text"]
    assert "Draft." in revise and "found the source document: no" in revise


def test_compare_reports_how_much_runs_differ():
    a = "# N\n## How to search\nRead whole docs.\n## Pitfalls\nDuplicates."
    same = fieldnotes.compare([a, a, a])
    assert same["mean_line_similarity"] == 1.0
    diff = fieldnotes.compare([a, a.replace("whole docs", "matched paragraphs"), "# N\n## Other\nx"])
    assert diff["mean_line_similarity"] < 1.0 and len(diff["pairs"]) == 3
    assert diff["sections"]["How to search"]["present_in"] == 2
