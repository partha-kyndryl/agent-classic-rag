import json

import pytest

from common.guides import CARD_SECTIONS, load_guides
from common.ledger import Ledger
from common.llm import LLM
from agent_files import agent
from agent_files.mcp.custodian import get_metadata, search
from agent_files.system import SKILLS_DIR, _rung_params

from .conftest import ScriptedBedrock, resp_text, resp_tool_use
from .test_working_memory import FakeCoordinator


def make_guides(root):
    root.mkdir(parents=True)
    corpus = "# Full corpus guide\n" + " corpus detail" * 30
    (root / "corpus_guide.md").write_text(corpus)
    for custodian in ("incidents", "knowledge_base", "reports"):
        folder = root / custodian
        folder.mkdir()
        (folder / "guide.md").write_text("\n".join(f"## {s}\n\nFull {custodian} {s}." for s in CARD_SECTIONS))
        (folder / "glossary.jsonl").write_text("")
        (folder / "catalog.jsonl").write_text("")
    (root / "knowledge_base" / "glossary.jsonl").write_text(json.dumps({
        "term": "Zeleneon", "aliases": ["ZLN"], "kind": "system", "definition": "A service.",
        "status": "established", "sources": ["kb_doc_a#p0"]}) + "\n")
    return root


def test_h5_system_prompt_and_first_context_have_full_orientation(cfg, tmp_path):
    guides = load_guides(make_guides(tmp_path / "guides"), ["incidents", "knowledge_base", "reports"])
    fake_coord = FakeCoordinator(specs=[
        {"toolSpec": {"name": name, "description": "d", "inputSchema": {"json": {"type": "object"}}}}
        for name in ("list_custodians", "incidents__describe", "reports__search")])
    fake = ScriptedBedrock([resp_text('{"answer": "a", "citations": []}')])
    params, limits = _rung_params("H5.1a")
    result = agent.run("What is Zeleneon?", params, limits, LLM(cfg, client=fake), fake_coord,
                       SKILLS_DIR, Ledger(cfg), guides=guides)
    prompt = fake.calls[0]["system"][0]["text"]
    context = fake.calls[0]["messages"][0]["content"][0]["text"]
    assert guides.corpus_guide in prompt
    assert all(card in prompt for card in guides.cards.values())
    assert "list_custodians" not in [t["toolSpec"]["name"] for t in fake.calls[0]["toolConfig"]["tools"]]
    assert "__describe" not in str(fake.calls[0]["toolConfig"]["tools"])
    assert "load_skill" not in str(fake.calls[0]["toolConfig"]["tools"])
    assert "Zeleneon (aka ZLN) — system. A service. [established] (knowledge_base; src: kb_doc_a#p0)" in context
    assert any("briefing_chars" in t for t in result["trace"])


def test_glossary_lookup_persists_and_is_orientation(cfg, tmp_path):
    guides = load_guides(make_guides(tmp_path / "guides"), ["incidents", "knowledge_base", "reports"])
    fake = ScriptedBedrock([
        resp_tool_use("lookup_glossary", {"term": "ZLN"}, "t1"),
        resp_tool_use("lookup_glossary", {"term": "Zeleneon"}, "t2"),
        resp_tool_use("kb__search", {"pattern": "service"}, "t3"),
        resp_text('{"answer": "a", "citations": []}'),
    ])
    params, limits = _rung_params("H5.1a")
    params = dict(params, max_unproductive_rounds=2)
    result = agent.run("Unknown query", params, limits, LLM(cfg, client=fake), FakeCoordinator(),
                       SKILLS_DIR, Ledger(cfg), guides=guides)
    context = fake.calls[3]["messages"][0]["content"][0]["text"]
    assert "Glossary looked up:" in context and "Zeleneon (aka ZLN)" in context
    assert result["trace"][-1] == {"stop_reason": "answered"}


def test_catalog_search_matching_order_annotation_and_metadata(tmp_path):
    root = tmp_path / "reports"
    root.mkdir()
    (root / "body_match.md").write_text("contains Orion")
    (root / "catalog_match.md").write_text("nothing relevant")
    (root / "other.md").write_text("ordinary text")
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(json.dumps({"doc_id": "catalog_match", "description": "Orion launch report",
                                   "fields": {"department": "Platform Ops Dept", "authors": ["Bo"],
                                              "long": "x" * 81}}) + "\n")
    hits = search(root, "Orion", catalog_path=catalog)
    assert [h["doc_id"] for h in hits] == ["catalog_match", "body_match"]
    assert "Orion launch report" in hits[0]["snippet"]
    assert "department: Platform Ops Dept" in hits[0]["snippet"]
    assert "long:" not in hits[0]["snippet"]
    assert get_metadata(root, "catalog_match", catalog)["catalog"]["description"] == "Orion launch report"
    assert [h["doc_id"] for h in search(root, "Orion")] == ["body_match"]


def test_h5_rungs_and_missing_guides_fail_clearly(cfg, tmp_path):
    assert _rung_params("H5.1b")[0]["catalog"] is True
    with pytest.raises(ValueError, match="unknown rung"):
        _rung_params("H5.1c")
    guides_path = tmp_path / "missing"
    with pytest.raises(ValueError, match="corpus_guide.md"):
        load_guides(guides_path, ["incidents", "knowledge_base", "reports"])
