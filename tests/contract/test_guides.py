"""Contract for the custodians' published domain guides (H5 'data as a product').

Layout under runs/guides/:
  corpus_guide.md
  <custodian>/guide.md       the custodian card: fixed sections, always in the investigator's prompt
  <custodian>/glossary.jsonl terms, acronyms, aliases with sourced definitions
  <custodian>/catalog.jsonl  one entry per document: structured fields + 1-2 sentence description
  manifest.json              how and when the guides were made, and from which corpus state
"""
import json

import pytest

from common.guides import CARD_SECTIONS, GuideError, load_guides, validate

CUSTODIANS = ["incidents", "knowledge_base", "reports"]
DOCS = {"incidents": {"kb_doc_c"}, "knowledge_base": {"kb_doc_a"}, "reports": {"rpt_b"}}


def card(extra=""):
    return "\n\n".join(f"## {s}\n\nText." for s in CARD_SECTIONS) + extra


def write_guides(root, glossary=None, catalog=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / "corpus_guide.md").write_text("# Corpus guide\n\nThree custodians.")
    (root / "manifest.json").write_text(json.dumps({"generated_at": "2026-12-16", "cost_usd": 0.1}))
    for c in CUSTODIANS:
        (root / c).mkdir(exist_ok=True)
        (root / c / "guide.md").write_text(card())
        (root / c / "glossary.jsonl").write_text("")
        (root / c / "catalog.jsonl").write_text("")
    kb = glossary if glossary is not None else [
        {"term": "Zeleneon", "aliases": ["ZLN"], "kind": "system",
         "definition": "Internal service backed by PostgreSQL, owned by Ann.",
         "status": "established", "sources": ["kb_doc_a#p0", "kb_doc_a#p1"]},
        {"term": "Blarg", "aliases": [], "kind": "term", "definition": "Meaning not established.",
         "status": "unknown", "sources": []},
    ]
    (root / "knowledge_base" / "glossary.jsonl").write_text("".join(json.dumps(e) + "\n" for e in kb))
    cat = catalog if catalog is not None else [
        {"doc_id": "rpt_b", "fields": {"authors": ["Bo"], "department": "Platform Ops Dept",
                                        "report_date": "2027-03-19"},
         "description": "Bo's weekly report: week 3 of the migration is done."}]
    (root / "reports" / "catalog.jsonl").write_text("".join(json.dumps(e) + "\n" for e in cat))
    return root


def test_load_exposes_corpus_guide_cards_glossary_and_catalog(tmp_path):
    g = load_guides(write_guides(tmp_path / "guides"), CUSTODIANS)
    assert g.corpus_guide.startswith("# Corpus guide")
    assert set(g.cards) == set(CUSTODIANS) and "## Domain overview" in g.cards["reports"]
    assert g.catalog["rpt_b"].custodian == "reports"
    assert g.catalog["rpt_b"].fields["department"] == "Platform Ops Dept"
    assert {e.term for e in g.glossary} == {"Zeleneon", "Blarg"}
    assert g.manifest["cost_usd"] == 0.1


def test_glossary_lookup_matches_terms_and_aliases_as_whole_words_case_insensitive(tmp_path):
    g = load_guides(write_guides(tmp_path / "guides"), CUSTODIANS)
    assert [e.term for e in g.glossary_for("What does zeleneon store?")] == ["Zeleneon"]
    assert [e.term for e in g.glossary_for("Is ZLN down?")] == ["Zeleneon"]
    assert g.glossary_for("Zeleneons and blargs") == []


def test_relationships_and_many_named_entities_are_allowed_in_definitions(tmp_path):
    rich = [{"term": "Volcano", "aliases": [], "kind": "platform",
             "definition": "Batch scheduler used by Platform Ops Dept, Equipment Engineering Dept, "
                           "AI Compute Platform Dept and Storage Dept for GPU jobs.",
             "status": "established", "sources": ["kb_doc_a#p0"]}]
    assert validate(write_guides(tmp_path / "guides", glossary=rich), CUSTODIANS, DOCS) == []


def test_definitions_must_be_sourced_unless_marked_unknown(tmp_path):
    bad = [{"term": "Zeleneon", "aliases": [], "kind": "system", "definition": "A service.",
            "status": "established", "sources": []},
           {"term": "Q", "aliases": [], "kind": "term", "definition": "x", "status": "probably",
            "sources": ["kb_doc_a#p0"]}]
    problems = validate(write_guides(tmp_path / "guides", glossary=bad), CUSTODIANS, DOCS)
    assert any("Zeleneon" in p and "source" in p for p in problems)
    assert any("probably" in p for p in problems)


def test_sources_and_catalog_entries_must_name_real_documents_of_that_custodian(tmp_path):
    glossary = [{"term": "Zeleneon", "aliases": [], "kind": "system", "definition": "A service.",
                 "status": "established", "sources": ["kb_doc_zz#p0", "not a pointer"]}]
    catalog = [{"doc_id": "kb_doc_a", "fields": {}, "description": "Wrong custodian."},
               {"doc_id": "rpt_b", "fields": {}, "description": ""}]
    problems = validate(write_guides(tmp_path / "guides", glossary=glossary, catalog=catalog),
                        CUSTODIANS, DOCS)
    assert any("kb_doc_zz" in p for p in problems)
    assert any("not a pointer" in p for p in problems)
    assert any("kb_doc_a" in p and "reports" in p for p in problems)
    assert any("rpt_b" in p and "description" in p for p in problems)


def test_cards_need_every_section_and_load_refuses_invalid_guides(tmp_path):
    root = write_guides(tmp_path / "guides")
    (root / "incidents" / "guide.md").write_text("## Domain overview\n\nOnly this.")
    problems = validate(root, CUSTODIANS, DOCS)
    assert any("incidents" in p and "Sample questions" in p for p in problems)
    with pytest.raises(GuideError):
        load_guides(root, CUSTODIANS, DOCS)


def test_a_card_section_left_empty_is_a_problem(tmp_path):
    root = write_guides(tmp_path / "guides")
    (root / "reports" / "guide.md").write_text(card().replace("## Consumption guide\n\nText.",
                                                               "## Consumption guide\n\n"))
    problems = validate(root, CUSTODIANS, DOCS)
    assert any("reports" in p and "Consumption guide" in p and "empty" in p for p in problems)
