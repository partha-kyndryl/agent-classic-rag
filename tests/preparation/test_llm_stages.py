import json
from pathlib import Path

from common.corpus import Doc
from common.guides import CARD_SECTIONS
from common.llm import LLM

from preparation.llm_stages import (
    Usage, _extract_json, run_catalog_batch, run_corpus_guide, run_glossary_batch, run_survey,
    run_triage_batch,
)

from .conftest import ScriptedBedrock, resp_text


def doc(doc_id, custodian):
    return Doc(id=doc_id, path=Path(f"/corpus/{custodian}/{doc_id}.md"), custodian=custodian)


def test_extract_json_skips_reasoning_text_written_before_the_json():
    text = ("Let me think about this step by step. The custodian seems to be a knowledge base.\n"
            + json.dumps({"sections": {"Domain overview": "Text."}}))
    assert _extract_json(text, "sections") == {"sections": {"Domain overview": "Text."}}


def test_extract_json_picks_the_last_object_that_has_the_expected_key():
    first = json.dumps({"other": "ignored"})
    second = json.dumps({"sections": {"Domain overview": "First."}})
    third = json.dumps({"sections": {"Domain overview": "Second."}})
    text = f"reasoning... {first}\nmore reasoning {second}\nfinal answer {third}"
    assert _extract_json(text, "sections") == {"sections": {"Domain overview": "Second."}}


def test_extract_json_returns_none_when_no_object_has_the_expected_key():
    assert _extract_json(json.dumps({"other": "x"}), "sections") is None


def test_run_survey_builds_a_card_with_every_section_from_good_json(cfg):
    good = json.dumps({
        "sections": {s: f"About {s.lower()}." for s in CARD_SECTIONS},
        "significant_terms": ["Zeleneon", "ZIN"],
    })
    llm = LLM(cfg, client=ScriptedBedrock([resp_text(good)]))
    profile = {"doc_count": 1, "filename_patterns": {}, "frontmatter_fields": {},
              "headings": {}, "bold_labels": {}, "wikilink_count": 0}
    sample = [doc("a", "knowledge_base")]
    texts = {"a": "## Heading\n\nSome text."}

    card, terms, ok = run_survey("knowledge_base", profile, sample, texts, llm, cfg, Usage())

    assert ok is True
    assert terms == ["Zeleneon", "ZIN"]
    for section in CARD_SECTIONS:
        assert f"## {section}" in card


def test_run_survey_parses_json_preceded_by_reasoning_text(cfg):
    good = json.dumps({"sections": {s: f"About {s.lower()}." for s in CARD_SECTIONS},
                       "significant_terms": ["Zeleneon"]})
    reasoning_then_json = "I'll inspect the samples first, then write the card.\n" + good
    llm = LLM(cfg, client=ScriptedBedrock([resp_text(reasoning_then_json)]))
    profile = {"doc_count": 1, "filename_patterns": {}, "frontmatter_fields": {},
              "headings": {}, "bold_labels": {}, "wikilink_count": 0}

    card, terms, ok = run_survey("knowledge_base", profile, [], {}, llm, cfg, Usage())

    assert ok is True
    assert terms == ["Zeleneon"]


def test_run_survey_falls_back_to_empty_sections_without_raising_on_garbage(cfg):
    llm = LLM(cfg, client=ScriptedBedrock([resp_text("not json"), resp_text("still not json")]))
    profile = {"doc_count": 0, "filename_patterns": {}, "frontmatter_fields": {},
              "headings": {}, "bold_labels": {}, "wikilink_count": 0}

    card, terms, ok = run_survey("knowledge_base", profile, [], {}, llm, cfg, Usage())

    assert ok is False
    assert terms == []
    for section in CARD_SECTIONS:
        assert f"## {section}" in card  # every heading present even though empty


def test_run_glossary_batch_drops_sources_not_among_those_sent(cfg):
    response = json.dumps({"entries": [
        {"term": "Zeleneon", "definition": "A service.", "kind": "system", "aliases": [],
         "status": "established", "sources": ["kb_doc_a#p0", "kb_doc_zz#p9", "not a pointer"]},
    ]})
    llm = LLM(cfg, client=ScriptedBedrock([resp_text(response)]))
    snippets = {"Zeleneon": [("kb_doc_a", 0, "Zeleneon uses PostgreSQL.")]}

    entries, skipped = run_glossary_batch("knowledge_base", ["Zeleneon"], snippets, llm, Usage())

    assert skipped == []
    assert entries == [{"term": "Zeleneon", "aliases": [], "kind": "system",
                        "definition": "A service.", "status": "established",
                        "sources": ["kb_doc_a#p0"]}]


def test_run_glossary_batch_marks_unknown_when_no_pointers_survive(cfg):
    response = json.dumps({"entries": [
        {"term": "Blarg", "definition": "Meaning assumed.", "kind": "term", "aliases": [],
         "status": "established", "sources": ["bogus#p0"]},
    ]})
    llm = LLM(cfg, client=ScriptedBedrock([resp_text(response)]))
    snippets = {"Blarg": []}

    entries, skipped = run_glossary_batch("knowledge_base", ["Blarg"], snippets, llm, Usage())

    assert skipped == []
    assert entries[0]["status"] == "unknown"
    assert entries[0]["sources"] == []


def test_run_glossary_batch_retries_once_then_skips_all_terms_on_persistent_garbage(cfg):
    llm = LLM(cfg, client=ScriptedBedrock([resp_text("garbage"), resp_text("still garbage")]))
    snippets = {"A": [], "B": []}

    entries, skipped = run_glossary_batch("knowledge_base", ["A", "B"], snippets, llm, Usage())

    assert entries == []
    assert {t for t, _ in skipped} == {"A", "B"}


def test_run_glossary_batch_skips_a_term_missing_from_the_response(cfg):
    response = json.dumps({"entries": [
        {"term": "A", "definition": "d", "kind": "term", "aliases": [], "status": "unknown",
         "sources": []},
    ]})
    llm = LLM(cfg, client=ScriptedBedrock([resp_text(response)]))
    snippets = {"A": [], "B": []}

    entries, skipped = run_glossary_batch("knowledge_base", ["A", "B"], snippets, llm, Usage())

    assert [e["term"] for e in entries] == ["A"]
    assert skipped == [("B", "missing from glossary response")]


def test_run_catalog_batch_builds_mechanical_fields_and_description(cfg):
    response = json.dumps({"descriptions": {"rpt_b": "Bo's weekly report."}})
    llm = LLM(cfg, client=ScriptedBedrock([resp_text(response)]))
    text = "---\nauthors:\n  - Bo\ndepartment: Ops\n---\n\nWeek 3 done."
    entries, skipped = run_catalog_batch("reports", [doc("rpt_b", "reports")], {"rpt_b": text},
                                         llm, cfg, Usage())
    assert skipped == []
    assert entries == [{"doc_id": "rpt_b", "fields": {"authors": ["Bo"], "department": "Ops"},
                        "description": "Bo's weekly report."}]


def test_run_catalog_batch_skips_doc_with_missing_or_empty_description(cfg):
    response = json.dumps({"descriptions": {"a": "", "b": "Fine."}})
    llm = LLM(cfg, client=ScriptedBedrock([resp_text(response)]))
    docs = [doc("a", "knowledge_base"), doc("b", "knowledge_base")]
    texts = {"a": "## H\n\ntext", "b": "## H\n\ntext"}

    entries, skipped = run_catalog_batch("knowledge_base", docs, texts, llm, cfg, Usage())

    assert [e["doc_id"] for e in entries] == ["b"]
    assert skipped == [("a", "missing or empty description")]


def test_run_catalog_batch_skips_entire_batch_on_persistent_garbage(cfg):
    llm = LLM(cfg, client=ScriptedBedrock([resp_text("garbage"), resp_text("still garbage")]))
    docs = [doc("a", "knowledge_base")]
    entries, skipped = run_catalog_batch("knowledge_base", docs, {"a": "text"}, llm, cfg, Usage())
    assert entries == []
    assert skipped == [("a", "unparseable catalog batch output")]


def test_run_corpus_guide_returns_model_text_when_available(cfg):
    llm = LLM(cfg, client=ScriptedBedrock([resp_text("# Corpus guide\n\nGood text.")]))
    text, ok = run_corpus_guide({"reports": "## Domain overview\n\nText."}, llm, Usage())
    assert ok is True
    assert text == "# Corpus guide\n\nGood text."


def test_run_corpus_guide_falls_back_without_raising_when_model_returns_nothing_usable(cfg):
    llm = LLM(cfg, client=ScriptedBedrock([resp_text(""), resp_text("   ")]))
    text, ok = run_corpus_guide({"reports": "## Domain overview\n\nText."}, llm, Usage())
    assert ok is False
    assert text.strip()


def test_run_triage_batch_keeps_the_terms_the_model_selects_in_their_original_spelling(cfg):
    response = json.dumps({"selected": ["QUARVEX", "Platform Ops Dept", "Invented"]})
    fake = ScriptedBedrock([resp_text("Reasoning first. " + response)])
    candidates = [("quarvex", 43, "the quarvex controller restarted"),
                  ("Platform Ops Dept", 120, "department: Platform Ops Dept"),
                  ("Walsh", 80, "Noah Walsh handled it")]

    selected, skipped = run_triage_batch("reports", candidates, LLM(cfg, client=fake), Usage())

    assert selected == ["quarvex", "Platform Ops Dept"]   # never a term that was not offered
    assert skipped == []
    prompt = fake.calls[0]["messages"][0]["content"][0]["text"]
    assert "the quarvex controller restarted" in prompt and "43" in prompt


def test_run_triage_batch_records_every_term_as_skipped_on_persistent_garbage(cfg):
    fake = ScriptedBedrock([resp_text("garbage"), resp_text("garbage")])
    selected, skipped = run_triage_batch("reports", [("quarvex", 3, "ctx")], LLM(cfg, client=fake),
                                         Usage())
    assert selected == []
    assert skipped == [("quarvex", "unparseable triage output")]
