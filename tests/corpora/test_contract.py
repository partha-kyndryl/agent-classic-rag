"""Contract for running the experiment on a second dataset (WixQA) next to EntLORE.

A dataset profile (config/datasets/<name>.yaml), chosen with HOLYFIELD_DATASET, overlays the base
config: its custodians replace the base ones, every other section is merged one level deep. The
WixQA schema pins the corpus layout, question and gold-packet records and the day-2 manifest that
the ingest, taxonomy and facts tasks produce and the runner, scorer and day-2 runner consume.
"""
import json

import pytest

from common.config import load_config
from common.corpus import Corpus
from common.questions import load_questions
from corpora.wixqa import schema


def test_no_profile_keeps_the_entlore_config(monkeypatch):
    monkeypatch.delenv("HOLYFIELD_DATASET", raising=False)
    cfg = load_config()
    assert cfg["paths"]["source_corpus"] == "data/entlore/corpus"
    assert set(cfg["custodians"]) == {"knowledge_base", "reports", "faults"}


def test_wixqa_profile_replaces_custodians_and_merges_sections(monkeypatch):
    monkeypatch.delenv("HOLYFIELD_DATASET", raising=False)
    base = load_config()
    monkeypatch.setenv("HOLYFIELD_DATASET", "wixqa")
    cfg = load_config()
    assert set(cfg["custodians"]) == set(schema.DOMAINS)
    assert cfg["paths"]["source_corpus"] == "data/wixqa/corpus"
    assert cfg["paths"]["runs"] == "runs/wixqa" and cfg["agent_exec"]["guides"] == "runs/wixqa/guides"
    assert cfg["agent_exec"]["sandbox"]["image"] == base["agent_exec"]["sandbox"]["image"]
    assert cfg["budget"]["spend_log"] == "runs/spend.jsonl"  # one spend ledger for every dataset


def test_unknown_profile_is_refused(monkeypatch):
    monkeypatch.setenv("HOLYFIELD_DATASET", "nope")
    with pytest.raises(FileNotFoundError):
        load_config()


def _doc(root, domain, sub, slug, body="Body paragraph."):
    path = root / schema.doc_relpath(domain, sub, slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.render_doc(title=f"T {slug}", url=f"https://x/{slug}", article_type="article",
                                      wix_id=f"sha-{slug}", body=body))
    return path


def test_layout_is_domain_subdomain_and_the_corpus_reads_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HOLYFIELD_DATASET", "wixqa")
    d = next(iter(schema.DOMAINS))
    _doc(tmp_path, d, "wix_stores", "adding-products")
    assert schema.doc_relpath(d, "wix_stores", "adding-products") == f"{d}/wix_stores/adding-products.md"
    corpus = Corpus(tmp_path)
    assert [doc.id for doc in corpus.docs] == ["adding-products"] and corpus.custodian_of("adding-products") == d
    assert schema.validate_layout(tmp_path) == []


def test_layout_validation_names_misplaced_files(tmp_path):
    (tmp_path / "not_a_domain" / "x").mkdir(parents=True)
    (tmp_path / "not_a_domain" / "x" / "a.md").write_text("no front matter")
    (tmp_path / next(iter(schema.DOMAINS))).mkdir()
    (tmp_path / next(iter(schema.DOMAINS)) / "flat.md").write_text("too shallow")
    problems = schema.validate_layout(tmp_path)
    assert any("not_a_domain" in p for p in problems) and any("flat.md" in p for p in problems)


def test_front_matter_round_trips():
    text = schema.render_doc(title="Wix Stores: Adding Products", url="https://u", article_type="feature_request",
                             wix_id="abc", body="First.\n\nSecond.")
    meta, body = schema.parse_doc(text)
    assert meta == {"title": "Wix Stores: Adding Products", "url": "https://u",
                    "article_type": "feature_request", "wix_id": "abc"}
    assert body == "# Wix Stores: Adding Products\n\nFirst.\n\nSecond."


def test_question_and_packet_records_load_in_the_runner_and_scorer(tmp_path, monkeypatch):
    q = schema.question_record("wix-e-001", "How do I add products?", n_articles=2, partition="day2_add")
    assert q == {"id": "wix-e-001", "question": "How do I add products?", "tier": "2doc",
                 "bucket": "day2_add", "split": "test"}
    p = schema.packet("wix-e-001", "How do I add products?", "Go to Products and click +.",
                      ["Products are added from the Products page", "Click the + button"],
                      ["adding-products", "store-basics"])
    assert p["answer_status"] == "answerable" and p["scoring_mode"] == "fact_match"
    assert [f["fact_id"] for f in p["required_facts"]] == ["wix-e-001:f0", "wix-e-001:f1"]
    assert p["required_facts"][0]["required_evidence"] == ["adding-products", "store-basics"]
    assert schema.validate_packet(p) == []
    cfg = load_config()
    path = tmp_path / "q.json"
    path.write_text(json.dumps([q]))
    assert load_questions(cfg, path=path)[0].bucket == "day2_add"


def test_partitions_and_day2_manifest():
    assert schema.PARTITIONS == ("stable", "day2_add", "day2_delete")
    assert schema.PARTITION_SHARE == {"stable": 0.85, "day2_add": 0.10, "day2_delete": 0.05}
    m = [{"op": "add", "path": "commerce/wix_stores/a.md"}, {"op": "delete", "path": "commerce/wix_stores/b.md"}]
    assert schema.validate_manifest(m) == []
    assert schema.validate_manifest([{"op": "modify", "path": "a.md"}])
