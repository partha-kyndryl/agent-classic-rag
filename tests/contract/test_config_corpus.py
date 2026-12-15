from pathlib import Path

from common.config import load_config
from common.corpus import Corpus, ensure_work_corpus, paragraphs

from .conftest import ROOT, needs_data


def test_config_models_are_all_allowed_and_priced():
    c = load_config()
    for key in ("answer", "rerank", "judge", "embed"):
        assert c["models"][key] in c["allowed_models"]
        assert c["models"][key] in c["pricing_per_mtok"]
    assert c["aws"]["region"] == "us-west-2"


def test_corpus_scans_folders_and_maps_custodians(mini_corpus):
    corpus = Corpus(mini_corpus)
    by_id = {d.id: d for d in corpus.docs}
    assert set(by_id) == {"kb_doc_a", "rpt_b", "kb_doc_c"}
    assert by_id["kb_doc_c"].custodian == "incidents"  # folder faults -> incidents
    assert by_id["rpt_b"].custodian == "reports"
    assert corpus.custodian_of("kb_doc_a") == "knowledge_base"
    assert corpus.read("kb_doc_a").startswith("## Zeleneon")
    assert Path(by_id["kb_doc_a"].path).is_relative_to(mini_corpus)


def test_paragraphs_match_gold_pointer_convention():
    # doc_id#pN = N-th blank-line-separated paragraph, 0-indexed, empties dropped
    assert paragraphs("## Zeleneon\n\nUses PostgreSQL.\n\n\nOwner: Ann") == [
        "## Zeleneon", "Uses PostgreSQL.", "Owner: Ann"]
    assert paragraphs("a\n  \nb") == ["a", "b"]


def test_work_corpus_is_a_copy_and_not_overwritten(cfg, mini_corpus):
    cfg["paths"]["source_corpus"] = str(mini_corpus)
    work = ensure_work_corpus(cfg)
    assert (work / "knowledge_base/kb_doc_a.md").read_text().startswith("## Zeleneon")
    (work / "knowledge_base/kb_doc_a.md").write_text("changed")
    ensure_work_corpus(cfg)  # second call must not reset a mutated copy
    assert (work / "knowledge_base/kb_doc_a.md").read_text() == "changed"
    assert (mini_corpus / "knowledge_base/kb_doc_a.md").read_text().startswith("## Zeleneon")


@needs_data
def test_real_corpus_counts_and_no_gold_inside():
    corpus = Corpus(ROOT / "data/entlore/corpus")
    counts = {}
    for d in corpus.docs:
        counts[d.custodian] = counts.get(d.custodian, 0) + 1
    assert counts == {"knowledge_base": 794, "reports": 1194, "incidents": 353}
    names = {p.name for p in (ROOT / "data/entlore/corpus").rglob("*")}
    assert not names & {"golden_packets.jsonl", "questions.json", "smoke.json"}
