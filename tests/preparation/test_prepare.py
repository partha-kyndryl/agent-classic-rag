import json
import time
from pathlib import Path

from common.guides import load_guides
from common.ledger import Ledger
from common.llm import LLM

from preparation.prepare import _run_batches, prepare

from .conftest import SmartFakeBedrock


def _llm(cfg, overrides=None):
    return LLM(cfg, client=SmartFakeBedrock(overrides))


def test_run_batches_preserves_order_and_merges_usage_despite_out_of_order_completion():
    def run_batch(label, delay, usage):
        time.sleep(delay)
        usage.calls += 1
        usage.input_tokens += 10
        return [label], [(label, "a reason")]

    batches = [("first", 0.06), ("second", 0.0), ("third", 0.03)]
    entries, skipped, usage = _run_batches(batches, run_batch, max_workers=3)

    assert entries == ["first", "second", "third"]
    assert skipped == [("first", "a reason"), ("second", "a reason"), ("third", "a reason")]
    assert usage.calls == 3
    assert usage.input_tokens == 30


def test_run_batches_runs_batches_concurrently_not_sequentially():
    def run_batch(label, usage):
        time.sleep(0.1)
        return [label], []

    batches = [("a",), ("b",), ("c",), ("d",)]
    start = time.monotonic()
    _run_batches(batches, run_batch, max_workers=4)
    assert time.monotonic() - start < 0.3  # sequential would take ~0.4s


def test_prepare_writes_guides_that_load_guides_accepts(cfg, tmp_path):
    out = tmp_path / "guides"
    ledger = Ledger(cfg)
    llm = _llm(cfg)

    manifest = prepare(cfg, llm, ledger, out=out)

    guides = load_guides(out, ["incidents", "knowledge_base", "reports"])
    assert guides.corpus_guide.strip()
    assert set(guides.cards) == {"incidents", "knowledge_base", "reports"}
    assert manifest["skipped"] == []
    assert set(manifest["corpus_fingerprint"]) == {
        "report_2027-02-05_Amber-Irwin_aaaaaaa1", "report_2027-02-12_Bo-Smith_bbbbbbb2",
        "kb_doc_cccccc3", "gitlab_ddddddd4", "kb_doc_eeeeeee5", "kb_doc_fffffff6"}
    assert set(manifest["stages"]) == {"profile", "survey", "glossary", "catalog", "corpus_guide"}


def test_profile_json_is_written_with_frontmatter_and_filename_pattern_data(cfg, tmp_path):
    out = tmp_path / "guides"
    prepare(cfg, _llm(cfg), Ledger(cfg), out=out)

    reports_profile = json.loads((out / "reports" / "profile.json").read_text())
    assert reports_profile["doc_count"] == 2
    assert reports_profile["frontmatter_fields"]["department"]["coverage"] == 2
    assert set(reports_profile["frontmatter_fields"]["department"]["values"]) == \
        {"Platform Ops Dept", "Model Apps Group"}
    assert any(p.startswith("report_#-#-#_") for p in reports_profile["filename_patterns"])


def test_catalog_fields_are_mechanical_per_custodian(cfg, tmp_path):
    out = tmp_path / "guides"
    prepare(cfg, _llm(cfg), Ledger(cfg), out=out)

    reports_catalog = {e["doc_id"]: e for e in
                       (json.loads(l) for l in (out / "reports" / "catalog.jsonl").read_text().splitlines())}
    assert reports_catalog["report_2027-02-05_Amber-Irwin_aaaaaaa1"]["fields"]["department"] == \
        "Platform Ops Dept"

    incidents_catalog = {e["doc_id"]: e for e in
                         (json.loads(l) for l in (out / "incidents" / "catalog.jsonl").read_text().splitlines())}
    assert incidents_catalog["kb_doc_eeeeeee5"]["fields"]["Reporter"] == "Noah Walsh"

    kb_catalog = {e["doc_id"]: e for e in
                 (json.loads(l) for l in (out / "knowledge_base" / "catalog.jsonl").read_text().splitlines())}
    assert kb_catalog["gitlab_ddddddd4"]["fields"]["type"] == "gitlab"
    assert kb_catalog["kb_doc_cccccc3"]["fields"]["type"] == "kb_doc"


def test_prepare_never_reads_question_or_gold_paths(cfg, tmp_path):
    # cfg's paths.questions / paths.entlore already point at nonexistent files (see conftest).
    out = tmp_path / "guides"
    manifest = prepare(cfg, _llm(cfg), Ledger(cfg), out=out)
    assert manifest["skipped"] == []  # ran to completion without touching those paths


def test_dry_run_makes_zero_llm_calls_and_reports_counts(cfg, tmp_path):
    fake = SmartFakeBedrock()
    llm = LLM(cfg, client=fake)

    report = prepare(cfg, llm, Ledger(cfg), out=tmp_path / "guides", dry_run=True)

    assert fake.calls == []
    assert not (tmp_path / "guides").exists()
    assert report["profile"]["calls"] == 0
    for stage in ("survey", "glossary", "catalog", "corpus_guide"):
        assert report[stage]["calls"] >= 1
        assert report[stage]["estimated_input_tokens"] >= 0
        assert report[stage]["estimated_cost_usd"] >= 0


def test_bad_llm_output_is_skipped_and_recorded_without_raising(cfg, tmp_path):
    out = tmp_path / "guides"

    def always_garbage(_user_text):
        return "not json at all"

    manifest = prepare(cfg, _llm(cfg, overrides={"glossary": always_garbage}), Ledger(cfg), out=out)

    assert manifest["skipped"]
    assert all(s["stage"] == "glossary" for s in manifest["skipped"])
    # still produced a loadable guide set despite the skipped glossary terms
    load_guides(out, ["incidents", "knowledge_base", "reports"])


def test_rare_term_named_by_the_survey_gets_a_glossary_entry(cfg, tmp_path):
    out = tmp_path / "guides"
    cfg["guides"]["glossary_terms"] = 0       # exclude frequency-ranked candidates
    cfg["guides"]["low_cardinality_max"] = 0  # exclude frontmatter-value candidates

    def survey_names_rareword(user_text):
        if "Custodian: knowledge_base" not in user_text:
            return None
        from common.guides import CARD_SECTIONS
        return json.dumps({"sections": {s: "Text." for s in CARD_SECTIONS},
                           "significant_terms": ["RareWord"]})

    prepare(cfg, _llm(cfg, overrides={"survey": survey_names_rareword}), Ledger(cfg), out=out)

    terms = {json.loads(l)["term"] for l in (out / "knowledge_base" / "glossary.jsonl")
            .read_text().splitlines()}
    assert "RareWord" in terms


def test_ledger_logs_one_row_per_stage(cfg, tmp_path):
    ledger = Ledger(cfg)
    prepare(cfg, _llm(cfg), ledger, out=tmp_path / "guides")

    rows = [json.loads(l) for l in Path(cfg["paths"]["ops_ledger"]).read_text().splitlines()]
    operations = [r["operation"] for r in rows]
    assert operations == ["profile", "survey", "glossary", "catalog", "corpus_guide"]
    assert all(r["system"] == "holyfield" and r["component"] == "guides" for r in rows)
    assert all(r["notes"] == "shared with tyson" for r in rows)


def test_every_preparation_call_gets_the_configured_output_limit_and_stages_record_wall_time(
        cfg, tmp_path):
    # gpt-oss spends output tokens on reasoning; the default 2048 truncated the JSON.
    cfg["guides"]["max_output_tokens"] = 12345
    fake = SmartFakeBedrock()

    manifest = prepare(cfg, LLM(cfg, client=fake), Ledger(cfg), out=tmp_path / "guides")

    assert fake.calls and {c["inferenceConfig"]["maxTokens"] for c in fake.calls} == {12345}
    for stage in ("survey", "glossary", "catalog", "corpus_guide"):
        assert manifest["stages"][stage]["wall_s"] > 0, stage


def test_infrastructure_errors_stop_preparation_instead_of_publishing_empty_guides(cfg, tmp_path):
    import pytest
    from botocore.exceptions import TokenRetrievalError

    class Expired:
        def converse(self, **kw):
            raise TokenRetrievalError(provider="sso", error_msg="Token has expired")

    with pytest.raises(TokenRetrievalError):
        prepare(cfg, LLM(cfg, client=Expired()), Ledger(cfg), out=tmp_path / "guides")
    assert not (tmp_path / "guides" / "corpus_guide.md").exists()
