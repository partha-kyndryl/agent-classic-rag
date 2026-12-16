import json

from common.config import ROOT
from common.ledger import Ledger
from common.llm import LLM

from evaluation.freshness import Change
from preparation.prepare import prepare, update

from .conftest import SmartFakeBedrock


def _llm(cfg, overrides=None):
    return LLM(cfg, client=SmartFakeBedrock(overrides))


def _catalog(out, custodian):
    path = out / custodian / "catalog.jsonl"
    return {e["doc_id"]: e for e in (json.loads(l) for l in path.read_text().splitlines())}


def _glossary_terms(out, custodian):
    path = out / custodian / "glossary.jsonl"
    return {json.loads(l)["term"] for l in path.read_text().splitlines()}


def test_update_regenerates_and_removes_exactly_the_changed_catalog_entries(cfg, tmp_path):
    out = tmp_path / "guides"
    prepare(cfg, _llm(cfg), Ledger(cfg), out=out)
    work = ROOT / cfg["paths"]["work_corpus"]

    modified_path = "reports/report_2027-02-05_Amber-Irwin_aaaaaaa1.md"
    (work / modified_path).write_text(
        (work / modified_path).read_text().replace("Continue ZIN rollout.", "ZIN rollout is done."))
    added_path = "reports/report_2027-03-01_New-Person_abcdefab.md"
    (work / added_path).write_text(
        "---\ndepartment: Platform Ops Dept\n---\n\nNew report body.")
    deleted_path = "faults/kb_doc_fffffff6.md"
    (work / deleted_path).unlink()

    before = _catalog(out, "reports")
    changes = [Change("modify", modified_path), Change("add", added_path)]
    summary = update(changes, cfg, _llm(cfg), Ledger(cfg), out=out)

    after = _catalog(out, "reports")
    assert "report_2027-03-01_New-Person_abcdefab" in after
    assert set(after) - set(before) == {"report_2027-03-01_New-Person_abcdefab"}
    assert set(summary["catalog_regenerated"]) == {
        "report_2027-02-05_Amber-Irwin_aaaaaaa1", "report_2027-03-01_New-Person_abcdefab"}

    incidents_before = _catalog(out, "incidents")
    assert "kb_doc_fffffff6" in incidents_before
    summary2 = update([Change("delete", deleted_path)], cfg, _llm(cfg), Ledger(cfg), out=out)
    assert summary2["catalog_removed"] == ["kb_doc_fffffff6"]
    assert "kb_doc_fffffff6" not in _catalog(out, "incidents")


def test_update_flags_a_new_department_value_and_gives_it_a_glossary_entry(cfg, tmp_path):
    out = tmp_path / "guides"
    prepare(cfg, _llm(cfg), Ledger(cfg), out=out)
    work = ROOT / cfg["paths"]["work_corpus"]

    path = "reports/report_2027-02-05_Amber-Irwin_aaaaaaa1.md"
    (work / path).write_text(
        (work / path).read_text().replace("Platform Ops Dept", "New Department"))

    summary = update([Change("modify", path)], cfg, _llm(cfg), Ledger(cfg), out=out)

    assert any("New Department" in flag for flag in summary["flagged_drift"].get("reports", []))
    assert "New Department" in summary["glossary_added"]
    assert "New Department" in _glossary_terms(out, "reports")


def test_update_writes_a_ledger_row_per_action(cfg, tmp_path):
    out = tmp_path / "guides"
    prepare(cfg, _llm(cfg), Ledger(cfg), out=out)
    work = ROOT / cfg["paths"]["work_corpus"]
    path = "reports/report_2027-02-05_Amber-Irwin_aaaaaaa1.md"
    (work / path).write_text(
        (work / path).read_text().replace("Platform Ops Dept", "New Department"))

    from pathlib import Path as P
    ledger_path = P(cfg["paths"]["ops_ledger"])
    before = len(ledger_path.read_text().splitlines())

    update([Change("modify", path)], cfg, _llm(cfg), Ledger(cfg), out=out)

    rows = [json.loads(l) for l in ledger_path.read_text().splitlines()[before:]]
    operations = [r["operation"] for r in rows]
    assert "reprofile" in operations
    assert "update_catalog" in operations
    assert "update_glossary" in operations
    assert "update_card" in operations
    assert all(r["phase"] == "maintain" and r["trigger"] == "per_change" for r in rows)


def test_update_offers_new_terms_to_triage_and_defines_only_those_it_selects(cfg, tmp_path):
    out = tmp_path / "guides"
    prepare(cfg, _llm(cfg), Ledger(cfg), out=out)
    work = ROOT / cfg["paths"]["work_corpus"]
    paths = ["reports/report_2027-02-05_Amber-Irwin_aaaaaaa1.md",
             "reports/report_2027-02-12_Bo-Smith_bbbbbbb2.md"]
    for path in paths:
        (work / path).write_text((work / path).read_text() + "\nThe quarvex controller and the "
                                 "weekly cadence both changed.\n")

    def select_quarvex(text):
        return json.dumps({"selected": ["quarvex"]})

    summary = update([Change("modify", p) for p in paths], cfg,
                     _llm(cfg, overrides={"triage": select_quarvex}), Ledger(cfg), out=out)

    assert "quarvex" in summary["glossary_added"]
    assert "cadence" not in summary["glossary_added"]
    assert any("cadence" in flag for flag in summary["flagged_drift"]["reports"])
