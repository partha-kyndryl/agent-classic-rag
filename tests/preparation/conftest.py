import copy
import json
import re

import pytest

from common.config import load_config
from common.guides import CARD_SECTIONS

REPORT_AMBER = """---
document_type: "report"
report_date: "2027-02-05"
authors:
  - "Amber Irwin"
department: "Platform Ops Dept"
---
## This week's work

Work on Zeleneon integration continues. Zeleneon Internal Network (ZIN) was reconfigured.

## Next week's plan

Continue ZIN rollout.
"""

REPORT_BO = """---
document_type: "report"
report_date: "2027-02-12"
authors:
  - "Bo Smith"
department: "Model Apps Group"
---
## This week's work

Finished the PostgreSQL migration for Zeleneon.

## Next week's plan

None.
"""

KB_ZELENEON = """## Repository Overview

Zeleneon uses PostgreSQL as its backing store. See [[entities/zeleneon-repo]] for details.

## Conventions

Standard CamelCase naming is used, e.g. ArgoWorkflow.
"""

KB_GITLAB = """## Repository Overview

This repo hosts the ArgoWorkflow controller.

## Domain

No business logic documented here.
"""

INCIDENT_ONE = """## Incident Description

- **Time:** 2026-11-18
- **Reporter:** Noah Walsh
- **System:** Zeleneon
- **Symptom:** Zeleneon outage affecting ArgoWorkflow.

## Analysis

- **Root cause:** PostgreSQL connection pool exhaustion.

## Handling

- **Handlers:** Noah Walsh, Amber Irwin
"""

INCIDENT_TWO = """## Incident Description

- **Time:** 2026-11-19
- **Reporter:** Bo Smith
- **System:** Zeleneon
- **Symptom:** ArgoWorkflow crash loop.

## Analysis

- **Root cause:** TBD

## Handling

- **Handlers:** Bo Smith
"""

MINI_FILES = {
    "reports/report_2027-02-05_Amber-Irwin_aaaaaaa1.md": REPORT_AMBER,
    "reports/report_2027-02-12_Bo-Smith_bbbbbbb2.md": REPORT_BO,
    "knowledge_base/kb_doc_cccccc3.md": KB_ZELENEON,
    "knowledge_base/gitlab_ddddddd4.md": KB_GITLAB,
    "faults/kb_doc_eeeeeee5.md": INCIDENT_ONE,
    "faults/kb_doc_fffffff6.md": INCIDENT_TWO,
}


@pytest.fixture
def mini_corpus(tmp_path):
    root = tmp_path / "corpus"
    for relpath, text in MINI_FILES.items():
        path = root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


@pytest.fixture
def cfg(tmp_path, mini_corpus):
    c = load_config()
    c["paths"]["runs"] = str(tmp_path / "runs")
    c["paths"]["work_corpus"] = str(tmp_path / "runs/corpus")
    c["paths"]["ops_ledger"] = str(tmp_path / "runs/ops_ledger.jsonl")
    c["budget"]["spend_log"] = str(tmp_path / "runs/spend.jsonl")
    c["paths"]["source_corpus"] = str(mini_corpus)
    # Question-blind: point these at files that don't exist; prepare must never touch them.
    c["paths"]["questions"] = str(tmp_path / "does_not_exist" / "questions.json")
    c["paths"]["entlore"] = str(tmp_path / "does_not_exist" / "entlore")
    return c


def resp_text(text, in_tok=20, out_tok=10):
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "usage": {"inputTokens": in_tok, "outputTokens": out_tok},
        "stopReason": "end_turn",
    }


class ScriptedBedrock:
    """Stands in for boto3 bedrock-runtime, returning a scripted sequence of responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def converse(self, **kw):
        self.calls.append(copy.deepcopy(kw))
        return self.responses.pop(0)


_POINTER_RE = re.compile(r"\[([\w.\-]+#p\d+)\]")
_DOC_HEADER_RE = re.compile(r"^### (.+)$", re.MULTILINE)
_TRIAGE_LINE_RE = re.compile(r"^- (.+?) \(docs: \d+\)", re.MULTILINE)


def _classify_stage(system_text):
    if "Domain overview" in system_text:
        return "survey"
    if '"descriptions"' in system_text:
        return "catalog"
    if '"entries"' in system_text:
        return "glossary"
    if '"selected"' in system_text:
        return "triage"
    return "corpus_guide"


def _default_response(stage, user_text):
    if stage == "survey":
        return json.dumps({"sections": {s: "Text." for s in CARD_SECTIONS}, "significant_terms": []})
    if stage == "glossary":
        entries = []
        for block in user_text.split("\n\n"):
            lines = block.splitlines()
            if not lines or not lines[0].startswith("Term: "):
                continue
            term = lines[0][len("Term: "):].strip()
            pointers = _POINTER_RE.findall(block)
            entries.append({
                "term": term, "definition": f"Definition of {term}.", "kind": "term",
                "aliases": [], "status": "established" if pointers else "unknown",
                "sources": pointers[:1],
            })
        return json.dumps({"entries": entries})
    if stage == "triage":  # select every term offered: one "- term (docs: N): context" per line
        return json.dumps({"selected": _TRIAGE_LINE_RE.findall(user_text)})
    if stage == "catalog":
        descriptions = {doc_id: f"Description of {doc_id}." for doc_id in _DOC_HEADER_RE.findall(user_text)}
        return json.dumps({"descriptions": descriptions})
    return "# Corpus guide\n\nThree custodians, cross-referenced."


class SmartFakeBedrock:
    """Stands in for boto3 bedrock-runtime. Classifies each call by its system prompt (survey /
    triage / glossary / catalog / corpus_guide) and, unless a test supplies an override for that
    stage, answers from the content of the user prompt it was actually given - so tests don't need
    to predict exact candidate or batch counts."""

    def __init__(self, overrides=None):
        self.calls = []
        self.overrides = overrides or {}

    def converse(self, **kw):
        self.calls.append(copy.deepcopy(kw))
        system_text = (kw.get("system") or [{}])[0].get("text", "")
        user_text = kw["messages"][0]["content"][0]["text"]
        stage = _classify_stage(system_text)
        override = self.overrides.get(stage)
        text = override(user_text) if override is not None else None
        if text is None:
            text = _default_response(stage, user_text)
        return resp_text(text)
