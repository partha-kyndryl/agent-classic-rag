import json
from pathlib import Path

import pytest

from common.config import load_config

ROOT = Path(__file__).resolve().parents[2]
HAS_DATA = (ROOT / "data/entlore/golden_packets.jsonl").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="EntLORE not downloaded to data/entlore")


@pytest.fixture
def cfg(tmp_path):
    """Real config with runs/ and spend log redirected to tmp."""
    c = load_config()
    c["paths"]["runs"] = str(tmp_path / "runs")
    c["paths"]["work_corpus"] = str(tmp_path / "runs/corpus")
    c["paths"]["ops_ledger"] = str(tmp_path / "runs/ops_ledger.jsonl")
    c["budget"]["spend_log"] = str(tmp_path / "runs/spend.jsonl")
    return c


@pytest.fixture
def mini_corpus(tmp_path):
    root = tmp_path / "corpus"
    for genre, name, text in [
        ("knowledge_base", "kb_doc_a", "## Zeleneon\n\nUses PostgreSQL.\n\n\nOwner: Ann"),
        ("reports", "rpt_b", "---\nauthors: Bo\n---\n\nWeek 3 done."),
        ("faults", "kb_doc_c", "## Incident\n\n- Responders: Cy"),
    ]:
        (root / genre).mkdir(parents=True, exist_ok=True)
        (root / genre / f"{name}.md").write_text(text)
    return root


class FakeBedrock:
    """Stands in for boto3 bedrock-runtime. Records calls."""

    def __init__(self, text="ok", in_tok=1000, out_tok=100, fail=0):
        self.calls, self.text, self.in_tok, self.out_tok, self.fail = [], text, in_tok, out_tok, fail

    def converse(self, **kw):
        self.calls.append(kw)
        if self.fail:
            self.fail -= 1
            err = type("ThrottlingException", (Exception,), {})
            raise err("throttled")
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": self.text}]}},
            "usage": {"inputTokens": self.in_tok, "outputTokens": self.out_tok},
            "stopReason": "end_turn",
        }

    def invoke_model(self, **kw):
        self.calls.append(kw)
        if self.fail:
            self.fail -= 1
            raise type("ThrottlingException", (Exception,), {})("throttled")
        body = json.dumps({"embedding": [0.1, 0.2], "inputTextTokenCount": 10}).encode()
        return {"body": type("B", (), {"read": lambda self: body})()}


@pytest.fixture
def fake():
    return FakeBedrock()
