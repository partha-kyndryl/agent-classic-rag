import copy

import pytest

from common.config import load_config
from common.ledger import Ledger
from agent_files.coordinator import Coordinator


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


@pytest.fixture
def coordinator(cfg, mini_corpus):
    ledger = Ledger(cfg)
    coord = Coordinator(cfg, mini_corpus, ledger)
    coord.start()
    yield coord
    coord.stop()


def resp_tool_use(tool_name, tool_input, tool_use_id="tu1"):
    return {
        "output": {"message": {"role": "assistant", "content": [
            {"toolUse": {"toolUseId": tool_use_id, "name": tool_name, "input": tool_input}}
        ]}},
        "usage": {"inputTokens": 10, "outputTokens": 5},
        "stopReason": "tool_use",
    }


def resp_text(text):
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "usage": {"inputTokens": 10, "outputTokens": 5},
        "stopReason": "end_turn",
    }


class ScriptedBedrock:
    """Stands in for boto3 bedrock-runtime, returning a scripted sequence of responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def converse(self, **kw):
        # messages is mutated in place by the caller after this returns, so snapshot it now.
        self.calls.append(copy.deepcopy(kw))
        return self.responses.pop(0)
