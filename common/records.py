import json
import re
from datetime import datetime
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

VALID_SYSTEMS = {"tyson", "holyfield", "grep", "oracle", "closedbook"}
CITATION_RE = re.compile(r"^[A-Za-z0-9_.\-]+(#p\d+)?$")


@dataclass
class AnswerRecord:
    question_id: str
    system: str
    rung: str
    split: str
    answer: str
    citations: list
    abstained: bool
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    model: str
    error: Optional[str] = None
    trace_path: Optional[str] = None
    cache_read_tokens: int = 0   # included in input_tokens
    cache_write_tokens: int = 0  # included in input_tokens

    def __post_init__(self):
        if self.system not in VALID_SYSTEMS:
            raise ValueError(f"bad system: {self.system!r}")
        for c in self.citations:
            if not CITATION_RE.match(c):
                raise ValueError(f"bad citation: {c!r}")


def run_name(label) -> str:
    """A run's unique name: the label plus a timestamp, e.g. dev_holyfield_H4-20261216T101500123456."""
    return f"{label}-{datetime.now().strftime('%Y%m%dT%H%M%S%f')}"


def trace_file(cfg, system, rung, question_id) -> Path:
    """Where one answer's trace goes: runs/traces/<system>/<run_name>/<question_id>.json.

    run_name is set per evaluation run (evaluation.run, evaluation.freshness), so a later run
    never overwrites an earlier run's traces. Without one, a timestamped folder is used.
    """
    from common.config import ROOT

    run = cfg.setdefault("run_name", run_name(rung))
    path = ROOT / cfg["paths"]["runs"] / "traces" / system / run / f"{question_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(asdict(r)) + "\n")


def read_jsonl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield AnswerRecord(**json.loads(line))
