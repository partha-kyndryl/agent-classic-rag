import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

VALID_SYSTEMS = {"tyson", "holyfield", "oracle"}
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

    def __post_init__(self):
        if self.system not in VALID_SYSTEMS:
            raise ValueError(f"bad system: {self.system!r}")
        for c in self.citations:
            if not CITATION_RE.match(c):
                raise ValueError(f"bad citation: {c!r}")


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
