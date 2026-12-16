import json
from dataclasses import dataclass

from common.config import ROOT


@dataclass
class Question:
    id: str
    question: str
    tier: str
    bucket: str
    split: str


def load_questions(cfg: dict, split: str = None, path=None) -> list[Question]:
    questions_path = path if path is not None else cfg["paths"]["questions"]
    data = json.loads((ROOT / questions_path).read_text())
    questions = [Question(**row) for row in data]
    if split is not None:
        questions = [q for q in questions if q.split == split]
    return questions
