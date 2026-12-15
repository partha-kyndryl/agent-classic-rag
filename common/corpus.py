import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from common.config import ROOT, load_config


@dataclass
class Doc:
    id: str
    path: Path
    custodian: str


class Corpus:
    def __init__(self, root):
        self.root = Path(root)
        custodians = load_config()["custodians"]
        docs = []
        for folder, custodian in custodians.items():
            folder_path = self.root / folder
            if not folder_path.is_dir():
                continue
            for p in sorted(folder_path.rglob("*.md")):
                docs.append(Doc(id=p.stem, path=p, custodian=custodian))
        self.docs = docs
        self._by_id = {d.id: d for d in docs}

    def custodian_of(self, doc_id: str) -> str:
        return self._by_id[doc_id].custodian

    def read(self, doc_id: str) -> str:
        return self._by_id[doc_id].path.read_text()


def paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def ensure_work_corpus(cfg: dict) -> Path:
    work = ROOT / cfg["paths"]["work_corpus"]
    if not work.exists():
        shutil.copytree(ROOT / cfg["paths"]["source_corpus"], work)
    return work
