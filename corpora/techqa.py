"""TechQA dev set (IBM, CDLA-Permissive-1.0; huggingface.co/datasets/PrimeQA/TechQA): 310 forum questions,
160 answerable and 150 unanswerable, over IBM technotes.

    python -m corpora.techqa --raw data/techqa/raw/TechQA --out data/techqa

Corpus: every gold technote plus a seeded random sample of the other technotes in the full collection
(801,996), 20,000 in all. Layout corpus/<kind>/<technote_id>.md, kind from the id prefix. Gold: the
dataset's answer span split by sentence; an unanswerable question gets "not in corpus".
"""
import argparse
import json
import random
import re
from pathlib import Path

from corpora import realworld

TOTAL = 20_000
SEED = 7
_KINDS = (("swg1", "apar"), ("swg21", "technote"), ("swg22", "technote"), ("swg24", "download"),
          ("swg27", "documentation"))
_HEADER = re.compile(r"^====== (ID|TITLE|TEXT) ======$")


def folder(doc_id: str) -> str:
    for prefix, kind in _KINDS:
        if doc_id.startswith(prefix):
            return kind
    return "other"


def sample_ids(all_ids, gold: set, total: int | None = None, seed: int = SEED) -> set:
    total = TOTAL if total is None else total
    others = sorted(set(all_ids) - gold)
    return set(gold) | set(random.Random(seed).sample(others, min(max(total - len(gold), 0), len(others))))


def technotes(path: Path):
    """(id, title, text) for every record of technotes.id_title_text."""
    rec, section = {}, None
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _HEADER.match(line.rstrip("\n"))
            if m:
                if m.group(1) == "ID" and rec:
                    yield rec["ID"].strip(), rec.get("TITLE", "").strip(), rec.get("TEXT", "").strip()
                    rec = {}
                section = m.group(1)
                rec[section] = ""
            elif section:
                rec[section] += line
    if rec:
        yield rec["ID"].strip(), rec.get("TITLE", "").strip(), rec.get("TEXT", "").strip()


def build(raw: Path, out: Path) -> dict:
    dev = json.loads((raw / "training_and_dev/dev_Q_A.json").read_text())
    gold = {q["DOCUMENT"] for q in dev if q["ANSWERABLE"] == "Y"}
    collection = raw / "technote_corpus/technotes.id_title_text"
    keep = sample_ids((i for i, _, _ in technotes(collection)), gold)
    docs = {f"{folder(i)}/{i}.md": realworld.render_doc({"title": title or i, "technote_id": i}, text)
            for i, title, text in technotes(collection) if i in keep}
    questions, packets = [], []
    for q in dev:
        text = f"{q['QUESTION_TITLE'].strip()}\n\n{q['QUESTION_TEXT'].strip()}"
        answerable = q["ANSWERABLE"] == "Y"
        questions.append(realworld.question(q["QUESTION_ID"], text, tier="answerable" if answerable else
                                            "unanswerable", answerable=answerable))
        packets.append(realworld.packet(q["QUESTION_ID"], text, [(q["ANSWER"], [q["DOCUMENT"]])]
                                        if answerable else None, [q["DOCUMENT"]] if answerable else []))
    assert gold <= {re.sub(r"\.md$", "", rel.split("/")[-1]) for rel in docs}, "a gold technote is missing"
    realworld.write_dataset(out, docs, questions, packets)
    return {"documents": len(docs), "gold_documents": len(gold)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/techqa/raw/TechQA"))
    ap.add_argument("--out", type=Path, default=Path("data/techqa"))
    a = ap.parse_args()
    print(json.dumps(build(a.raw, a.out)))
