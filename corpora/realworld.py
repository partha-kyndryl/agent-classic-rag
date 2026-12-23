"""Shared helpers for the real-world corpora (FinanceBench, TechQA, LegalBench-RAG-mini).

Each dataset module writes data/<name>/{corpus/<custodian>/.../<doc_id>.md, selected_questions.json,
golden_packets.jsonl}, the same contract as data/wixqa. Gold facts are the dataset's own answer split by
sentence: no model writes or rewrites gold. An unanswerable question gets the single fact "not in corpus".
"""
import json
import re
import shutil
import unicodedata
from pathlib import Path
from statistics import median

NOT_IN_CORPUS = "not in corpus"
_ABBREVIATIONS = {"inc", "co", "corp", "ltd", "llc", "no", "nos", "sec", "mr", "ms", "mrs", "dr", "vs", "etc",
                  "e.g", "i.e", "u.s", "u.k", "st", "jr", "sr", "fig", "approx", "art", "para", "cf"}
# A dash touching its text is a list marker unless the line is just a number ("-0.02"); a numbered or
# lettered marker needs a space after it, so "24.26" and "Yes." stay whole.
_BULLET = re.compile(r"^\s*(?:[*\u2022\u25cf\u2013]\s*|-(?![\d.,]+%?$)\s*|\(?(?:\d{1,3}|[a-z])[.)]\s+)(?=\S)",
                     re.I)
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9$])")


def _lines(text: str) -> list[str]:
    """Logical lines: a line break ends a line only after end punctuation or before a list item;
    otherwise it is a wrapped line and joins the next with a space."""
    out, in_item = [], False
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line:
            if out and out[-1]:
                out.append("")
            continue
        bullet = _BULLET.match(line)
        if bullet:
            out.append(line[bullet.end():])
            in_item = True
        elif (out and out[-1] and not re.search(r"[.!?:;]$", out[-1])
              and not (in_item and line[0].isupper())):  # a capitalised line after a list item starts anew
            out[-1] += " " + line
        else:
            out.append(line)
            in_item = False
    return [line for line in out if line]


def _sentences(line: str) -> list[str]:
    pieces, start = [], 0
    for m in _BOUNDARY.finditer(line):
        before = line[start:m.start()].rstrip("\"')]")
        last = before.rsplit(None, 1)[-1] if before.split() else ""
        word = last.rstrip(".!?").lower()
        if word in _ABBREVIATIONS or re.fullmatch(r"[A-Za-z]", word) or re.fullmatch(r"(?:[a-z]\.)+[a-z]", word):
            continue  # "Inc.", "U.S.", an initial: not a sentence end
        pieces.append(line[start:m.start() + len(m.group(0).rstrip())].strip())
        start = m.end()
    pieces.append(line[start:].strip())
    return [p for p in pieces if re.search(r"\w", p)]


def split_facts(answer: str) -> list[str]:
    """The answer's own sentences, in order, unchanged apart from whitespace and list markers."""
    return [s for line in _lines(answer) for s in _sentences(line)]


def slug(name: str) -> str:
    ascii_ = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9]+", "-", ascii_)).strip("-")


def render_doc(meta: dict, body: str) -> str:
    front = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in meta.items())
    return f"---\n{front}\n---\n# {meta['title']}\n\n{body.strip()}\n"


def question(qid: str, text: str, *, tier: str, answerable: bool) -> dict:
    return {"id": qid, "question": text, "tier": tier,
            "bucket": "answerable" if answerable else "unanswerable", "split": "test"}


def packet(qid: str, text: str, answers, evidence: list[str]) -> dict:
    """answers: [(answer text, [doc ids backing it])], or None when the question is unanswerable."""
    if answers is None:
        return {"id": qid, "question_text": text, "answer_status": "unanswerable", "scoring_mode": "fact_match",
                "expected_answer_type": "text", "gold_answer": NOT_IN_CORPUS,
                "required_facts": [{"fact_id": f"{qid}:f0", "fact_preview": NOT_IN_CORPUS, "points": 1,
                                    "required_evidence": []}]}
    facts = [(fact, docs) for answer, docs in answers for fact in split_facts(answer)]
    return {"id": qid, "question_text": text, "answer_status": "answerable", "scoring_mode": "fact_match",
            "expected_answer_type": "text", "gold_answer": "\n\n".join(a.strip() for a, _ in answers),
            "evidence": sorted(set(evidence)),
            "required_facts": [{"fact_id": f"{qid}:f{i}", "fact_preview": fact, "points": 1,
                                "required_evidence": list(docs)} for i, (fact, docs) in enumerate(facts)]}


def write_dataset(out: Path, docs: dict[str, str], questions: list[dict], packets: list[dict]) -> None:
    """Replace out/corpus and write the questions and gold packets. Doc ids (file stems) must be unique."""
    out = Path(out)
    stems = [Path(rel).stem for rel in docs]
    assert len(stems) == len(set(stems)), "duplicate doc ids"
    assert all(f["fact_preview"].strip() for p in packets for f in p["required_facts"]), "empty fact"
    shutil.rmtree(out / "corpus", ignore_errors=True)
    for rel, text in docs.items():
        path = out / "corpus" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (out / "selected_questions.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False) + "\n")
    (out / "golden_packets.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in packets))


def stats(out: Path) -> dict:
    """The report row for a built dataset. Facts per question count answerable questions only."""
    out = Path(out)
    files = list((out / "corpus").rglob("*.md"))
    packets = [json.loads(line) for line in (out / "golden_packets.jsonl").read_text().splitlines() if line.strip()]
    facts = sorted(len(p["required_facts"]) for p in packets if p["answer_status"] == "answerable")
    return {"documents": len(files), "characters": sum(len(f.read_text(encoding="utf-8")) for f in files),
            "questions": len(packets), "facts_median": float(median(facts)) if facts else 0.0,
            "facts_mean": round(sum(facts) / len(facts), 2) if facts else 0.0,
            "unanswerable_share": round(sum(p["answer_status"] == "unanswerable" for p in packets) / len(packets), 3)}
