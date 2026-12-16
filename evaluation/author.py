"""Convert owner-authored YAML questions into the standard question and packet formats."""
import argparse
import json
from pathlib import Path

import yaml

from common.config import ROOT, load_config
from common.corpus import Corpus, paragraphs
from common.select import _bucket_for


def convert(items: list[dict], cfg: dict) -> tuple[list[dict], list[dict], list[str]]:
    corpus = Corpus(ROOT / cfg["paths"]["source_corpus"])
    by_id = {doc.id: doc for doc in corpus.docs}
    seen, questions, packets, cross = set(), [], [], []
    for item in items:
        qid = item.get("id")
        if not isinstance(qid, str) or not qid:
            raise ValueError("each author question needs a non-empty id")
        if qid in seen:
            raise ValueError(f"duplicate question id: {qid}")
        seen.add(qid)
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"{qid}: question must be non-empty text")
        unanswerable = item.get("unanswerable", False)
        answer_present = "answer" in item
        if unanswerable and answer_present:
            raise ValueError(f"{qid}: unanswerable question must omit answer")
        if not unanswerable and not answer_present:
            raise ValueError(f"{qid}: answer is required")
        if not unanswerable and not isinstance(item["answer"], (str, int, float, list)):
            raise ValueError(f"{qid}: answer must be a string, number, or list")
        evidence = item.get("evidence", [])
        if not isinstance(evidence, list):
            raise ValueError(f"{qid}: evidence must be a list")
        custodians = set()
        for pointer in evidence:
            if not isinstance(pointer, str) or "#p" not in pointer:
                raise ValueError(f"{qid}: invalid evidence pointer {pointer!r}; expected doc#pN")
            doc_id, suffix = pointer.rsplit("#p", 1)
            if not suffix.isdigit() or doc_id not in by_id:
                raise ValueError(f"{qid}: evidence pointer does not identify a source document: {pointer}")
            if int(suffix) >= len(paragraphs(corpus.read(doc_id))):
                raise ValueError(f"{qid}: evidence paragraph does not exist: {pointer}")
            custodians.add(by_id[doc_id].custodian)
        if not unanswerable and not evidence:
            raise ValueError(f"{qid}: answerable questions require evidence")
        tier, status = "l3", "unanswerable" if unanswerable else "answerable"
        bucket = _bucket_for(custodians, tier, status)
        question = {"id": qid, "question": item["question"], "tier": tier,
                    "bucket": bucket, "split": "author"}
        questions.append(question)
        packet = {"id": qid, "question_text": item["question"], "s7_track": "L3",
                  "answer_status": status, "required_facts": [],
                  "required_evidence": list(evidence), "expected_answer_type": "structured",
                  "scoring_mode": "fact_match"}
        if not unanswerable:
            answer = item["answer"]
            if isinstance(answer, list):
                packet.update(scoring_mode="set_coverage", expected_answer_type="entity_set",
                              set_scoring={"required_items": [{"answer": value} for value in answer],
                                           "extra_item_penalty": 1.0})
            else:
                packet["expected_answer_type"] = "count" if isinstance(answer, (int, float)) else "structured"
                packet["required_facts"] = [{"fact_id": f"{qid}:f0", "fact_preview": str(answer),
                                             "points": 1, "required_evidence": list(evidence)}]
        packets.append(packet)
        if len(custodians) > 1:
            cross.append(qid)
    return questions, packets, cross


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="input", required=True, type=Path)
    parser.add_argument("--questions-out", type=Path, default=ROOT / "data/author_questions.json")
    parser.add_argument("--packets-out", type=Path, default=ROOT / "data/author_packets.jsonl")
    args = parser.parse_args(argv)
    cfg = load_config()
    items = yaml.safe_load(args.input.read_text())
    if not isinstance(items, list):
        raise ValueError("author YAML must contain a list of questions")
    questions, packets, cross = convert(items, cfg)
    args.questions_out.parent.mkdir(parents=True, exist_ok=True)
    args.packets_out.parent.mkdir(parents=True, exist_ok=True)
    args.questions_out.write_text(json.dumps(questions, indent=2) + "\n")
    args.packets_out.write_text("".join(json.dumps(packet, ensure_ascii=False) + "\n" for packet in packets))
    print(f"wrote {len(questions)} questions; cross-collection: {', '.join(cross) if cross else 'none'}")


if __name__ == "__main__":
    main()
