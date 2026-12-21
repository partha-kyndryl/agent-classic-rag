"""Score experiment AnswerRecord JSONL files against EntLORE gold packets."""

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, fields
from decimal import Decimal
from pathlib import Path
from statistics import mean, median, quantiles

from common.config import ROOT, load_config
from common.corpus import Corpus, paragraphs
from common.llm import LLM
from common.questions import load_questions
from common.records import AnswerRecord, read_jsonl
from common.select import _bucket_for
from evaluation.judge import Judge

_SET_SEPARATOR = re.compile(r"[;,\n]|\s+and\s+", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.\-+])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|[.,]\d)")
_PARAGRAPH = re.compile(r"(.*?)#p(\d+)")
JudgeFact = Callable[[str, str, object], bool]


@dataclass
class Score:
    system: str
    rung: str
    split: str
    question_id: str
    tier: str
    bucket: str
    correct: int
    partial: float
    set_precision: float | None
    set_recall: float | None
    abstained: int
    errored: int
    abstained_wrongly: int
    confident_wrong: int
    evidence_recall_doc: float
    evidence_recall_para: float
    citation_valid: float
    citation_gold_overlap: float
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    judged: bool


def _normalize(text: str) -> str:
    clean = "".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in text.casefold()
    )
    return " ".join(clean.split())


def _as_text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _set_items(answer: object) -> set[str]:
    if isinstance(answer, str):
        try:
            decoded = json.loads(answer)
        except json.JSONDecodeError:
            decoded = None
        answer = decoded if isinstance(decoded, list) else _SET_SEPARATOR.split(answer)
    items = answer if isinstance(answer, list) else [answer]
    return {item for value in items if value is not None and (item := _normalize(_as_text(value)))}


def set_metrics(answer: object, set_scoring: dict) -> tuple[float, float, float]:
    gold_items = {
        _normalize(_as_text(value))
        for item in set_scoring["required_items"]
        for value in item.values()
    }
    gold_items.discard("")
    answer_items = sorted(_set_items(answer))
    matches = {
        item: sorted(
            gold for gold in gold_items
            if item == gold or (min(len(item), len(gold)) >= 4 and (item in gold or gold in item))
        )
        for item in answer_items
    }

    # Reassign earlier matches when needed so substrings can't claim the same gold item twice.
    owners = {}

    def assign(item: str, seen: set[str]) -> bool:
        for gold in matches[item]:
            if gold in seen:
                continue
            seen.add(gold)
            if gold not in owners or assign(owners[gold], seen):
                owners[gold] = item
                return True
        return False

    matched = sum(assign(item, set()) for item in answer_items)
    extras = len(answer_items) - matched
    penalty = set_scoring.get("extra_item_penalty", 1.0)
    denominator = matched + penalty * extras
    precision = matched / denominator if denominator else float(not gold_items)
    recall = matched / len(gold_items) if gold_items else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _fact_matches(preview: str, answer_text: str, is_count: bool) -> bool:
    if is_count:
        expected = _NUMBER.fullmatch(preview.strip())
        if expected:
            numbers = {Decimal(number.replace(",", "")) for number in _NUMBER.findall(answer_text)}
            return numbers == {Decimal(expected[0].replace(",", ""))}

    normalized_answer = _normalize(answer_text)
    fact = _normalize(preview)
    parts = [part for text in preview.split(";") if (part := _normalize(text))]
    return bool(fact and (fact in normalized_answer
                          or all(part in normalized_answer for part in parts)))


def required_evidence(packet: dict) -> set[str]:
    return set(packet.get("required_evidence") or ()).union(
        *(fact.get("required_evidence") or () for fact in packet.get("required_facts") or ())
    )


def _doc_id(pointer: str) -> str:
    return pointer.partition("#")[0]


def _citation_valid(citation: str, paragraph_count: Callable[[str], int]) -> bool:
    match = _PARAGRAPH.fullmatch(citation)
    return bool(match and int(match[2]) < paragraph_count(match[1]))


def _evidence_scores(record: AnswerRecord, packet: dict,
                     paragraph_count: Callable[[str], int]) -> tuple[float, float, float, float]:
    evidence = required_evidence(packet)
    gold_docs = {_doc_id(pointer) for pointer in evidence}
    gold_paras = {pointer for pointer in evidence if _PARAGRAPH.fullmatch(pointer)}
    cited_docs = {_doc_id(citation) for citation in record.citations}
    supporting = (packet.get("evidence_policy") or {}).get("supporting") or {}
    accepted_docs = gold_docs | {
        _doc_id(pointer) for pointers in supporting.values() for pointer in pointers
    }
    return (
        len(gold_docs & cited_docs) / len(gold_docs) if gold_docs else 1.0,
        len(gold_paras.intersection(record.citations)) / len(gold_paras) if gold_paras else 1.0,
        mean(_citation_valid(citation, paragraph_count) for citation in record.citations)
        if record.citations else 0.0,
        len(cited_docs & accepted_docs) / len(cited_docs) if cited_docs else 0.0,
    )


def score_record(record: AnswerRecord, packet: dict, *, tier: str, bucket: str,
                 paragraph_count: Callable[[str], int], judge: JudgeFact, facts: list | None = None) -> Score:
    unanswerable = packet["answer_status"] == "unanswerable"
    judged = False
    precision = recall = None
    if record.error:
        correct = False
        credit = 0.0
    elif unanswerable or record.abstained:
        correct = unanswerable and record.abstained
        credit = float(correct)
    elif packet["scoring_mode"] == "set_coverage":
        precision, recall, credit = set_metrics(record.answer, packet["set_scoring"])
        correct = precision == recall == 1.0
    elif packet["scoring_mode"] == "fact_match":
        required_facts = packet["required_facts"]
        is_count = packet["expected_answer_type"] == "count"
        answer_text = "" if record.answer is None else _as_text(record.answer)
        earned = 0.0
        total = sum(fact["points"] for fact in required_facts)
        for fact in required_facts:
            preview = fact["fact_preview"]
            matched = _fact_matches(preview, answer_text, is_count)
            method = "exact" if matched else "judge"
            if not matched:
                judged = True
                matched = judge(packet["question_text"], preview, record.answer)
            if facts is not None:
                facts.append({"question_id": record.question_id, "fact_id": fact.get("fact_id", ""),
                              "matched": matched, "method": method})
            if matched:
                earned += fact["points"]
        credit = earned / total
        correct = credit == 1.0
    else:
        raise ValueError(f"Unknown scoring mode for {record.question_id}: {packet['scoring_mode']}")

    doc_recall, para_recall, valid, overlap = _evidence_scores(record, packet, paragraph_count)
    return Score(
        system=record.system, rung=record.rung, split=record.split,
        question_id=record.question_id, tier=tier, bucket=bucket,
        correct=int(correct), partial=credit, set_precision=precision, set_recall=recall,
        abstained=int(record.abstained),
        errored=int(bool(record.error)),
        abstained_wrongly=int(record.abstained and not unanswerable),
        confident_wrong=int(not correct and not record.abstained and not record.error),
        evidence_recall_doc=doc_recall, evidence_recall_para=para_recall,
        citation_valid=valid, citation_gold_overlap=overlap,
        llm_calls=record.llm_calls, tool_calls=record.tool_calls,
        input_tokens=record.input_tokens, output_tokens=record.output_tokens,
        cost_usd=record.cost_usd, latency_s=record.latency_s, judged=judged,
    )


def load_packets(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as stream:
        packets = (json.loads(line) for line in stream if line.strip())
        return {packet["id"]: packet for packet in packets}


def score_results(records: Iterable[AnswerRecord], cfg: dict, judge: JudgeFact,
                  *, corpus_root: Path | None = None, questions_path=None,
                  packets_path=None, facts: list | None = None) -> list[Score]:
    paths = cfg["paths"]
    packets = load_packets(packets_path or (ROOT / paths["entlore"] / "golden_packets.jsonl"))
    metadata = {q.id: (q.tier, q.bucket) for q in load_questions(cfg, path=questions_path)}
    source = Corpus(ROOT / paths["source_corpus"])
    corpus = Corpus(corpus_root or ROOT / paths["source_corpus"])
    doc_ids = {doc.id for doc in corpus.docs}
    paragraph_counts = {}

    def paragraph_count(doc_id: str) -> int:
        if doc_id not in paragraph_counts:
            paragraph_counts[doc_id] = len(paragraphs(corpus.read(doc_id))) if doc_id in doc_ids else 0
        return paragraph_counts[doc_id]

    unique = {}
    for record in records:
        key = record.system, record.rung, record.split, record.question_id
        if key in unique and record != unique[key]:
            raise ValueError(f"Conflicting answer records for {key}")
        unique[key] = record

    scores = []
    for key, record in sorted(unique.items()):
        packet = packets[record.question_id]
        if record.question_id in metadata:
            tier, bucket = metadata[record.question_id]
        else:
            tier = packet["s7_track"].lower()
            custodians = {source.custodian_of(_doc_id(p)) for p in required_evidence(packet)}
            bucket = _bucket_for(custodians, tier, packet["answer_status"])
        scores.append(score_record(record, packet, tier=tier, bucket=bucket,
                                   paragraph_count=paragraph_count, judge=judge, facts=facts))
    return scores


def write_scores(path: Path, scores: Iterable[Score]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[field.name for field in fields(Score)])
        writer.writeheader()
        writer.writerows(asdict(score) for score in scores)


def _summary_table(scores: Iterable[Score], dimension: str | None = None) -> list[str]:
    groups = defaultdict(list)
    for score in scores:
        key = (score.system, score.rung, score.split)
        if dimension:
            key += (getattr(score, dimension),)
        groups[key].append(score)

    columns = ["System", "Rung", "Split"]
    if dimension:
        columns.append(dimension.capitalize())
    columns.extend([
        "n", "Correct", "Correct %", "Mean partial", "Mean set precision", "Mean set recall",
        "Abstained", "Errored", "Abstained wrongly", "Confident wrong", "Mean evidence recall (doc)", "Mean evidence recall (para)",
        "Mean citation validity", "Mean citation gold overlap (lower bound)", "Total cost (USD)",
        "Cost per correct answer (USD)", "Median latency (s)", "P90 latency (s)",
    ])
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for key, group in sorted(groups.items()):
        n = len(group)
        correct = sum(score.correct for score in group)
        cost = sum(score.cost_usd for score in group)
        latencies = [score.latency_s for score in group]
        p90 = quantiles(latencies, n=10, method="inclusive")[8]
        values = [
            *key, str(n), str(correct), f"{correct / n:.1%}",
            f"{mean(score.partial for score in group):.3f}",
            f"{mean([score.set_precision for score in group if score.set_precision is not None]):.3f}"
            if any(score.set_precision is not None for score in group) else "—",
            f"{mean([score.set_recall for score in group if score.set_recall is not None]):.3f}"
            if any(score.set_recall is not None for score in group) else "—",
            str(sum(score.abstained for score in group)),
            str(sum(score.errored for score in group)),
            str(sum(score.abstained_wrongly for score in group)),
            str(sum(score.confident_wrong for score in group)),
            f"{mean(score.evidence_recall_doc for score in group):.3f}",
            f"{mean(score.evidence_recall_para for score in group):.3f}",
            f"{mean(score.citation_valid for score in group):.3f}",
            f"{mean(score.citation_gold_overlap for score in group):.3f}",
            f"{cost:.6f}", f"{cost / correct:.6f}" if correct else "—",
            f"{median(latencies):.3f}", f"{p90:.3f}",
        ]
        lines.append("| " + " | ".join(str(value).replace("|", r"\|") for value in values) + " |")
    return lines


def write_summary(path: Path, scores: list[Score], judge_spend: float) -> None:
    lines = ["# Evaluation summary", "", f"Judge spend for this scoring run (USD) = {judge_spend:.6f}", ""]
    for heading, dimension in [("Overall", None), ("By bucket", "bucket"), ("By tier", "tier")]:
        lines.extend([f"## {heading}", "", *_summary_table(scores, dimension), ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--split")
    args = parser.parse_args(argv)

    cfg = load_config()
    judge = Judge(LLM(cfg))
    records = (record for path in args.results for record in read_jsonl(path)
               if args.split is None or record.split == args.split)
    facts = []
    scores = score_results(records, cfg, judge, questions_path=args.questions, packets_path=args.packets, facts=facts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_name(args.out.stem + "_facts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["question_id", "fact_id", "matched", "method"])
        writer.writeheader()
        writer.writerows(facts)
    write_scores(args.out, scores)
    write_summary(args.summary, scores, judge.spend_usd)


if __name__ == "__main__":
    main()
