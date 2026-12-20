import argparse
import json
from pathlib import Path

from common.config import ROOT, load_config
from common.corpus import Corpus, paragraphs
from common.llm import LLM
from common.prompts import ANSWER_RULES, parse_answer
from common.questions import load_questions
from common.records import AnswerRecord, write_jsonl


def _evidence_doc_ids(packet: dict) -> list:
    evidence = list(packet.get("required_evidence") or [])
    for fact in packet.get("required_facts") or []:
        evidence += fact.get("required_evidence") or []
    supporting = (packet.get("evidence_policy") or {}).get("supporting") or {}
    for refs in supporting.values():
        evidence += refs or []
    seen = []
    for e in evidence:
        doc_id = e.split("#")[0]
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def build_evidence(doc_ids: list, corpus: Corpus) -> str:
    blocks = []
    for doc_id in doc_ids:
        lines = [f"--- {doc_id} ({corpus.custodian_of(doc_id)}) ---"]
        for i, para in enumerate(paragraphs(corpus.read(doc_id))):
            lines.append(f"[{doc_id}#p{i}] {para}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--packets", type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--answer-model", help="override models.answer, e.g. us.openai.gpt-6.2-sol")
    args = ap.parse_args(argv)

    cfg = load_config()
    if args.answer_model:
        cfg["models"]["answer"] = args.answer_model
    llm = LLM(cfg)
    corpus = Corpus(ROOT / cfg["paths"]["source_corpus"])

    packets = {}
    packets_path = args.packets or (ROOT / cfg["paths"]["entlore"] / "golden_packets.jsonl")
    with open(packets_path) as f:
        for line in f:
            line = line.strip()
            if line:
                packet = json.loads(line)
                packets[packet["id"]] = packet

    records = []
    for question in load_questions(cfg, split=args.split, path=args.questions):
        # gold not in this corpus (e.g. WixQA docs added on day 2) is left out, as for the systems
        doc_ids = [d for d in _evidence_doc_ids(packets[question.id]) if d in corpus._by_id]
        evidence = build_evidence(doc_ids, corpus)
        messages = [{"role": "user",
                     "content": [{"text": f"Question: {question.question}\n\nEvidence:\n{evidence}"}]}]
        result = llm.converse("answer", messages, system=[{"text": ANSWER_RULES}], purpose="oracle:answer")
        answer, citations, abstained = parse_answer(result.text)
        records.append(AnswerRecord(
            question_id=question.id, system="oracle", rung="O0", split=question.split,
            answer=answer, citations=citations, abstained=abstained, llm_calls=1, tool_calls=0,
            input_tokens=result.input_tokens, output_tokens=result.output_tokens,
            cost_usd=result.cost_usd, latency_s=result.latency_s, model=cfg["models"]["answer"]))

    write_jsonl(args.out, records)


if __name__ == "__main__":
    main()
