"""Gold facts for WixQA: split each expert prose answer into short atomic facts that the scorer checks
blind, and write one gold packet per question (schema.packet) to JSONL. Rerunning skips ids already
written.

Usage: python -m corpora.wixqa.facts --gold data/wixqa/gold.jsonl --out data/wixqa/golden_packets.jsonl
"""
import argparse
import json
from pathlib import Path

from common.config import load_config
from common.llm import LLM
from corpora.wixqa import schema

MAX_FACTS = 6
SYSTEM = (
    "You turn a support answer into gold facts for scoring. Return ONLY a JSON array of 1-6 short, "
    "atomic, checkable facts that the answer states and that answer the question. Keep link text and "
    "drop URLs. Drop greetings and filler. Never add anything the answer does not say."
)
RETRY = "Reply with only the JSON array of facts, nothing else."


def _first_json_array(reply: str):
    decoder = json.JSONDecoder()
    for i, ch in enumerate(reply):
        if ch != "[":
            continue
        try:
            value, _ = decoder.raw_decode(reply, i)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return value
    return None


def _facts(reply: str) -> list[str]:
    value = _first_json_array(reply) or []
    return [f.strip() for f in value if isinstance(f, str) and f.strip()]


def split_facts(question: str, answer: str, llm: LLM, model: str, qid: str) -> list[str]:
    """Atomic facts for one answer. One retry on a bad or empty reply, then ValueError."""
    messages = [{"role": "user", "content": [{"text": f"Question: {question}\n\nAnswer: {answer}"}]}]
    for attempt in range(2):
        res = llm.converse(model, messages, system=SYSTEM, max_tokens=512, purpose=f"wixqa:facts:{qid}")
        facts = _facts(res.text)
        if facts:
            return facts[:MAX_FACTS]
        messages += [{"role": "assistant", "content": [{"text": res.text}]},
                     {"role": "user", "content": [{"text": RETRY}]}]
    raise ValueError(f"no facts parsed for question {qid}")


def build_packets(gold_path: Path, out_path: Path, llm: LLM, model: str) -> None:
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text().splitlines() if line.strip()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gold_path) as f, open(out_path, "a") as out:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in done:
                continue
            facts = split_facts(row["question"], row["answer"], llm, model, row["id"])
            p = schema.packet(row["id"], row["question"], row["answer"], facts, row["evidence"])
            problems = schema.validate_packet(p)
            if problems:
                raise ValueError(f"packet {row['id']} invalid: {problems}")
            out.write(json.dumps(p, ensure_ascii=False) + "\n")
            out.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", help="alias or model id; default models.judge")
    args = ap.parse_args(argv)
    cfg = load_config()
    build_packets(args.gold, args.out, LLM(cfg), args.model or cfg["models"]["judge"])


if __name__ == "__main__":
    main()
