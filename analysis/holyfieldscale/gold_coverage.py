"""Share of each gold article's paragraphs that a system put in front of the answering model
(Holyfield: everything its commands printed; Tyson: the final answer prompt). No model calls.

Usage (repo root, WixQA data built by corpora.wixqa.ingest):
  python analysis/holyfieldscale/gold_coverage.py results/wixqa/raw/day1_holyfield_E5_gpt62sol.jsonl \
      results/wixqa/raw/day1_tyson_R3G_gpt62sol.jsonl
"""
import json
import re
import statistics
import sys
from pathlib import Path

DOCS = {p.stem: p for p in Path("data/wixqa/corpus").rglob("*.md")}
GOLD = {json.loads(l)["id"]: json.loads(l)["required_facts"][0]["required_evidence"]
        for l in open("data/wixqa/golden_packets.jsonl")}


def norm(s):
    return re.sub(r"\s+", " ", s)


def coverage(qid, seen):
    seen, got, total = norm(seen), 0, 0
    for doc in GOLD[qid]:
        if doc not in DOCS:
            continue
        paras = [p.strip() for p in re.split(r"\n\s*\n", DOCS[doc].read_text()) if p.strip()][2:]
        for p in (p for p in paras if len(p) > 40):  # skip front matter, title and tiny lines
            total += 1
            got += norm(p)[:80] in seen
    return got / total if total else None


def seen_text(record):
    trace = json.load(open(record["trace_path"]))
    if record["system"] == "tyson":
        return trace["final_prompt"]["user"]
    return "\n".join(e["stdout"] for s in trace["steps"] for e in s["executions"])


if __name__ == "__main__":
    for path in sys.argv[1:]:
        recs = [json.loads(l) for l in open(path)]
        vals = [v for v in (coverage(r["question_id"], seen_text(r)) for r in recs) if v is not None]
        print(f"{Path(path).stem}: {statistics.mean(vals):.0%} of gold-article paragraphs seen ({len(vals)} questions)")
