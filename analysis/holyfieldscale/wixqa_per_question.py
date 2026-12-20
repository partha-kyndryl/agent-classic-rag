"""One row per question per run: joins each run's raw records (model, cache split) with its scores.

Usage: python runs/analysis/wixqa_per_question.py OUT.csv DAY:RAW.jsonl:SCORES.csv [...]
Cache columns are blank for records written before cache tokens were recorded (WixQA day 1).
"""
import csv
import json
import sys

GUIDES = {"E5": "yes", "E5-noguides": "no", "E6": "yes", "E7": "notes", "E7-nonotes": "no", "R3G": "yes", "C0": "no"}
COLUMNS = ["day", "system", "rung", "model", "guides", "question_id", "bucket", "tier", "correct",
           "partial", "abstained", "cost_usd", "input_tokens", "uncached_input_tokens",
           "cache_read_tokens", "cache_write_tokens", "output_tokens", "seconds", "steps", "tool_calls"]


def rows(day, raw_path, scores_path):
    raw = {r["question_id"]: r for r in map(json.loads, open(raw_path))}
    for s in csv.DictReader(open(scores_path)):
        r = raw[s["question_id"]]
        known = "cache_read_tokens" in r
        read, write = r.get("cache_read_tokens", ""), r.get("cache_write_tokens", "")
        yield {"day": day, "system": r["system"], "rung": r["rung"], "model": r["model"],
               "guides": GUIDES.get(r["rung"], ""), "question_id": r["question_id"],
               "bucket": s["bucket"], "tier": s["tier"], "correct": s["correct"],
               "partial": s["partial"], "abstained": s["abstained"],
               "cost_usd": f"{r['cost_usd']:.5f}", "input_tokens": r["input_tokens"],
               "uncached_input_tokens": r["input_tokens"] - read - write if known else "",
               "cache_read_tokens": read, "cache_write_tokens": write,
               "output_tokens": r["output_tokens"], "seconds": f"{r['latency_s']:.1f}",
               "steps": r["llm_calls"], "tool_calls": r["tool_calls"]}


if __name__ == "__main__":
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for spec in sys.argv[2:]:
            w.writerows(rows(*spec.split(":")))
