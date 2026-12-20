"""Why one system got a WixQA question fully correct and the other did not. No model calls.

For each question one system got fully correct and the other did not, label the loser:
  a  never found a gold article (no gold doc id or paragraph in anything it saw)
  b  found one, but saw only part of the gold articles
  c  saw every paragraph of every gold article in full, still answered wrong
  d  crashed
A paragraph counts as seen in full when its first and last 80 characters (whitespace-normalised)
both appear in what the model saw: everything its commands printed (agent) or its prompt (R3G).

Usage (repo root):
  python analysis/holyfieldscale/loss_causes.py WINNER_SCORES WINNER_RAW LOSER_SCORES LOSER_RAW
"""
import csv
import json
import re
import sys
from pathlib import Path

DAY1 = {p.stem: p for p in Path("runs/wixqa/corpus").rglob("*.md")}  # what the systems searched
ALL = {p.stem: p for p in Path("data/wixqa/corpus").rglob("*.md")}
GOLD = {}
for line in open("data/wixqa/golden_packets.jsonl"):
    p = json.loads(line)
    GOLD[p["id"]] = sorted({d for f in p["required_facts"] for d in f["required_evidence"]})


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def paragraphs(doc):
    body = DAY1[doc].read_text().split("\n---\n", 1)[-1]  # drop front matter
    return [norm(p) for p in re.split(r"\n\s*\n", body) if len(p.strip()) > 40 and not p.startswith("# ")]


def seen_text(rec):
    trace = json.load(open(rec["trace_path"]))
    if rec["system"] == "tyson":
        return trace["final_prompt"]["user"]
    return "\n".join(e["stdout"] for s in trace["steps"] for e in s["executions"])


def label(qid, rec):
    if rec["error"]:
        return "d", "crashed: " + rec["error"][:60], None
    seen = norm(seen_text(rec))
    gold = GOLD[qid]
    present = [d for d in gold if d in DAY1]
    if not present:
        return "a", "gold article(s) not in the day-1 corpus", None
    full = total = 0
    found = False
    for d in present:
        ps = paragraphs(d)
        hits = [p[:80] in seen and p[-80:] in seen for p in ps]
        found |= d in seen or any(p[:80] in seen for p in ps)
        full += sum(hits)
        total += len(ps)
    cov = full / total if total else 0.0
    if not found:
        return "a", f"{len(present)} gold article(s) never seen", cov
    if full < total:
        return "b", f"{full}/{total} gold paragraphs seen in full", cov
    return "c", f"all {total} gold paragraphs seen in full", cov


def load(scores, raw):
    s = {r["question_id"]: r for r in csv.DictReader(open(scores))}
    r = {x["question_id"]: x for x in map(json.loads, open(raw))}
    return s, r


if __name__ == "__main__":
    ws, wr, ls, lr = sys.argv[1:5]
    win_s, win_r = load(ws, wr)
    lose_s, lose_r = load(ls, lr)
    ids = [q for q in win_s if win_s[q]["correct"] == "1" and lose_s[q]["correct"] == "0"]
    counts = {}
    print(f"{len(ids)} questions: {Path(ws).stem} fully correct, {Path(ls).stem} not\n")
    print("| question | label | detail | loser fact share | winner coverage |")
    print("|---|---|---|---|---|")
    for q in ids:
        lab, detail, _ = label(q, lose_r[q])
        _, _, wcov = label(q, win_r[q])
        counts[lab] = counts.get(lab, 0) + 1
        wc = "" if wcov is None else f"{wcov:.0%}"
        print(f"| {q} | {lab} | {detail} | {float(lose_s[q]['partial']):.2f} | {wc} |")
    print("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
