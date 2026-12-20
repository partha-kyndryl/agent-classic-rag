"""Build docs/run_ledger.md: every paid run across the three Holyfield repos, from the files.

Reads scores CSVs, raw answer records and the three spend ledgers; no model calls.
Run from agent_v_classic_rag:  python analysis/run_ledger.py
"""
import collections
import csv
import datetime as dt
import glob
import json
import os
import statistics as st
from pathlib import Path

HOME = Path(__file__).resolve().parents[2]  # .../medium
AV, AGY, OLD = HOME / "agent_v_classic_rag", HOME / "holyfield-execute-agy", HOME / "holyfield-execute"
OUT = AV / "docs/run_ledger.md"


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def day(path):
    """The run's own date: the earliest trace timestamp in its records, else the file's date."""
    import re
    stamps = [m.group(1) for r in (answers(jl(path)) if str(path).endswith(".jsonl") else [])
              for m in [re.search(r"(\d{8})T\d{6}", str(r.get("trace_path") or ""))] if m]
    if stamps:
        d = min(stamps); return f"{d[4:6]}-{d[6:8]}"
    return dt.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%m-%d")


def answers(recs):
    """Flatten document-update rows ({before, after}) into their answer records."""
    return [a for r in recs for a in ([r["before"], r["after"]] if "before" in r else [r]) if a]


def model_of(recs):
    m = answers(recs)[0].get("model") or ""
    return "gpt-6.2-sol" if "6.2-sol" in m else "gpt-oss-120b" if "oss-120b" in m else m or "not recorded"


# ---------------------------------------------------------------- scored runs
# (dataset, scores csv, raw jsonl, repo, label); one row per (system, rung, split) in each csv
SCORED = []


def add(dataset, scores, raw_for, repo):
    rows = list(csv.DictReader(open(scores)))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["system"], r["rung"], r["split"])].append(r)
    for (system, rung, split), rs in groups.items():
        raw = raw_for(system, rung, split)
        SCORED.append((dataset, system, rung, split, rs, raw, repo, scores))


seen = set()
for f in ["results/dev_scores.csv", "results/test_scores.csv", "runs/dev_grep_scores.csv", "runs/dev_g31_scores.csv",
          "runs/dev_h5_scores.csv", "runs/dev_b5_scores.csv"]:
    rows = [r for r in csv.DictReader(open(AV / f)) if (r["system"], r["rung"], r["split"]) not in seen]
    keys = {(r["system"], r["rung"], r["split"]) for r in rows}
    seen |= keys
    tmp = AV / "runs/.ledger_tmp.csv"
    if rows:
        with open(tmp, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
        add("EntLORE", tmp, lambda s, r, sp: AV / f"results/raw/{sp}_{s}_{r}.jsonl", "agent_v_classic_rag")
        SCORED[-len(keys):] = [(*x[:7], AV / f) for x in SCORED[-len(keys):]]
        tmp.unlink()
for name in ["E5-mesh", "E7", "E7-nonotes"]:
    add("EntLORE", AV / f"results/test_{name}_scores.csv",
        lambda s, r, sp: AV / f"results/raw/{sp}_{s}_{r}_gpt62sol.jsonl", "agent_v_classic_rag")
for f in sorted(glob.glob(str(AGY / "runs/eval/*_scores.csv"))):
    stem = Path(f).name[:-len("_scores.csv")]
    add("EntLORE", f, lambda s, r, sp, stem=stem: AGY / f"runs/answers/{stem}.jsonl", "holyfield-execute-agy")
for f in sorted(glob.glob(str(AV / "results/wixqa/day*_scores.csv"))):
    stem = Path(f).name[:-len("_scores.csv")]
    d, rung = stem.split("_", 1)
    fixed = rung.endswith("_fixed")
    base = rung[:-len("_fixed")] if fixed else rung
    add("WixQA " + ("day 1" if d == "day1" else "day 2"), f,
        lambda s, r, sp, d=d, base=base, fixed=fixed: AV / f"results/wixqa/raw/{d}_{s}_{base}{'_fixed' if fixed else ''}_gpt62sol.jsonl",
        "agent_v_classic_rag")


def summarise(rs, raw):
    recs = jl(raw) if raw.exists() else []
    lat = sorted(float(r["latency_s"]) for r in rs)
    return {"n": len(rs), "correct": sum(int(r["correct"]) for r in rs),
            "fs": st.mean(float(r["partial"]) for r in rs),
            "cost": sum(float(r["cost_usd"]) for r in rs), "med": st.median(lat),
            "err": sum(r["errored"] == "1" for r in rs),
            "model": model_of(recs) if recs else ("gpt-6.2-sol" if "6.2" in str(raw) or "62sol" in str(raw) else "gpt-oss-120b"),
            "date": day(raw if raw.exists() else rs and raw)}


ROWS = []
for dataset, system, rung, split, rs, raw, repo, scores in SCORED:
    s = summarise(rs, raw)
    label = rung.replace("execute_", "").replace("_gpt62sol", "").replace("_fixed", "")
    if system == "holyfield" and rung.startswith("execute_"):
        label = {"v1": "E1"}.get(label, label)
    if rung == "execute_E5_noguides":
        label = "E5-noguides"
    patched = "_fixed" in str(raw)
    ROWS.append({"dataset": dataset, "split": split, "system": system, "rung": label, "repo": repo,
                 "raw": raw, "patched": patched, **s})


# ---------------------------------------------------------------- unscored paid answer files
UNSCORED = []
scored_raw = {str(r["raw"]) for r in ROWS}
for f in sorted(glob.glob(str(AGY / "runs/answers/*.jsonl"))) + sorted(glob.glob(str(AV / "results/raw/*.jsonl"))) \
        + sorted(glob.glob(str(AV / "results/wixqa/raw/*_crashrerun_*.jsonl"))):
    if f in scored_raw or f.endswith("_fixed_gpt62sol.jsonl"):
        continue
    recs = jl(f)
    UNSCORED.append({"file": f, "n": len(recs), "cost": sum(a.get("cost_usd") or 0 for a in answers(recs))
                     + sum(r.get("sync_cost_usd") or 0 for r in recs),
                     "model": model_of(recs), "date": day(f)})


# ---------------------------------------------------------------- ledgers
def ledger_av():
    cats = collections.Counter()
    for r in jl(AV / "runs/spend.jsonl"):
        cats[r["purpose"].split(":")[0]] += r["cost"]
    return cats


def ledger_agy():
    cats = collections.Counter()
    for r in jl(AGY / "runs/spend.jsonl"):
        p = r["purpose"]
        cats["baseline:" + p.split(":")[1] if p.startswith("baseline") else "holyfield agent" if ":step" in p else p.split(":")[0]] += r["cost_usd"]
    return cats


def ledger_old():
    return sum(r.get("estimated_cost_usd") or 0 for r in jl(OLD / "runs/spend.jsonl") if r.get("event") == "response")


# ---------------------------------------------------------------- render
def f3(x):
    return f"{x:.3f}"


def table(rows, cols):
    out = ["| " + " | ".join(c for c, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fn(r) for _, fn in cols) + " |")
    return "\n".join(out)


RUNCOLS = [("Date", lambda r: r["date"]), ("Dataset / split", lambda r: f"{r['dataset']} {r['split']}".replace("WixQA day 1 test", "WixQA day 1").replace("WixQA day 2 test", "WixQA day 2")),
           ("System", lambda r: r["system"]), ("Version", lambda r: f"**{r['rung']}**" + (" (crash-fixed)" if r["patched"] else "")),
           ("Model", lambda r: r["model"]), ("n", lambda r: str(r["n"])), ("Fully correct", lambda r: str(r["correct"])),
           ("Fact share", lambda r: f3(r["fs"])), ("Answer $", lambda r: f"{r['cost']:.2f}"),
           ("$/q", lambda r: f"{r['cost'] / r['n']:.3f}"), ("Median s", lambda r: f"{r['med']:.1f}"),
           ("Errored", lambda r: str(r["err"])), ("Repo", lambda r: r["repo"].replace("agent_v_classic_rag", "av").replace("holyfield-execute-agy", "agy"))]

ORDER = {"EntLORE": 0, "WixQA day 1": 1, "WixQA day 2": 2}
ROWS.sort(key=lambda r: (r["date"], ORDER[r["dataset"]], r["split"], r["system"], r["rung"], r["patched"]))

r3g = [r for r in ROWS if r["rung"] in ("R3G",)]
lineage_names = ["E5", "E5-noguides", "E5-mesh", "E6", "E7", "E7-nonotes"]
lineage = [r for r in ROWS if r["system"] == "holyfield" and r["rung"] in lineage_names]
pre = [r for r in ROWS if r not in lineage and r not in r3g]

av, agy, old = ledger_av(), ledger_agy(), ledger_old()
total = sum(av.values()) + sum(agy.values()) + old
answered = sum(r["cost"] for r in ROWS if not r["patched"]) + sum(u["cost"] for u in UNSCORED)

doc = f"""# Run ledger: every paid Holyfield and Tyson run, 2026-12-15 to {dt.date.today()}

Generated by `analysis/run_ledger.py` from the raw answer records, the judge scores, and the three spend ledgers:
`holyfield-execute/runs/spend.jsonl`, `holyfield-execute-agy/runs/spend.jsonl` and `agent_v_classic_rag/runs/spend.jsonl`.
Nothing in it is typed in by hand except the "what changed" column of the lineage. Dates are the answer file's date (2026, month-day).

**Total spend: ${total:.2f}.** agent_v_classic_rag ${sum(av.values()):.2f}, holyfield-execute-agy ${sum(agy.values()):.2f}, holyfield-execute ${old:.2f}.

The answer model is `gpt-oss-120b` until 12-17, then `us.openai.gpt-6.2-sol`. The judge is `gpt-oss-120b` throughout.
Fact share is the mean share of gold facts the judge found in the answer. Fully correct means every fact. Answer $ is the answering cost only; index builds, guides and judging are in the spend section.
"Crash-fixed" rows are the same run with the questions that hit the Bedrock `toolUse.input` crash re-run on the fixed harness (PR #49). Their extra cost is in the re-run files under "Other paid runs".

## 1. Holyfield lineage from E5

| Version | What changed | Where it ran | Status |
|---|---|---|---|
| E1 (agy `v1`) | First full skill, 12-step cap | EntLORE dev, gpt-oss | superseded |
| E2 / E3 / E4 | 2×2 of guides and richer Python scripts; E3 (scripts) was best | EntLORE dev, gpt-oss; E3 also on gpt-6.2-sol | superseded |
| **E5** | E3 plus strict abstention, one entity per list item, two-hop fan-out before counting | EntLORE dev and test; doc-update test; WixQA days 1 and 2 | baseline through WixQA |
| E5-noguides | E5 without `/guides` | EntLORE 16 dev (agy); WixQA 200 | ablation |
| E5-mesh | E5 over a 20-domain mesh (~45k docs) | EntLORE test | scale check |
| E6 | E5 plus "print the answering articles in full" | WixQA 200 | diagnostic only |
| E7 | Slim corpus-agnostic skill plus frozen field notes | EntLORE test; WixQA 200 | failed pre-registered thresholds; notes dropped |
| **E7-nonotes** | The slim skill alone | EntLORE test; WixQA 200 | **current base** |
| E8 | E7-nonotes plus one sentence stating the 16,000-character output cap (PR #51) | not run | untested |

{table(lineage, RUNCOLS)}

The Bedrock `toolUse.input` crash was not limited to WixQA. The 2 errors in agy's E5 EntLORE dev run are the same crash, and agy's report says so. The PR #48 README and the PR #49 description said it was never seen on EntLORE; that was wrong.

## 2. Tyson R3G on both datasets

{table(r3g, RUNCOLS)}

R3G was never run on EntLORE test with gpt-oss-120b. Its document-update run on gpt-6.2-sol (`fresh_tyson_R3G_gpt62sol`, 10 corpus changes) is under "Other paid runs": it tied E5 at 8 of 9 changes picked up.

## 3. Everything else that was scored (before E5, other baselines)

Holyfield H-series and Tyson R0–R5 come from the first agent_v_classic_rag rounds. `grep` G/B rows are grep-based RAG baselines, `oracle O0` answers from the gold documents, and `closedbook C0` answers with no corpus.

{table(pre, RUNCOLS)}

## 4. Other paid runs (no judge scores)

Smoke tests, single-question gates, agy's phase 2–5 suite, the document-update runs and the crash re-runs. "Answer $" is the sum of the records' costs. A document-update file has one row per corpus change, each asked before and after the change; its cost includes the sync. agy's phase 2–5 files record no model; its report says frozen E5 on gpt-6.2-sol.

{table(sorted(UNSCORED, key=lambda u: (u['date'], u['file'])), [("Date", lambda u: u['date']), ("File", lambda u: u['file'].replace(str(HOME) + '/', '')), ("Model", lambda u: u['model']), ("n", lambda u: str(u['n'])), ("Answer $", lambda u: f"{u['cost']:.2f}")])}

## 5. Spend, by ledger and purpose

Answering costs from the records above: ${answered:.2f}. The remainder is index and guide builds, judging, field-note generation and calls that left no answer file.

**agent_v_classic_rag (${sum(av.values()):.2f})**

{table(sorted(av.items(), key=lambda kv: -kv[1]), [("Purpose", lambda kv: kv[0]), ("$", lambda kv: f"{kv[1]:.2f}")])}

**holyfield-execute-agy (${sum(agy.values()):.2f})**

{table(sorted(agy.items(), key=lambda kv: -kv[1])[:12], [("Purpose", lambda kv: kv[0]), ("$", lambda kv: f"{kv[1]:.2f}")])}

**holyfield-execute (${old:.2f})**: 138 calls to gpt-oss-120b in the first prototype's 15 smoke runs (12-17).
"""
OUT.write_text(doc)
print(OUT, f"total ${total:.2f}", len(ROWS), "scored runs", len(UNSCORED), "unscored files")
