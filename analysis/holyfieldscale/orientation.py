"""Is repeated exploration a real cost? Label every agent step in saved traces (no model calls).

A step is one model call plus the commands it ran. Labels, per command:
  orientation  - would be the same for any question: lists folders, counts or samples files,
                 checks formats/sizes, prints a file's layout - and uses nothing from the question
  question     - depends on this question: searches its terms, reads documents found for it
  mixed        - one command does both
A step takes its commands' label (several labels -> mixed); the final answer call is question work.
Seconds = model latency + command run time. Tokens and cost are the step's own model call.

Usage: python runs/analysis/orientation.py <trace dir> [...]   (prints tables, writes labels.json)
"""
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

STOP = set("""about above after again against also among another answer anyone anything apiece around
because been before being below between both cannot could does doing done down during each either
every from further give have having here into just know like made make many more most much must need
only other over same should show some such than that their them then there these they this those
through under until very want were what when where which while whom whose will with within without
would your yours really used team thing things work worked tell said says list name names find""".split())
ORIENT = re.compile(
    r"(^|[\s;|&(])ls(\s|$)|\btree\b|\bdu\s|\bwc\s+-[lc]|\bfile\s+/corpus|\bstat\s|"
    r"find\s+/corpus\S*\s+(-maxdepth|-type\s+d|-type\s+f\s*(\||$|-name\s+'\*\.\w+'\s*\|))|"
    r"\.suffix|Counter\(|iterdir\(|os\.walk|os\.listdir|len\((list\()?\w*\.?r?glob|"
    r"head\s+-(n\s*)?\d+\s+/corpus|random\.sample|st_size|\bsorted\(set\(", re.M)
DOC_REF = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+){2,}|\b[0-9a-f]{8}\b")


def question_terms(question):
    words = {w for w in re.findall(r"[a-z0-9][a-z0-9-]{3,}", question.lower()) if w not in STOP}
    return words | {w[:-1] for w in words if w.endswith("s") and len(w) > 4}


SEARCH = re.compile(r"\b(grep|rg|egrep|ag)\b|awk\s+'/|re\.(search|findall|finditer|compile|match|sub)\(|"
                    r"\.(find|count|startswith)\(['\"]|\bin\s+(t|text|low|line|l|p|s|body|txt)\b")
HELPER = re.compile(r"^cat\s+>\s*/work/\S+\s*<<|def\s+\w+\(|sys\.argv", re.M)


def _segments(cmd):
    if cmd.lstrip().startswith(("python3 -", "python -", "cat >", "cat<<", "cat <<")):
        return [cmd]
    return [x for x in re.split(r"\n|;|&&|\|\|", cmd) if x.strip()]


def label_segment(seg, terms, seen_ids):
    low = seg.lower()
    if any(t in low for t in terms) or any(i in low for i in seen_ids) or DOC_REF.search(low.replace("/corpus", "")):
        return "question"
    if SEARCH.search(seg):
        # a generic helper (written once, takes its terms as arguments) is the same for any question
        return "orientation" if HELPER.search(seg) else "question"
    return "orientation"


def label_command(cmd, terms, seen_ids):
    labels = {label_segment(x, terms, seen_ids) for x in _segments(cmd)}
    return labels.pop() if len(labels) == 1 else "mixed"


def label_trace(t):
    terms, seen, rows = question_terms(t["question"]), set(), []
    for s in t["steps"]:
        cmds = [label_command(e["command"], terms, seen) for e in s["executions"]]
        for e in s["executions"]:  # ids printed by this step can be read by later steps
            seen |= {m for m in re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+){2,}", e["stdout"].lower()) if len(m) > 10}
        base = set(cmds)
        label = "question" if not cmds else (base.pop() if len(base) == 1 else "mixed")
        rows.append({"label": label, "step": s["step"],
                     "seconds": s["latency_s"] + sum(e["elapsed_s"] for e in s["executions"]),
                     "tokens": s["input_tokens"] + s["output_tokens"], "cost": s["cost_usd"],
                     "cached": s.get("cache_read_tokens", 0),
                     "commands": [(c, e["command"]) for c, e in zip(cmds, s["executions"])],
                     "out_chars": sum(len(e["stdout"]) for e in s["executions"])})
    return rows


def carry_cost(rows):
    """Estimated cost of re-reading orientation output in later calls (chars/4 tokens, cache-read price)."""
    later, total = 0, 0.0
    for i, r in enumerate(rows):
        if r["label"] == "orientation":
            later_calls = len(rows) - i - 1
            total += r["out_chars"] / 4 * later_calls * 0.11 / 1e6
    return total


def action(cmd):
    """A short normalised form of an orientation command, for counting repeats."""
    if HELPER.search(cmd):
        return "writes a generic helper script under /work"
    c = cmd.strip().splitlines()[0] if not cmd.startswith("python3") else "python: " + " ".join(
        sorted(set(m.group(0).strip() for m in ORIENT.finditer(cmd)))) or "python: other"
    return re.sub(r"\s+", " ", re.sub(r"\d+", "N", c))[:90]


def main(dirs):
    out = {}
    for d in dirs:
        traces = [json.load(open(p)) for p in sorted(Path(d).glob("*.json"))]
        rows = [r for t in traces for r in label_trace(t)]
        tot = {k: sum(r[k] for r in rows) for k in ("seconds", "tokens", "cost")}
        print(f"\n## {Path(d).name}: {len(traces)} questions, {len(rows)} steps, "
              f"{tot['seconds']:.0f} s, {tot['tokens']:,} tokens, ${tot['cost']:.2f}")
        print("| label | steps | seconds | tokens | cost |\n|---|---:|---:|---:|---:|")
        for lab in ("orientation", "mixed", "question"):
            g = [r for r in rows if r["label"] == lab]
            share = lambda k: sum(r[k] for r in g) / tot[k]
            print(f"| {lab} | {len(g)} ({len(g)/len(rows):.0%}) | {share('seconds'):.1%} | {share('tokens'):.1%} | {share('cost'):.1%} |")
        carry = sum(carry_cost(label_trace(t)) for t in traces)
        print(f"est. cost of re-reading orientation output later: ${carry:.3f}")
        acts = Counter(action(c) for r in rows for lab, c in r["commands"] if lab == "orientation")
        print("top orientation actions:")
        for a, n in acts.most_common(10):
            print(f"  {n:3}  {a}")
        out[Path(d).name] = [{"q": i, **{k: v for k, v in r.items()}} for i, t in enumerate(traces)
                             for r in label_trace(t)]
    Path("runs/analysis/orientation_labels.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
