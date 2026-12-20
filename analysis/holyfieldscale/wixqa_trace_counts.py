"""Count what the Holyfield agent actually did per question, from its traces (no model calls).

Heuristics over the commands it ran (each is a pattern match, not a judgement; spot-check before
quoting). Usage: python runs/analysis/wixqa_trace_counts.py <trace dir> [<trace dir> ...]
"""
import json
import re
import sys
from pathlib import Path

DOMAINS = ("site_building", "commerce", "bookings_events", "content_media", "members_community",
           "marketing_growth", "cms_dev", "account_domains", "apps_integrations")
DOM = "|".join(DOMAINS)
SEARCH = re.compile(r"re\.(search|findall|finditer|compile)|\bgrep\b|\brg\b")
SWEEP = re.compile(r"""Path\(['"]/corpus['"]\)\.(r?glob)|glob\(['"]/corpus/\*\*|grep -[a-zA-Z]*r[a-zA-Z]* [^\n|]*['" ]/corpus/?['" \n]|find /corpus/?(\s|$)""")
NARROW_CORPUS = re.compile(rf"""/corpus/({DOM})\b|Path\(['"]/corpus['"],\s*['"]({DOM})['"]|['"]({DOM})['"]\s*[,\]][^\n]*/corpus|/corpus['"]\)\s*/\s*['"]({DOM})""")
NARROW_GUIDES = re.compile(rf"/guides/({DOM})|/guides/\{{|guides['\"]\)?\s*/\s*d\b|f['\"]/guides/{{d}}")
TARGETED_READ = re.compile(r"""\.stem\s*(==|in\b)|/corpus/[a-z_]+/[a-z0-9_]+/[a-z0-9-]+\.md|\bcat /corpus|\bsed -n [^\n]*/corpus""")


def question_counts(trace: dict) -> dict:
    steps = trace["steps"]
    runs = [(s, ex) for s in steps for ex in s.get("executions", [])]
    code = "\n".join(ex["command"] for _, ex in runs)
    searches = [i for i, (_, ex) in enumerate(runs) if SEARCH.search(ex["command"])]
    near_miss_then_retry = any(len(runs[i][1]["stdout"].strip()) < 300 and i + 1 < len(runs) for i in searches)
    return {
        "used_guides": "/guides" in code,
        "narrowed_guides": bool(NARROW_GUIDES.search(code)),
        "narrowed_corpus": bool(NARROW_CORPUS.search(code)),
        "swept_corpus": bool(SWEEP.search(code)),
        "targeted_read": any(TARGETED_READ.search(ex["command"]) for _, ex in runs[1:]),
        "near_miss_then_retried": near_miss_then_retry,
        "several_searches": len(searches) >= 2,
        "citation_check_sent_back": any(s.get("check") for s in steps),
        "forced_final": any(s.get("forced_final") for s in steps),
        "tool_calls": len(runs),
    }


def main(dirs):
    for d in dirs:
        rows = [question_counts(json.loads(p.read_text())) for p in sorted(Path(d).glob("*.json"))]
        n = len(rows)
        print(f"## {Path(d).name} ({n} questions)\n")
        print("| behaviour | questions | share |\n|---|---:|---:|")
        for key in rows[0]:
            if key == "tool_calls":
                continue
            k = sum(r[key] for r in rows)
            print(f"| {key} | {k} | {k / n:.0%} |")
        print(f"| mean commands per question | {sum(r['tool_calls'] for r in rows) / n:.1f} | |\n")


if __name__ == "__main__":
    main(sys.argv[1:])
