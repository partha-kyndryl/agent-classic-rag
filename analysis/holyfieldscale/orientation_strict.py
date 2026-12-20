"""Strict count of question-independent corpus inspections (ls/tree/find -type/wc/head of corpus
files, folder or suffix counts) in saved traces: no search, no reading of earlier results."""
import collections
import glob
import json
import re
import sys

PURE = re.compile(
    r"^\s*(ls(\s+-\w+)*\s+/corpus\S*(\s*\|\s*(head|wc)\b[^|]*)?"
    r"|tree\s+/corpus\S*.*|du\s.*?/corpus.*"
    r"|find\s+/corpus\S*\s+(-maxdepth\s+\d+\s+)?-type\s+[df]\s*(\|\s*(wc|head|sort|cut|awk)\b[^|]*)*"
    r"|wc\s+-[lc]\s+/corpus\S*|head\s+(-n\s*)?-?\d*\s*/corpus\S*\.\w+"
    r"|cat\s+/corpus/manifest\.json.*|file\s+/corpus.*)\s*$")
PY_ORIENT = re.compile(r"Counter\(\s*\w\.suffix|iterdir\(\)|os\.walk|len\(list\(")
PY_SEARCH = re.compile(r"re\.(search|findall|finditer|compile)|' in |\" in ")

for name, d in zip(sys.argv[1::2], sys.argv[2::2]):
    acts, qs, exec_s, tot_s = collections.Counter(), set(), 0.0, 0.0
    files = sorted(glob.glob(d + "/*.json"))
    for f in files:
        t = json.load(open(f))
        for s in t["steps"]:
            tot_s += s["latency_s"] + sum(e["elapsed_s"] for e in s["executions"])
            for e in s["executions"]:
                c = e["command"]
                segs = [c] if c.lstrip().startswith("python3") else [x for x in re.split(r"\n|;|&&", c) if x.strip()]
                for seg in segs:
                    is_py = seg.lstrip().startswith("python3")
                    if PURE.match(seg) or (is_py and PY_ORIENT.search(seg) and not PY_SEARCH.search(seg)):
                        acts[re.sub(r"\d+", "N", re.sub(r"\s+", " ", seg.strip()))[:80]] += 1
                        qs.add(f)
                        exec_s += e["elapsed_s"] / len(segs)
    print(f"{name}: pure-orientation actions in {len(qs)} of {len(files)} questions, {sum(acts.values())} actions, "
          f"command time {exec_s:.1f}s of {tot_s:.0f}s total")
    for a, n in acts.most_common(10):
        print(f"   {n:3}  {a}")
