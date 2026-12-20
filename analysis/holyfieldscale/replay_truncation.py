"""Re-run every truncated E5 day-1 command uncapped on the day-1 corpus; report gold docs hidden by the cut."""
import csv, glob, json, re, sys
sys.path.insert(0, ".")
from agent_exec.sandbox import DockerSandbox
gold = {json.loads(l)["id"]: set(json.loads(l)["required_facts"][0]["required_evidence"]) for l in open("data/wixqa/golden_packets.jsonl")}
sc = {r["question_id"]: r for r in csv.DictReader(open("results/wixqa/day1_E5_scores.csv"))}
r3 = {r["question_id"]: r for r in csv.DictReader(open("results/wixqa/day1_R3G_scores.csv"))}
out = []
with DockerSandbox("data/wixqa/corpus", "runs/wixqa/guides", max_output_chars=10**8) as sb:
    for f in sorted(glob.glob("runs/wixqa/traces/holyfield/day1_holyfield_E5_gpt62sol-*/*.json")):
        q = f.split("/")[-1][:-5]; t = json.load(open(f))
        seen_vis, hidden = "", set()
        for s in t["steps"]:
            for e in s["executions"]:
                seen_vis += e["stdout"]
                if "[TRUNCATED" in e["stdout"]:
                    full = sb.run(e["command"]).stdout
                    head, tail = e["stdout"].split("\n... [TRUNCATED")[0], e["stdout"].split("chars] ...\n")[-1]
                    middle = full[len(head):len(full) - len(tail)]
                    hidden |= {g for g in gold[q] if g in middle}
        never_seen = {g for g in hidden if g not in seen_vis}
        out.append({"q": q, "e5": sc[q]["correct"], "r3g": r3[q]["correct"], "e5_partial": sc[q]["partial"],
                    "gold_hidden_somewhere": len(hidden), "gold_never_visible": len(never_seen), "n_gold": len(gold[q])})
json.dump(out, open("runs/analysis/replay_truncation.json", "w"))
lost = [o for o in out if o["r3g"] == "1" and o["e5"] == "0"]
won = [o for o in out if o["e5"] == "1" and o["r3g"] == "0"]
for name, grp in (("all", out), ("R3G-only wins", lost), ("E5-only wins", won)):
    print(f"{name}: {len(grp)} q | gold doc hidden in a cut: {sum(o['gold_hidden_somewhere'] > 0 for o in grp)} | gold doc NEVER visible to E5 because of cuts: {sum(o['gold_never_visible'] > 0 for o in grp)}")
