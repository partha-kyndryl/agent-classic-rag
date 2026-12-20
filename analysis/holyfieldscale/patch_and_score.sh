export HOLYFIELD_DATASET=wixqa
R=results/wixqa
for spec in day1:E5 day1:E5-noguides day1:E6 day1:E7 day1:E7-nonotes day2:E5; do
  d=${spec%%:*}; k=${spec#*:}
  python3 - "$R/raw/${d}_holyfield_${k}_gpt62sol.jsonl" "$R/raw/${d}_holyfield_${k}_crashrerun_gpt62sol.jsonl" "$R/raw/${d}_holyfield_${k}_fixed_gpt62sol.jsonl" <<'PY'
import json, sys
new = {r["question_id"]: l for l in open(sys.argv[2]) for r in [json.loads(l)]}
out = [new.get(json.loads(l)["question_id"], l) for l in open(sys.argv[1])]
open(sys.argv[3], "w").writelines(out); print(sys.argv[3], len(out), "replaced", len(new))
PY
  .venv/bin/python -m evaluation.score --results $R/raw/${d}_holyfield_${k}_fixed_gpt62sol.jsonl --split test --out $R/${d}_${k}_fixed_scores.csv --summary $R/${d}_${k}_fixed_summary.md > runs/wixqa/score_${d}_${k}_fixed.log 2>&1
  echo "$spec score exit $?"
done
