set -e
export HOLYFIELD_DATASET=wixqa
run() { .venv/bin/python -m evaluation.run --system-module agent_exec.system --rung $1 --split test --ids $2 --answer-model us.openai.gpt-6.2-sol --out results/wixqa/raw/$3_holyfield_$1_crashrerun_gpt62sol.jsonl; }
run E5 wix-e-002,wix-e-033,wix-e-087,wix-e-156 day1
run E5-noguides wix-e-054,wix-e-075,wix-e-086 day1
run E6 wix-e-033,wix-e-189 day1
run E7 wix-e-022,wix-e-046,wix-e-048,wix-e-081 day1
run E7-nonotes wix-e-026,wix-e-022,wix-e-031,wix-e-172,wix-e-179 day1
