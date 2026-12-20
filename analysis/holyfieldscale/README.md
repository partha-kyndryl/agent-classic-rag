# HolyfieldScale evidence (2026-12-18 and 2026-12-19)

Holyfield (agent with a shell over files) against Tyson R3G (contextual chunks, guides, reranker) on a real Hugging Face corpus: **WixQA** (`Wix/WixQA`, MIT). It has 6,221 help-center articles in 9 domains and 76 subdomains (`corpora/wixqa/`), and 200 expert-written questions. The answer model is `us.openai.gpt-6.2-sol` and the judge is gpt-oss-120b. Everything below is **development evidence**: E6 and E7 were built after seeing these results. WixQA's *Simulated* split has not been opened; it is reserved for the final test of a frozen system.

## Where things are

| Path | What |
|---|---|
| `results/wixqa/raw/*.jsonl` | One answer record per question per run (day 1: 200 questions on 5,599 docs; day 2: 78 questions on 5,910 docs) |
| `results/wixqa/*_scores.csv`, `*_summary.md` | Judge scores per run |
| `results/wixqa/per_question.csv` | One row per question per run: system, rung, guides, correct, fact share, cost, tokens (cache split recorded from day 2 on), seconds, steps |
| `results/wixqa/day2_state.json`, `day2_ids.txt` | Day-2 sync cost per system; the 78 re-asked questions (38 affected plus 40 stable controls) |
| `results/raw/test_holyfield_E7*`, `results/test_E7*` | E7 and E7-nonotes on EntLORE's 48 test questions |
| `results/raw/test_holyfield_E5-mesh*`, `fresh_*` | Earlier 20-domain mesh run and document-update runs (frontier model) |
| `results/field_notes/<corpus>/run{1,2,3}/` | The three field-note generations per corpus, with profile, sample and self-test (`generation.json`) and `compare.json`. Run 1 is frozen in `agent_exec/field_notes/` |
| `results/traces/*.tar.gz` | Every trace from these runs. Extract at the repo root (`tar xzf results/traces/<run>.tar.gz`) to restore the `runs/...` paths that the records' `trace_path` names |

Rebuild the WixQA data with `python -m corpora.wixqa.ingest --out data/wixqa` (deterministic; `data/` is not committed).

## Scripts (no model calls)

| Script | Answers |
|---|---|
| `wixqa_per_question.py` | Builds `per_question.csv` from raw records and scores |
| `gold_coverage.py` | How much of each gold article each system put in front of the model |
| `replay_truncation.py` | Whether the 16k-character output cap hid gold articles (re-runs truncated commands uncapped in the sandbox) |
| `wixqa_trace_counts.py` | What the agent did per question: guides used, sweeps, narrowing, repeat searches |
| `orientation.py`, `orientation_strict.py` | Whether repeated exploration (work that would be the same for any question) is a real cost |

## Results

**WixQA day 1 (200 questions):**

| | Fact share | Fully correct | $ per question | Median s | p95 s | Gold-article paragraphs seen |
|---|---|---|---|---|---|---|
| R3G | 0.747 | 72 | 0.116 | 20.0 | 30.7 | 91% |
| E6 (E5 plus read answering articles in full; diagnostic) | 0.722 | 70 | 0.038 | 16.4 | 25.0 | 81% |
| E7 (plain skill plus field notes) | 0.718 | 67 | 0.025 | 9.6 | 24.7 | 80% |
| E7-nonotes (plain skill; the new base) | 0.706 | 59 | 0.031 | 10.8 | 21.8 | 78% |
| E5 | 0.699 | 64 | 0.037 | 17.6 | 26.9 | 68% |
| E5-noguides | 0.685 | 60 | 0.031 | 16.4 | | |
| Closed-book (no corpus) | 0.322 | 17 | 0.002 | 2.7 | | |

**Paired comparisons:**
- E7-nonotes against R3G: −4.1 points of fact share (p = 0.005); fully correct 9 against 22 (p = 0.03).
- E7-nonotes against E5: +0.7 points (p = 0.66).

**EntLORE test (48 questions):**

| | Fully correct | Fact share |
|---|---|---|
| E5 | 28 | 0.683 |
| E7-nonotes | 28 | 0.708 |
| E7 | 24 | 0.613 |
| R3G | 24 | 0.593 |

**E7 against its pre-registered thresholds** (`docs/e7_preregistration.md`): it failed on EntLORE (24, threshold 26) and on WixQA (0.718, threshold 0.727). It passed on cost. The field notes hurt on EntLORE (−9.4 points against E7-nonotes, p = 0.01) and did not help on WixQA. Decision: drop the notes; the plain skill (E7-nonotes) is the new base.

**Why R3G leads on WixQA:** how much of the right article reaches the model. 76% of Wix articles fit in one R3G chunk, so R3G usually shows the whole article. E5's skill, tuned on EntLORE, prints only matched paragraphs, and missed procedure steps cost facts. Ruled out: retrieval misses (gold article cited 65% against 70%) and the output cap (it hid a gold article entirely in 5 of 200 questions).

**Day 2 (622 articles added, 311 deleted):**
- Both systems answer from the new articles straight away. Fully correct on the 26 affected questions rose from 6 to 16 (E5) and from 6 to 18 (R3G).
- Neither abstains when a question's only gold article was deleted (3 of 12 still fully correct for each; no citations of deleted documents).
- Keeping up: E5 $0 and 0.03 s; R3G $0.14 and 230 s.

**Repeated exploration** (E7-nonotes traces, EntLORE 48 and WixQA 200): question-independent actions are 0.5% (EntLORE) and 0.2% (WixQA) of time. Even with every step that contains one counted whole, the most is about 4% (EntLORE) and about 9% (WixQA). The 20-label hand-check found the labeller over-counts orientation. Not a problem; no tools built.

## Known harness bug (not fixed)

On WixQA, 2 to 5 questions per agent run (1–2.5%) end in `ValidationException: ... toolUse.input is invalid`. Bedrock rejects a tool call that the harness echoes back. Never seen on EntLORE or on R3G. A few more errors are `docker rm` timeouts. Both kinds are scored as failures, as recorded. Leaving errored questions out raises each agent's fact share by 0.7 to 1.8 points. E7-nonotes against R3G on the 195 clean questions: −3.2 points. Fix before the final test.
