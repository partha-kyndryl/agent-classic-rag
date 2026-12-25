# Holyfield E9 at five corpus sizes (FinanceBench, 150 questions, run 2026-12-24)

Same 150 questions, same frozen E9, same judge at every size. Every size holds all 84 answer filings.
- 1/4x and 1/2x: the answer filings plus seeded random other FinanceBench filings (runs/financebench/corpus_q25|q50_filings.txt).
- 4x: plus the same 40 companies' other 10-K and 10-Q filings, 2014-2023, from EDGAR (same company, other period).
- 10x: plus 10-Ks of 397 peer companies in the same SIC industries, 2015-2023.
Distractors are converted to FinanceBench's page layout (corpora/edgar_distractors.py). Filing counts scale 4x and
10x; text scales 2.3x and 6.8x, because 10-Qs are shorter than 10-Ks.

| Size | Filings | Text vs 1x | Strict | Fact share | Cost | Median s | Sum of answer time | Calls/q | Declined | vs 1x (lost/gained, p) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1/4x | 92 | 0.24 | 118 | 0.816 | $4.63 | 9.0 | 24 min | 4.5 | 0 | 4/7, 0.55 |
| 1/2x | 183 | 0.49 | 115 | 0.802 | $4.91 | 9.4 | 25 min | 4.6 | 0 | 4/4, 1.00 |
| 1x | 366 | 1.00 | 115 | 0.799 | $4.94 | 11.2 | 41 min | 4.8 | 0 | - |
| 4x | 1,464 | 2.32 | 112 | 0.785 | $5.61 | 11.7 | 34 min | 5.0 | 2 | 6/3, 0.51 |
| 10x | 3,660 | 6.76 | 117 | 0.808 | $5.75 | 14.5 | 46 min | 5.0 | 0 | 2/4, 0.69 |

- No size differs from 1x beyond chance (exact McNemar on strict, all p > 0.5).
- The distractors were in play: at 4x and 10x, distractor files appeared in Holyfield's tool output on 143 and 145 of
  150 questions. It cited a distractor on 8 (4x) and 11 (10x) answers; 7 and 8 of those were correct (a later filing
  repeating the same figure).
- Cost rose 16% and median time 29% from 1x to 10x filings; there is no index to build or update at any size.

Tyson (not run at scale; projected): its FinanceBench setup cost about $36 at 1x, almost all of it per chunk of text
(contextual summaries and embeddings), so it scales with text: about $84 at 4x and $243 at 10x before answering a
question. Its answer cost per question would stay about level (fixed top-k); its accuracy at scale is not measured.
