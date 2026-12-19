# E7 field notes: generation and stability

Generated 2026-12-19 with `python -m agent_exec.fieldnotes --runs 3` on gpt-6.2-sol. WixQA notes come from the day-1 corpus (5,599 docs). Run 1 of each corpus is frozen in `agent_exec/field_notes/<corpus>/`, with its sha256 in the config, before any E7 run.

| | EntLORE (2,341 docs) | WixQA (5,599 docs) |
|---|---|---|
| Cost per generation | $0.156–0.167 | $0.131–0.159 |
| Exploration commands | 6, 6, 6 | 6, 5, 6 |
| Self-test: source document found | 4/5, 4/5, 5/5 | 5/5, 5/5, 5/5 |
| Words | 722, 724, 668 | 648, 670, 703 |
| **Committed measure:** line similarity, mean of 3 pairs | 0.419 | 0.403 |
| Supplementary: word-set Jaccard, whole notes | 0.40–0.42 | 0.35–0.43 |
| Supplementary: word-set Jaccard, "How to search it" | 0.26–0.28 | 0.21–0.28 |

- **Wording varies; substance holds.** On the committed line measure most sections score 0.0: the runs say the same things in different words. Every one of the six generations tells the agent to read short documents in full ("Read short hits end to end", "Read short candidates in full", "Read short records in full; for long files, use headings to locate and read the relevant section").
- **Leak check.** The notes contain no proper noun from any test gold answer. The self-test questions name people and projects that recur across EntLORE (for example Wynfell, which appears in 135 documents and is 1 of 14 items in one test answer). The generator never saw a test question.
- **One line in the frozen WixQA notes may work against completeness:** "don't turn a narrow availability or behavior question into a full tutorial". It stays as written.
