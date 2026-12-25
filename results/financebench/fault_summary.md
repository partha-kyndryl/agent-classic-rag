# Fault experiment: a parser that drops table rows (FinanceBench, run 2026-12-24)

Fault: every line with two or more numeric cells removed from all page files of the evidence filings behind 30 seeded
questions (evaluation/fault.py, n=30, seed 92): 26 filings, 1,056 files, 14,816 lines. Each system was synced to the
faulted corpus, answered the 30 questions, then the corpus was restored and each system synced back.
Clean = the same questions in the main FinanceBench runs (E9; Tyson R3G with the cache fix). Verdicts on changed
answers are mine, by hand.

| | Holyfield E9 | Tyson R3G |
|---|---|---|
| Strict, clean | 23/30 | 16/30 |
| Strict, faulted | 19/30 | 14/30 |
| Declined, clean -> faulted | 0 -> 4 | 5 -> 8 |
| Lost, real | 3 (00605, 00711, 10130: all declines) | 3 (00711, 00724: declines; 00288: switched to the cash-including-restricted row, labelled as such) |
| Changed by the judge only | 07661 (same figures, marked wrong) | 01077 (same answer, marked right) |
| Wrong number given without warning | 0 | 0 |
| Sync to the faulted corpus | 0.02 s, $0 | 1,584 s (26 min), $0.62 (1,056 files re-chunked and re-embedded) |
| Sync back after the fix | 0.02 s, $0 | 10 s, $0 (embeddings of the original text were still cached) |
| Answer cost, 30 questions | $1.30 | $2.79 |

Both systems failed safe: when the rows they needed were gone, they declined or used another labelled row. Neither
invented a figure. Tyson's index had to follow the fault in and out; Holyfield reads the files as they are, so the
fault and the fix reach it the moment the files change. A fix that brings new text (not a revert) would cost Tyson
about what the fault did, since its embedding cache would not hold the new chunks.
