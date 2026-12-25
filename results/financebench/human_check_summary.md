# Blind human check of the FinanceBench judge (Partha, 2026-12-24)

46 answers: 23 Holyfield E9 + 23 Tyson R3G (cache-fix run), 12 judge passes and 11 judge failures from each system,
declines left out, shuffled, system hidden (tmp/human_check/financebench_blind_check.xlsx, seed 20261224). The checker
did not open the key. They judged against the reference first, then checked doubtful references and doubtful readings
against the corpus; six verdicts were changed on that recheck (items 4, 11, 12, 17, 21 to correct; 46 to wrong).

| | Judge pass (24) | Judge fail (22) |
|---|---|---|
| Human: correct | 24 | 17 |
| Human: wrong | 0 | 5 |

- The judge never passed a wrong answer. It failed 17 correct ones: 9 of 11 for Holyfield, 8 of 11 for Tyson.
- The human found the reference itself wrong on 6 questions, e.g. 02419: the reference says Pfizer was spinning off
  Upjohn as of Q2 2023; the Q2 2023 10-Q calls it "the 2020 spin-off" of Pfizer's "former" business.
- Wrong, by the human: Holyfield 00499 (opposite verdict on capital intensity) and 01902 (named the largest category,
  Computing and Mobile Phones, whose revenue fell 7.3%; the question asks which performed best: Entertainment, +7.1%
  revenue, +9.0% comparable sales). Tyson 00517 (product/service split, not segments),
  01028 (countries, not regions), 07661 (gave only the FY2020 operating cash flow as restated in later 10-Ks, $173.1M,
  when the question asks for the cash flow statement's figure, $381.6M, and did not say it was a restatement).
- Underspecified questions: 02416 (Pfizer, "three main companies acquired ... in this 10K", no year) and 00601 ("What
  drove the reduction in SG&A ... in FY2023?", no company; the reference is Ulta, both systems answered Amcor correctly).
  The human credited a sound answer for any filing the question allows; the audit applies that rule to both systems,
  which brings the human check and the audit to 22 of 22 agreement on the failures.
- Scaled to each system's 35 judged failures (declines excluded): Holyfield 115 + 35 x 9/11 = 144, Tyson
  97 + 35 x 8/11 = 122. The audit gives 144 and 123 (00283, a third underspecified question outside the sample, credited to both by the same rule). Eleven answers per system is a small sample: a check on the audit.
