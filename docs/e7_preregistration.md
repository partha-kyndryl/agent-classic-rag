# E7 pre-registration: field notes instead of corpus tactics

Committed 2026-12-19, before any field notes are generated and before any E7 run.
E7 was developed **after** seeing results on both EntLORE and WixQA, and is reported as such.

## What E7 is

- **E7:** a skill with nothing corpus-specific (`agent_exec/skills/E7.md`), plus field notes the model writes about the corpus before any question (`agent_exec/fieldnotes.py`). No custodian guides.
- **E7-nonotes:** the same skill with no notes and no guides.
- **Notes:**
  - Built from a deterministic profile and a stratified sample that covers every folder, file type and length band.
  - The model then explores the corpus (about 10 commands), writes notes and 5 self-test questions, self-tests the notes and revises them.
  - Sample questions come only from that self-test. WixQA's *Simulated* split is not opened; it is reserved for the final test.
- **Freezing:** notes are generated 3 times per corpus. Run 1 is used for scoring. How much the three differ is reported. Run 1 is frozen with its sha256 in the config before any E7 run, and the system refuses notes that differ from the hash.
- **Model:** `us.openai.gpt-6.2-sol` for exploration and answering. The judge and scoring are unchanged.
- **E6** (E5 plus "read the answering articles in full") is a diagnostic only. It is reported, not shipped.

## Baselines (gpt-6.2-sol, already measured)

| Corpus | Questions | E5 correct | E5 fact share | R3G correct | R3G fact share |
|---|---|---|---|---|---|
| EntLORE test | 48 | 28 | 0.683 | 24 | 0.593 |
| WixQA day 1 (5,599 docs) | 200 | 64 | 0.699 | 72 | 0.747 |

## Pass/fail thresholds

1. **EntLORE (test, 48 questions):** E7 passes if it gets **at least 26 of 48 fully correct**, no more than 2 below E5.
2. **WixQA (day 1, 200 questions, day-1 corpus):** E7 passes if both hold:
   - its mean fact share is **at least 0.727**, within 2 points of R3G;
   - it beats E5's 0.699 on the same 200 questions, with a paired sign-flip permutation **p < 0.05**.
3. **The claim** "the model works out each corpus's tactics itself" is made only if E7 passes **both** 1 and 2. If it passes only one, the report says which, and says that the notes did not generalise.
4. **Notes ablation** (E7 against E7-nonotes, on EntLORE's 48 and on the 50 WixQA questions below):
   - Predicted direction: E7 at least matches E7-nonotes on both corpora.
   - "The notes help" is claimed only if E7's fact share is at least **+0.03** above E7-nonotes on **both** corpora.
   - No significance claim: the samples are small.
5. **Cost:** E7 on WixQA must cost **no more than $0.058 a question** (half of R3G's $0.116) for the cost advantage to be claimed.
6. **Notes stability:** pairwise line similarity of the 3 generations, overall and per section, is reported. There is no pass/fail.
7. **Stop rule:** if projected cumulative spend passes **$110**, stop and report.

## WixQA ablation sample (seed 0, 50 of the 200)

`random.Random(0).sample(sorted(ids), 50)`:

wix-e-001,wix-e-004,wix-e-011,wix-e-016,wix-e-019,wix-e-024,wix-e-025,wix-e-026,wix-e-036,wix-e-038,wix-e-053,wix-e-056,wix-e-063,wix-e-065,wix-e-067,wix-e-073,wix-e-078,wix-e-080,wix-e-081,wix-e-085,wix-e-086,wix-e-091,wix-e-092,wix-e-099,wix-e-103,wix-e-104,wix-e-108,wix-e-112,wix-e-114,wix-e-121,wix-e-123,wix-e-125,wix-e-127,wix-e-130,wix-e-131,wix-e-134,wix-e-137,wix-e-141,wix-e-142,wix-e-144,wix-e-150,wix-e-155,wix-e-157,wix-e-159,wix-e-164,wix-e-176,wix-e-186,wix-e-191,wix-e-195,wix-e-196
