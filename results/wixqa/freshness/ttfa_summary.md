# Time to Fresh Answer, WixQA day-2 corpus (run 2026-12-24)

Edits and expected answers: mutations_ttfa.yaml, expected_answers.md (sha256 logged before the run). Raw answers: ttfa_*_gpt62sol.jsonl.
Time to Fresh Answer = sync wall time + the post-edit answer's latency. Verdicts are mine, by hand, against expected_answers.md.

## tyson_R3G

| Edit | Sync s | Sync $ | Answer s | Time to Fresh Answer s | Harness fresh_ok | My verdict |
|---|---|---|---|---|---|---|
| F01-billing-label | 4.5 | 0.0001 | 15.5 | 20.0 | True | fresh |
| F02-workspace-label | 3.4 | 0.0001 | 17.3 | 20.7 | False | fresh (also names the old label as a fallback) |
| F03-cache-label | 3.2 | 0.0001 | 21.8 | 25.1 | False | stale: still 'Clear data' |
| F04-font-size-limit | 5.2 | 0.0003 | 22.3 | 27.5 | False | missed: drops the size range |
| F05-email-upgrade-label | 4.5 | 0.0001 | 16.3 | 20.8 | True | fresh |
| F06-refund-confirm-label | 4.5 | 0.0001 | 16.3 | 20.8 | True | fresh |
| F07-provider-label | 4.7 | 0.0001 | 25.1 | 29.8 | True | fresh |
| F08-uk-requirement | 6.1 | 0.0007 | 25.1 | 31.2 | False | missed: no VAT certificate |
| F09-canada-card-fee | 5.6 | 0.0005 | 23.4 | 29.0 | True | fresh |
| F10-inventory-label | 4.6 | 0.0001 | 26.1 | 30.6 | True | fresh |

Fresh 7/10. Median sync 4.5 s (max 6.1); median time to fresh answer 26.3 s. Sync cost $0.0022; 20 answers $1.07.

## holyfield_E9

| Edit | Sync s | Sync $ | Answer s | Time to Fresh Answer s | Harness fresh_ok | My verdict |
|---|---|---|---|---|---|---|
| F01-billing-label | 0.0 | 0.0000 | 7.9 | 7.9 | True | fresh |
| F02-workspace-label | 0.0 | 0.0000 | 10.7 | 10.7 | True | fresh |
| F03-cache-label | 0.0 | 0.0000 | 7.2 | 7.2 | False | missed: says 'confirm', no label |
| F04-font-size-limit | 0.0 | 0.0000 | 9.0 | 9.0 | False | stale: 999 (another article still says 6 and 999) |
| F05-email-upgrade-label | 0.0 | 0.0000 | 10.0 | 10.0 | True | fresh |
| F06-refund-confirm-label | 0.0 | 0.0000 | 6.7 | 6.7 | True | fresh |
| F07-provider-label | 0.0 | 0.0000 | 15.7 | 15.7 | True | fresh |
| F08-uk-requirement | 0.0 | 0.0000 | 11.8 | 11.8 | False | missed: no VAT certificate |
| F09-canada-card-fee | 0.0 | 0.0000 | 14.4 | 14.4 | True | fresh |
| F10-inventory-label | 0.0 | 0.0000 | 19.0 | 19.0 | True | fresh |

Fresh 7/10. Median sync 0.0 s (max 0.0); median time to fresh answer 10.4 s. Sync cost $0.0000; 20 answers $0.55.
