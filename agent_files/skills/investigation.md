# Cross-custodian investigation routine

1. Call `list_custodians()` and decide which custodian(s) plausibly hold the answer.
2. `search()` each relevant custodian for the question's key terms (names, systems,
   dates, component identifiers).
3. `read_document()` the paragraphs around each match, not just the matching line - the
   fact you need is often one heading above or below the match.
4. If a result names a person, system, or incident that belongs to another custodian,
   search that custodian too before answering.
5. Keep searching while the evidence is incomplete or contradictory; don't stop at the
   first plausible paragraph.
6. Only cite `doc_id#pN` paragraphs you actually read with `read_document`.
7. If, after investigating, the evidence still does not support an answer, reply exactly
   `INSUFFICIENT_EVIDENCE` rather than guessing.
