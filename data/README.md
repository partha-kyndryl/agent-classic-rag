# Data

## EntLORE

Download the dataset and place (or symlink) it at `data/entlore/`:

```
git clone https://huggingface.co/datasets/Akrin-scitix/EntLORE data/entlore
```

Expected layout (see `data/entlore/SCHEMA.md`):

```
data/entlore/
  corpus/{knowledge_base,reports,faults}/*.md   # 794 + 1194 + 353 markdown docs
  corpus/manifest.json
  questions.json
  golden_packets.jsonl
```

`data/entlore` is gitignored: never commit the dataset or anything derived from its gold
answers/evidence pointers (`golden_packets.jsonl`).

### Licence

EntLORE is released under **CC BY-NC-SA 4.0**. If you reuse or redistribute it (or derivatives),
you must give attribution to the original authors, use it non-commercially, and share any
derivative under the same licence. Do not redistribute the corpus as part of any future
open-source spin-off of this project without re-checking those terms.

## Question selection

`python -m common.select` reads `data/entlore/golden_packets.jsonl`, buckets each question by
how many custodians (`knowledge_base`/`reports`/`incidents`) its gold evidence touches and by
tier/answerability, samples per `config/experiment.yaml`'s `selection` block with
`random.Random(seed)`, splits each bucket ~50/50 into `dev`/`test` (stratified by tier), and
writes the result to `data/selected_questions.json`. Only `id`, `question`, `tier`, `bucket`,
`split` are kept — no gold answers or evidence pointers ever leave `golden_packets.jsonl`.

Buckets:

- `cross` — gold evidence spans more than one custodian (all such questions are kept).
- `l2_single` / `l1` / `l3_single` — answerable, single-custodian, by tier.
- `unanswerable_single` — verified-unanswerable, single-custodian.

**Known discrepancy:** on the currently downloaded dataset, the `cross` bucket (gold evidence
spanning >1 custodian, per `required_facts[].required_evidence` in `golden_packets.jsonl`) has
44 questions, not the 48 noted in `config/experiment.yaml`'s comment and asserted in
`tests/contract/test_questions.py::test_selection_is_deterministic_and_matches_bucket_sizes`.
This was checked thoroughly (manifest vs. folder genre, duplicate doc ids across custodians,
`evidence_policy.supporting/forbidden/invalid`, `_provenance`, `question_slots`) and 44 is what
the literal selection rule in `tmp/tasks/T0-claude.md` produces against this exact corpus
snapshot. Flagging for the lead rather than changing the rule or the test.
