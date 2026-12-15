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

- `cross` — gold evidence spans more than one custodian (all such questions are kept; 44 on the
  current dataset: 40 answerable + 4 unanswerable).
- `l2_single` / `l1` / `l3_single` — answerable, single-custodian, by tier.
- `unanswerable_single` — verified-unanswerable, single-custodian.
