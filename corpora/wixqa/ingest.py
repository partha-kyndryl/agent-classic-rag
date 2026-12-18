"""WixQA ingest: the day-1 corpus, the day-2 add/delete split and the question and gold records.

    python -m corpora.wixqa.ingest --out data/wixqa

reads data/wixqa/raw/ and writes corpus/, day2/, day2_manifest.json, selected_questions.json and gold.jsonl.
"""
import argparse
import ast
import json
import random
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from corpora.wixqa import schema


def _read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _slug(url: str) -> str:
    """The URL's last segment as a citable id: ASCII letters, digits and single dashes."""
    raw = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1].lower()
    ascii_ = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode()
    return re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9-]+", "-", ascii_)).strip("-")


def _docs(kb_rows, classify) -> list[dict]:
    slugs = Counter(_slug(r["url"]) for r in kb_rows)
    docs = []
    for r in kb_rows:
        slug = _slug(r["url"])
        if slugs[slug] > 1:
            slug = f"{slug}-{r['id'][:6]}"
        lines = r["contents"].split("\n")
        if lines[0] == r["title"]:
            lines = lines[1:]
        body = "\n\n".join(line.strip() for line in lines if line.strip())
        domain, subdomain = classify(r["title"], r["url"], r["article_type"])
        docs.append({"id": r["id"], "slug": slug, "rel": schema.doc_relpath(domain, subdomain, slug),
                     "text": schema.render_doc(title=r["title"], url=r["url"], article_type=r["article_type"],
                                               wix_id=r["id"], body=body)})
    return docs


def _components(gold_lists) -> list[list[str]]:
    """Connected components of docs linked by sharing a question's gold article (union-find)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for gold in gold_lists:
        for other in gold:
            parent[find(other)] = find(gold[0])
    groups = defaultdict(list)
    for x in parent:
        groups[find(x)].append(x)
    return [sorted(g) for g in groups.values()]


def _partition_docs(docs, gold_lists, seed) -> dict[str, str]:
    """doc id -> partition. Whole gold components go to day2_add, then day2_delete; the rest is stable."""
    rng = random.Random(seed)
    comps = _components(gold_lists)
    rng.shuffle(comps)
    where = {d: i for i, comp in enumerate(comps) for d in comp}
    questions_in = Counter(where[gold[0]] for gold in gold_lists)
    part_of, n_questions = {}, Counter()
    for i, comp in enumerate(comps):
        part = "day2_add" if n_questions["day2_add"] < 25 else \
            "day2_delete" if n_questions["day2_delete"] < 12 else "stable"
        n_questions[part] += questions_in[i]
        part_of.update({d: part for d in comp})
    gold_docs = Counter(part_of.values())
    pool = sorted(d["id"] for d in docs if d["id"] not in part_of)
    rng.shuffle(pool)
    for part in ("day2_add", "day2_delete"):
        need = round(schema.PARTITION_SHARE[part] * len(docs)) - gold_docs[part]
        if need < 0:
            raise ValueError(f"{part}: gold articles alone exceed its share; use a larger KB")
        part_of.update({d: part for d in pool[:need]})
        pool = pool[need:]
    part_of.update({d: "stable" for d in pool})
    return part_of


def build(kb_path, questions_path, out_root, classify, seed=0) -> dict:
    out_root = Path(out_root)
    docs = _docs(_read_jsonl(kb_path), classify)
    by_id = {d["id"]: d for d in docs}
    kept, skipped = [], []
    for row in _read_jsonl(questions_path):
        ids = row["article_ids"]
        gold = list(dict.fromkeys(ast.literal_eval(ids) if isinstance(ids, str) else ids))
        if not gold or any(g not in by_id for g in gold):
            skipped.append(row["question"])
        else:
            kept.append((row, gold))
    part_of = _partition_docs(docs, [gold for _, gold in kept], seed)

    selected, gold_rows = [], []
    for n, (row, gold) in enumerate(kept, 1):
        qid = f"wix-e-{n:03d}"
        selected.append(schema.question_record(qid, row["question"], n_articles=len(gold),
                                               partition=part_of[gold[0]]))
        gold_rows.append({"id": qid, "question": row["question"], "answer": row["answer"],
                          "evidence": [by_id[g]["slug"] for g in gold]})

    for sub in ("corpus", "day2"):
        shutil.rmtree(out_root / sub, ignore_errors=True)
    manifest = []
    for d in docs:
        part = part_of[d["id"]]
        dest = out_root / ("day2" if part == "day2_add" else "corpus") / d["rel"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(d["text"], encoding="utf-8")
        if part in ("day2_add", "day2_delete"):
            manifest.append({"op": "add" if part == "day2_add" else "delete", "path": d["rel"]})
    (out_root / "day2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_root / "selected_questions.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    (out_root / "gold.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in gold_rows), encoding="utf-8")

    docs_per = Counter(part_of.values())
    questions_per = Counter(q["bucket"] for q in selected)
    return {"docs": {p: docs_per[p] for p in schema.PARTITIONS},
            "questions": {p: questions_per[p] for p in schema.PARTITIONS}, "skipped": skipped}


def main(argv=None):
    from corpora.wixqa.taxonomy import classify  # imported here: the taxonomy is built separately

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/wixqa")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    stats = build(out / "raw/wix_kb_corpus/wix_kb_corpus.jsonl", out / "raw/wixqa_expertwritten/test.jsonl",
                  out, classify, seed=args.seed)
    for part in schema.PARTITIONS:
        print(f"{part}: {stats['docs'][part]} docs, {stats['questions'][part]} questions")
    print(f"skipped {len(stats['skipped'])} questions (gold article not in the KB)")
    for question in stats["skipped"]:
        print(f"  {question}")


if __name__ == "__main__":
    main()
