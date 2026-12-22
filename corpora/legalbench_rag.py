"""LegalBench-RAG-mini (github.com/zeroentropy-ai/legalbenchrag, MIT; data from its Dropbox link): 194
queries from each of CUAD, MAUD, ContractNLI and PrivacyQA, over the documents those queries use.

    python -m corpora.legalbench_rag --raw data/legalbench_rag/raw --out data/legalbench_rag

The mini selection is the repo's own (benchmark.py, MAX_TESTS_PER_BENCHMARK = 194, SORT_BY_DOCUMENT):
order queries by random.seed(first snippet's file path), keep the first 194. Layout corpus/<subset>/<slug>.md.
Gold: each answer snippet split by sentence, backed by its own document.
"""
import argparse
import json
import random
from pathlib import Path

from corpora import realworld

SUBSETS = ("cuad", "maud", "contractnli", "privacy_qa")
PER_SUBSET = 194


def mini(tests: list[dict]) -> list[dict]:
    if len(tests) <= PER_SUBSET:
        return list(tests)
    key = lambda t: (random.seed(t["snippets"][0]["file_path"]), random.random())[1]
    return sorted(tests, key=key)[:PER_SUBSET]


def names_document(query: str) -> bool:
    return query.lstrip().startswith("Consider") and ";" in query


def build(raw: Path, out: Path) -> dict:
    docs, questions, packets, doc_id = {}, [], [], {}
    for subset in SUBSETS:
        tests = mini(json.loads((raw / "benchmarks" / f"{subset}.json").read_text())["tests"])
        for n, t in enumerate(tests):
            for s in t["snippets"]:
                path = s["file_path"]
                if path not in doc_id:
                    doc_id[path] = f"{subset}-{realworld.slug(Path(path).stem)}"
                    text = (raw / "corpus" / path).read_text(encoding="utf-8", errors="replace")
                    docs[f"{subset}/{doc_id[path]}.md"] = realworld.render_doc(
                        {"title": Path(path).stem, "source_file": path}, text)
            qid = f"{subset}-{n:03d}"
            answers = [(s["answer"], [doc_id[s["file_path"]]]) for s in t["snippets"]]
            questions.append(realworld.question(qid, t["query"], tier=subset, answerable=True))
            packets.append(realworld.packet(qid, t["query"], answers, [doc_id[s["file_path"]] for s in t["snippets"]]))
    realworld.write_dataset(out, docs, questions, packets)
    return {"documents": len(docs), "questions": len(questions),
            "names_document": sum(names_document(q["question"]) for q in questions)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/legalbench_rag/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/legalbench_rag"))
    a = ap.parse_args()
    print(json.dumps(build(a.raw, a.out)))
