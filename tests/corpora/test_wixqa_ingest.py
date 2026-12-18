"""WixQA ingest on a synthetic KB: the day-1 corpus, the day-2 split and the question and gold records."""
import json
from pathlib import Path

from corpora.wixqa import ingest, schema

N_DOCS = 400
MISSING = "nope000000"  # a KB id no article has


def _classify(title, url, article_type):
    return "commerce", "wix_stores"


def _id(i):
    return f"id{i:04d}abcdef"


def _article(i):
    return {"id": _id(i), "url": f"https://support.wix.com/en/article/doc-{i}", "title": f"Doc {i}",
            "contents": f"Doc {i}\nFirst line of doc {i}.\n\nSecond paragraph of doc {i}.",
            "article_type": "article"}


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _questions():
    rows = [{"question": f"Q{i}?", "answer": f"A{i}.", "article_ids": [_id(i)]} for i in range(50)]
    rows.append({"question": "Chain?", "answer": "A.", "article_ids": [_id(50), _id(51)]})
    rows.append({"question": "Chain 2?", "answer": "A.", "article_ids": str([_id(51), _id(52)])})
    rows.append({"question": "Missing?", "answer": "A.", "article_ids": [_id(53), MISSING]})
    return rows


def _build(tmp_path, name, seed=0):
    kb = _jsonl(tmp_path / "kb.jsonl", [_article(i) for i in range(N_DOCS)])
    qs = _jsonl(tmp_path / "q.jsonl", _questions())
    out = tmp_path / name
    return out, ingest.build(kb, qs, out, _classify, seed=seed)


def _files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _rels(root):
    return {p.relative_to(root).as_posix() for p in root.rglob("*.md")}


def _manifest(out):
    return json.loads((out / "day2_manifest.json").read_text())


def test_same_seed_gives_byte_identical_output(tmp_path):
    a, _ = _build(tmp_path, "a", seed=0)
    b, _ = _build(tmp_path, "b", seed=0)
    assert _files(a) == _files(b)


def test_different_seed_gives_a_different_partition(tmp_path):
    a, _ = _build(tmp_path, "a", seed=0)
    b, _ = _build(tmp_path, "b", seed=1)
    assert _manifest(a) != _manifest(b)


def test_partition_sizes_are_the_shares_and_every_doc_is_held_once(tmp_path):
    out, _ = _build(tmp_path, "out")
    manifest = _manifest(out)
    adds = {c["path"] for c in manifest if c["op"] == "add"}
    dels = {c["path"] for c in manifest if c["op"] == "delete"}
    day2, corpus = _rels(out / "day2"), _rels(out / "corpus")
    assert abs(len(adds) - round(schema.PARTITION_SHARE["day2_add"] * N_DOCS)) <= 1
    assert abs(len(dels) - round(schema.PARTITION_SHARE["day2_delete"] * N_DOCS)) <= 1
    assert abs((len(corpus) - len(dels)) - round(schema.PARTITION_SHARE["stable"] * N_DOCS)) <= 1
    assert day2 == adds and dels <= corpus
    assert day2.isdisjoint(corpus) and len(day2) + len(corpus) == N_DOCS


def test_questions_keep_gold_docs_together_and_match_their_bucket(tmp_path):
    out, _ = _build(tmp_path, "out")
    part_of = {Path(c["path"]).stem: ("day2_add" if c["op"] == "add" else "day2_delete")
               for c in _manifest(out)}
    selected = json.loads((out / "selected_questions.json").read_text())
    gold = [json.loads(line) for line in (out / "gold.jsonl").read_text().splitlines()]
    assert [q["id"] for q in selected] == [f"wix-e-{n:03d}" for n in range(1, 53)]
    assert [g["id"] for g in gold] == [q["id"] for q in selected]
    for q, g in zip(selected, gold):
        parts = {part_of.get(slug, "stable") for slug in g["evidence"]}
        assert len(parts) == 1 and q["bucket"] == parts.pop()
        assert q["tier"] == f"{len(g['evidence'])}doc"
    chain = [q["bucket"] for q in selected if q["question"].startswith("Chain")]
    assert len(chain) == 2 and len(set(chain)) == 1
    buckets = [q["bucket"] for q in selected]
    assert buckets.count("day2_add") >= 25 and buckets.count("day2_delete") >= 12


def test_missing_gold_questions_are_skipped_and_counted(tmp_path):
    out, stats = _build(tmp_path, "out")
    assert stats["skipped"] == ["Missing?"]
    assert "Missing?" not in (out / "gold.jsonl").read_text()


def test_layouts_validate_and_manifest_points_into_them(tmp_path):
    out, _ = _build(tmp_path, "out")
    assert schema.validate_layout(out / "corpus") == []
    assert schema.validate_layout(out / "day2") == []
    manifest = _manifest(out)
    assert schema.validate_manifest(manifest) == []
    assert all((out / "corpus" / c["path"]).exists() for c in manifest if c["op"] == "delete")
    assert all((out / "day2" / c["path"]).exists() for c in manifest if c["op"] == "add")


def test_slug_collisions_get_a_wix_id_suffix_and_paragraphs_split(tmp_path):
    kb = _jsonl(tmp_path / "kb.jsonl", [
        {"id": "aaaaaa111", "url": "https://support.wix.com/en/article/a/shared", "title": "First",
         "contents": "First\nline one\nline two\n\n  \nline three", "article_type": "article"},
        {"id": "bbbbbb222", "url": "https://support.wix.com/en/article/b/SHARED", "title": "Second",
         "contents": "Second body", "article_type": "article"},
    ])
    qs = _jsonl(tmp_path / "q.jsonl", [])
    out = tmp_path / "out"
    ingest.build(kb, qs, out, _classify)
    assert _rels(out / "corpus") == {"commerce/wix_stores/shared-aaaaaa.md", "commerce/wix_stores/shared-bbbbbb.md"}
    _, body = schema.parse_doc((out / "corpus/commerce/wix_stores/shared-aaaaaa.md").read_text())
    assert body == "# First\n\nline one\n\nline two\n\nline three"


def test_slugs_are_citable_ascii_ids():
    from common.records import CITATION_RE
    from corpora.wixqa.ingest import _slug
    for url, want in (("https://x/en/article/connecting\xa0skrill-wallet", "connecting-skrill-wallet"),
                      ("https://x/a/displaying-360°-videos", "displaying-360-videos"),
                      ("https://x/a/lei-geral-de-proteção-de-dados", "lei-geral-de-protecao-de-dados"),
                      ("https://x/a/one-click\ufeff", "one-click"),
                      ("https://x/a/Adding-Products/", "adding-products")):
        assert _slug(url) == want and CITATION_RE.match(f"{want}#p3")
