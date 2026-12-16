import asyncio

import pytest

from common.corpus import paragraphs
from agent_files.mcp.custodian import build_server, read_document, resolve_doc_path, search


def test_traversal_and_out_of_root_rejected(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    with pytest.raises(ValueError):
        resolve_doc_path(kb_root, "../reports/rpt_b")
    with pytest.raises(ValueError):
        resolve_doc_path(kb_root, "/etc/passwd")
    with pytest.raises(ValueError):
        resolve_doc_path(kb_root, "does_not_exist")


def test_custodian_cannot_read_another_custodians_file(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    # kb_doc_c exists, but only under faults/, not under knowledge_base/
    with pytest.raises(ValueError):
        resolve_doc_path(kb_root, "kb_doc_c")
    with pytest.raises(ValueError):
        read_document(kb_root, "kb_doc_c")


def test_search_finds_a_term_with_rg(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    results = search(kb_root, "postgres")
    assert any(r["doc_id"] == "kb_doc_a" for r in results)
    assert all("doc_id" in r and "paragraph" in r and "snippet" in r for r in results)


def test_search_rejects_other_custodians_content(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    assert search(kb_root, "Responders") == []


def test_read_document_labels_match_paragraphs(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    text = (kb_root / "kb_doc_a.md").read_text()
    expected = paragraphs(text)
    labeled = read_document(kb_root, "kb_doc_a")
    assert labeled == [f"[kb_doc_a#p{i}] {p}" for i, p in enumerate(expected)]


def test_read_document_start_paragraph_is_0_indexed(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    labeled = read_document(kb_root, "kb_doc_a", start_paragraph=1)
    assert labeled[0].startswith("[kb_doc_a#p1]")


def test_search_paragraph_index_points_at_the_matched_paragraph(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    text = (kb_root / "kb_doc_a.md").read_text()
    paras = paragraphs(text)
    results = search(kb_root, "postgres")
    hit = next(r for r in results if r["doc_id"] == "kb_doc_a")
    assert "postgres" in paras[hit["paragraph"]].lower()


def test_compact_search_caps_hits_but_reports_total_and_short_snippets(tmp_path):
    root = tmp_path / "kb"
    root.mkdir()
    # 15 paragraphs that all match "needle", each far longer than a 160-char snippet.
    paras = [f"padding before {'x' * 200} needle {'y' * 200} padding after p{i}" for i in range(15)]
    (root / "many.md").write_text("\n\n".join(paras))

    compact = search(root, "needle", max_results=10, compact=True)

    assert compact["total_hits"] == 15
    assert len(compact["hits"]) == 10
    assert compact["hint"] == "narrow the pattern"
    for hit in compact["hits"]:
        assert len(hit["snippet"]) <= 160
        assert "needle" in hit["snippet"]


def test_compact_search_caps_max_results_at_10_even_when_caller_asks_for_more(tmp_path):
    root = tmp_path / "kb"
    root.mkdir()
    paras = [f"needle p{i}" for i in range(15)]
    (root / "many.md").write_text("\n\n".join(paras))

    compact = search(root, "needle", max_results=20, compact=True)

    assert compact["total_hits"] == 15
    assert len(compact["hits"]) == 10


def test_compact_search_allows_fewer_than_10_results(tmp_path):
    root = tmp_path / "kb"
    root.mkdir()
    paras = [f"needle p{i}" for i in range(15)]
    (root / "many.md").write_text("\n\n".join(paras))

    compact = search(root, "needle", max_results=3, compact=True)

    assert compact["total_hits"] == 15
    assert len(compact["hits"]) == 3


def test_compact_search_has_no_hint_when_every_hit_is_returned(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    compact = search(kb_root, "postgres", compact=True)
    assert compact["total_hits"] == len(compact["hits"])
    assert "hint" not in compact


def test_compact_server_declares_a_max_results_default_of_10(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    compact_default = asyncio.run(build_server("kb", kb_root, compact=True).list_tools())
    plain_default = asyncio.run(build_server("kb", kb_root, compact=False).list_tools())

    search_tool_compact = next(t for t in compact_default if t.name == "search")
    search_tool_plain = next(t for t in plain_default if t.name == "search")
    assert search_tool_compact.input_schema["properties"]["max_results"]["default"] == 10
    assert search_tool_plain.input_schema["properties"]["max_results"]["default"] == 20


def test_non_compact_search_is_unaffected_by_the_compact_flag_existing(mini_corpus):
    kb_root = mini_corpus / "knowledge_base"
    assert search(kb_root, "postgres") == search(kb_root, "postgres", compact=False)


def test_compact_read_document_caps_chars_and_points_to_more(tmp_path):
    root = tmp_path / "kb"
    root.mkdir()
    paras = [f"paragraph {i} " + "z" * 2000 for i in range(10)]
    (root / "long.md").write_text("\n\n".join(paras))

    capped = read_document(root, "long", compact=True, read_cap_chars=5000)
    full = read_document(root, "long")

    assert sum(len(line) for line in capped[:-1]) <= 5000
    assert capped[-1].startswith("[more: start_paragraph=")
    assert capped[:-1] == full[: len(capped) - 1]

    not_capped = read_document(root, "long", compact=True, read_cap_chars=10**6)
    assert not_capped == full
