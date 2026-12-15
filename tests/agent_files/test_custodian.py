import pytest

from common.corpus import paragraphs
from agent_files.mcp.custodian import read_document, resolve_doc_path, search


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
    assert labeled == [f"[kb_doc_a#p{i + 1}] {p}" for i, p in enumerate(expected)]
