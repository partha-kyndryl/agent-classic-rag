"""Minimal deterministic FAQ store with SHA-256 source-file invalidation.

Design rules:
- Entries are added ONLY via explicit human/domain-owner verification (`verify_and_save`),
  never auto-promoted blindly by the LLM (prevents cache poisoning).
- Every entry stores the SHA-256 hashes of all cited `/corpus` files.
- `lookup_exact(question)` returns a verified answer in <5ms / $0 ONLY if:
  1. Normalized question matches an entry exactly (100% precision, 0% false positives), AND
  2. Every cited source file still exists and matches its recorded SHA-256 hash.
- `find_hints(question, top_k=3)` returns lexical overlap candidates (never auto-answered)
  so callers can either display "Did you mean?" or pass as a Step-1 hint to verify live.
- Pass `visible` (the folders the caller may read) and an entry is served only if every source it
  cites lies inside them: a cached answer must not reach a role that could not read its sources.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

_PUNCT_RE = re.compile(r"[^\w\s]+")
_WS_RE = re.compile(r"\s+")


_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "what", "which", "who", "how", "many",
    "does", "did", "can", "you", "our", "this", "that", "with", "from", "under", "about",
}


def normalize_question(text: str) -> str:
    return _WS_RE.sub(" ", _PUNCT_RE.sub(" ", text.casefold())).strip()


def _tokens(text: str) -> set[str]:
    return {t for t in normalize_question(text).split() if len(t) > 2 and t not in _STOPWORDS}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class FAQStore:
    """Append/rewrite JSONL FAQ store backed by live corpus source hashes."""

    def __init__(self, faq_path: str | Path, corpus_roots: list[Path] | Path):
        self.faq_path = Path(faq_path)
        self.corpus_roots = [corpus_roots] if isinstance(corpus_roots, Path) else list(corpus_roots)
        self._doc_index: dict[str, Path] | None = None

    def _index_docs(self) -> dict[str, Path]:
        if self._doc_index is None:
            idx: dict[str, Path] = {}
            for root in self.corpus_roots:
                if root.is_dir():
                    for p in root.rglob("*"):
                        if p.is_file() and not p.name.startswith("."):
                            idx[p.stem] = p
                            idx[p.name] = p
            self._doc_index = idx
        return self._doc_index

    def _resolve_citation_path(self, citation: str) -> Path | None:
        doc_id = citation.split("#", 1)[0].strip()
        return self._index_docs().get(doc_id)

    def _load_entries(self) -> list[dict[str, Any]]:
        if not self.faq_path.exists():
            return []
        return [json.loads(line) for line in self.faq_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def is_fresh(self, entry: dict[str, Any]) -> bool:
        """Return True iff every cited file still exists and its SHA-256 hash matches."""
        hashes: dict[str, str] = entry.get("file_hashes") or {}
        if not hashes:
            return False
        for doc_id, expected_hash in hashes.items():
            path = self._resolve_citation_path(doc_id)
            if path is None or not path.is_file():
                return False
            if sha256_file(path) != expected_hash:
                return False
        return True

    def _visible(self, entry: dict[str, Any], visible: list[Path] | None) -> bool:
        if visible is None:
            return True
        roots = [Path(v).resolve() for v in visible]
        for doc_id in entry.get("file_hashes") or {}:
            path = self._resolve_citation_path(doc_id)
            if path is None or not any(path.resolve().is_relative_to(r) for r in roots):
                return False
        return True

    def verify_and_save(
        self,
        question: str,
        answer: Any,
        citations: list[str],
        *,
        verified_by: str = "domain_owner",
    ) -> dict[str, Any]:
        """Record a human-verified answer with SHA-256 hashes of every cited source file."""
        file_hashes: dict[str, str] = {}
        for c in citations:
            doc_id = c.split("#", 1)[0].strip()
            path = self._resolve_citation_path(doc_id)
            if path is None:
                raise FileNotFoundError(f"Cited document not found in corpus roots: {doc_id!r}")
            file_hashes[doc_id] = sha256_file(path)
        if not file_hashes:
            raise ValueError("Cannot save FAQ entry without at least one verifiable source citation")

        norm = normalize_question(question)
        entry = {
            "question": question,
            "normalized_question": norm,
            "answer": answer,
            "citations": list(citations),
            "file_hashes": file_hashes,
            "verified_by": verified_by,
            "verified_at": time.time(),
        }
        entries = [e for e in self._load_entries() if e.get("normalized_question") != norm]
        entries.append(entry)
        self.faq_path.parent.mkdir(parents=True, exist_ok=True)
        self.faq_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in entries) + "\n", encoding="utf-8")
        return entry

    def lookup_exact(self, question: str, *, visible: list[Path] | None = None) -> dict[str, Any] | None:
        """Exact normalized match + live SHA-256 freshness check. Zero false positives."""
        norm = normalize_question(question)
        for entry in reversed(self._load_entries()):
            if entry.get("normalized_question") == norm:
                return entry if self.is_fresh(entry) and self._visible(entry, visible) else None
        return None

    def find_hints(self, question: str, *, top_k: int = 3, min_jaccard: float = 0.25,
                   visible: list[Path] | None = None) -> list[dict[str, Any]]:
        """Return fresh lexical-overlap FAQ candidates as non-authoritative hints."""
        qtoks = _tokens(question)
        if not qtoks:
            return []
        scored: list[tuple[float, dict[str, Any]]] = []
        for entry in self._load_entries():
            if not self.is_fresh(entry) or not self._visible(entry, visible):
                continue
            etoks = _tokens(entry["question"])
            union = qtoks | etoks
            score = len(qtoks & etoks) / len(union) if union else 0.0
            if score >= min_jaccard:
                scored.append((score, entry))
        scored.sort(key=lambda pair: -pair[0])
        return [e for _, e in scored[:top_k]]
