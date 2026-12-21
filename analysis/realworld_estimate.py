"""Tyson's index build for a corpus, estimated without calling a model: chunks, contextualize calls (each
sends the whole document plus the chunk to models.context), tokens, calls too big for the context model's
window, and embedding tokens. Calibrate on a corpus that was really built (WixQA), then apply to others.

    python -m analysis.realworld_estimate data/wixqa/corpus data/wixqa/day2 -- data/financebench/corpus ...
"""
import sys
from pathlib import Path

import tiktoken

from classic_rag.chunking import chunk_document

CONTEXT_WINDOW = 131_072      # gpt-oss-20b
CONTEXT_MAX_OUTPUT = 128      # classic_rag.system._contextualize
PROMPT_OVERHEAD = 40          # the fixed instruction text, in tokens
CHUNK_TOKENS, OVERLAP = 900, 0.10   # classic_rag/rungs.yaml defaults
_enc = tiktoken.get_encoding("o200k_base")


def estimate(roots) -> dict:
    out = {"documents": 0, "chunks": 0, "context_input_tokens": 0, "over_window_calls": 0,
           "over_window_docs": 0, "embed_tokens": 0, "max_doc_tokens": 0}
    for root in roots:
        for path in sorted(Path(root).rglob("*.md")):
            text = path.read_text(encoding="utf-8")
            doc_tokens = len(_enc.encode(text, disallowed_special=()))
            chunks = chunk_document(path.stem, "", text, CHUNK_TOKENS, OVERLAP)
            ratio = doc_tokens / max(len(text), 1)
            per_call = [PROMPT_OVERHEAD + doc_tokens + int(len(c.text) * ratio) for c in chunks]
            over = sum(t + CONTEXT_MAX_OUTPUT > CONTEXT_WINDOW for t in per_call)
            out["documents"] += 1
            out["chunks"] += len(chunks)
            out["context_input_tokens"] += sum(per_call)
            out["over_window_calls"] += over
            out["over_window_docs"] += bool(over)
            out["embed_tokens"] += sum(int(len(c.text) * ratio) + 60 for c in chunks)  # + ~60-token context
            out["max_doc_tokens"] = max(out["max_doc_tokens"], doc_tokens)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    groups, cur = [], []
    for a in args:
        if a == "--":
            groups.append(cur)
            cur = []
        else:
            cur.append(a)
    groups.append(cur)
    print("| corpus | docs | chunks | context input Mtok | calls over window (docs) | embed Mtok | largest doc tok |")
    print("|---|---|---|---|---|---|---|")
    for roots in groups:
        e = estimate(roots)
        print(f"| {' + '.join(roots)} | {e['documents']:,} | {e['chunks']:,} | {e['context_input_tokens'] / 1e6:,.1f} | "
              f"{e['over_window_calls']:,} ({e['over_window_docs']}) | {e['embed_tokens'] / 1e6:.1f} | {e['max_doc_tokens']:,} |")
