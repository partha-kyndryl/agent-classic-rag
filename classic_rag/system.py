from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np

from classic_rag.answer import run_answer
from classic_rag.chunking import chunk_document
from classic_rag.index import (
    Index, LexicalIndex, atomic_file, digest, embed, empty_dense, index_writer,
    normalize, read_manifest, rung_config, snapshot_path,
)
from common.corpus import Corpus, ensure_work_corpus
from common.llm import LLM as BaseLLM


class LLM(BaseLLM):
    """Share a Bedrock client and serialize spend-log appends during indexing."""

    _client_lock = Lock()
    _spend_lock = Lock()

    @property
    def client(self):
        if self._client is None:
            with self._client_lock:
                return super().client
        return self._client

    def _record_spend(self, model, purpose, tokens, cost):
        with self._spend_lock:
            super()._record_spend(model, purpose, tokens, cost)


def _read_document(corpus, doc):
    text = corpus.read(doc.id)
    entry = {
        "sha256": digest(text),
        "path": doc.path.relative_to(corpus.root).as_posix(),
        "custodian": doc.custodian,
    }
    return entry, text


def _chunk_documents(documents, settings):
    chunks = {}
    for doc_id, (entry, text) in documents.items():
        for number, chunk in enumerate(chunk_document(
            doc_id, entry["custodian"], text, settings.chunk_tokens, settings.overlap,
        )):
            key = digest(f"{entry['path']}\0{entry['sha256']}\0{number}")
            chunks[int(key[:15], 16)] = chunk
    return chunks


EMBED_CHECKPOINT = 2000  # vectors saved per step, so a build that dies keeps what it embedded


def _embed_cached(llm, cfg, texts, purpose, operation, workers, folder):
    model = cfg["models"]["embed"]
    files = [folder / f"{digest(model + chr(0) + text)}.npy" for text in texts]
    todo = [i for i, file in enumerate(files) if not file.exists()]
    for start in range(0, len(todo), EMBED_CHECKPOINT):
        part = todo[start:start + EMBED_CHECKPOINT]
        vectors, _ = embed(llm, cfg, [texts[i] for i in part], purpose, operation, workers)
        for i, vector in zip(part, vectors):
            with atomic_file(files[i]) as temporary, temporary.open("wb") as out:
                np.save(out, np.asarray(vector, dtype=np.float32))
    return [np.load(file) for file in files]


def _contextualize(chunks, documents, llm, model, path, operation, workers=1):
    pending = {}
    for chunk in chunks.values():
        entry, _ = documents[chunk.doc_id]
        key = digest(f"{model}\0{chunk.doc_id}\0{entry['sha256']}\0"
                     f"{chunk.p_start}\0{chunk.p_end}\0{chunk.text}")
        cache = path.parent / "contexts" / f"{key}.txt"
        if cache.exists():
            chunk.context = cache.read_text()
        else:
            pending.setdefault(cache, []).append(chunk)

    cost_lock = Lock()

    def contextualize(item):
        cache, matching_chunks = item
        chunk = matching_chunks[0]
        _, document = documents[chunk.doc_id]
        prompt = (
            "Write one or two sentences that situate the excerpt in the document for search. "
            "Use only the document and return only the context.\n\n"
            f"Document ({chunk.doc_id}):\n{document}\n\nExcerpt:\n{chunk.text}"
        )
        result = llm.converse(model, [{"role": "user", "content": [{"text": prompt}]}],
                              purpose="contextualize_chunks", max_tokens=128)
        with cost_lock:
            operation.cost_usd += result.cost_usd
        context = result.text.strip()
        with atomic_file(cache) as temporary:
            temporary.write_text(context)
        for chunk in matching_chunks:
            chunk.context = context

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(contextualize, pending.items()))


def _update(index, documents, removed_docs, cfg, settings, path, ledger, phase):
    trigger = "per_rung" if phase == "build" else "per_change"

    def op(operation, component, artifacts=(str(path),)):
        return ledger.op("tyson", phase, operation, component, trigger,
                         artifacts=artifacts, stale_risk=True)

    building = phase == "build"
    removed = []
    if not building:
        with op("remove_chunks", "faiss/chunks"):
            removed = [key for key, chunk in index.chunks.items() if chunk.doc_id in removed_docs]
            if removed:
                index.dense.remove_ids(np.array(removed, dtype=np.int64))
                for key in removed:
                    del index.chunks[key]
            for doc_id in removed_docs:
                index.manifest["docs"].pop(doc_id, None)

    with op("chunk_corpus" if building else "chunk_changes", "chunks"):
        chunks = _chunk_documents(documents, settings)
    llm = LLM(cfg)
    if settings.contextual:
        with op("contextualize_chunks", "context cache", (str(path.parent / "contexts"),)) as step:
            _contextualize(chunks, documents, llm, cfg["models"]["context"], path, step, settings.workers)
    embed_operation = "embed_corpus" if building else "embed_changes"
    with op(embed_operation, "embed") as step:
        texts = [c.search_text for c in chunks.values()]
        vectors = _embed_cached(llm, cfg, texts, embed_operation, step, settings.workers,
                                path.parent / "vectors")

    with op("build_faiss" if building else "add_faiss", "faiss"):
        if vectors:
            if not index.dense.ntotal and index.dense.d != len(vectors[0]):
                index.dense = empty_dense(len(vectors[0]))
            index.dense.add_with_ids(normalize(vectors), np.array(list(chunks), dtype=np.int64))
        index.chunks.update(chunks)

    if index.lexical is not None:
        with op("build_bm25" if building else "update_bm25", "bm25"):
            index.lexical.update(removed, chunks)
            index.lexical.prepare()
    index.manifest["docs"].update({doc_id: entry for doc_id, (entry, _) in documents.items()})
    with op("persist_index", "index"):
        index.save(path)


def build(cfg, rung, ledger):
    """Build the rung's indexes if the corpus or indexing settings changed."""
    settings = rung_config(rung)
    path = snapshot_path(cfg, settings)
    with index_writer(path):
        with ledger.op("tyson", "build", "check_manifest", "corpus", "per_rung",
                       artifacts=(str(path),), stale_risk=True):
            corpus = Corpus(ensure_work_corpus(cfg))
            documents = {doc.id: _read_document(corpus, doc) for doc in corpus.docs}
            manifest = {
                "docs": {doc_id: entry for doc_id, (entry, _) in documents.items()},
                "chunk_tokens": settings.chunk_tokens,
                "overlap": settings.overlap,
                "embed_model": cfg["models"]["embed"],
                "context_model": cfg["models"]["context"] if settings.contextual else None,
            }
            if read_manifest(path) == manifest:
                return
        index = Index(manifest, {}, empty_dense(), LexicalIndex() if settings.bm25 else None)
        _update(index, documents, set(), cfg, settings, path, ledger, "build")


def sync(changes, cfg, rung, ledger):
    """Apply a batch of changes to an existing index."""
    settings = rung_config(rung)
    path = snapshot_path(cfg, settings)
    with index_writer(path):
        with ledger.op("tyson", "maintain", "read_changes", "corpus", "per_change",
                       artifacts=(str(path),), stale_risk=True):
            index = Index.load(path)
            corpus = Corpus(ensure_work_corpus(cfg))
            docs = {doc.id: doc for doc in corpus.docs}
            operations = {}
            for change in changes:
                if change.op not in {"add", "modify", "delete"}:
                    raise ValueError(f"Unknown corpus change: {change.op}")
                operations[Path(change.path).stem] = change.op
            documents = {}
            removed = set()
            for doc_id, operation in operations.items():
                previous = index.manifest["docs"].get(doc_id)
                if operation == "delete":
                    if previous is not None:
                        removed.add(doc_id)
                    continue
                entry, text = _read_document(corpus, docs[doc_id])
                if entry != previous:
                    removed.add(doc_id)
                    documents[doc_id] = entry, text
        if removed:
            _update(index, documents, removed, cfg, settings, path, ledger, "maintain")


def answer(question, rung, cfg, llm, ledger):
    """Retrieve evidence and answer one evaluation question."""
    return run_answer(question, rung, cfg, llm, ledger)
