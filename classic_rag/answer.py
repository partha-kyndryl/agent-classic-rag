import json
import time
from dataclasses import dataclass
from functools import lru_cache

from classic_rag.index import Index, atomic_file, embed, rung_config, snapshot_path
from classic_rag.retrieve import (
    bm25_search, dense_search, json_list, merge_by_best_rank, parse_rerank, rerank_prompt, rrf,
)
from common.config import ROOT
from common.corpus import Corpus, ensure_work_corpus, paragraphs
from common.guides import load_guides
from common.prompts import ANSWER_RULES, parse_answer
from common.records import AnswerRecord, CITATION_RE, trace_file


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost: float = 0.0

    def ask(self, llm, ledger, model, purpose, prompt, system=None):
        with query_op(ledger, purpose, model) as step:
            result = llm.converse(model, [{"role": "user", "content": [{"text": prompt}]}],
                                  system=system, purpose=purpose)
            step.cost_usd = result.cost_usd
        self.calls += 1
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        self.cache_read_tokens += result.cache_read_tokens
        self.cache_write_tokens += result.cache_write_tokens
        self.cost += result.cost_usd
        return result


def query_op(ledger, operation, component, artifact=None):
    return ledger.op("tyson", "query", operation, component, "per_question",
                     artifacts=(str(artifact),) if artifact else (), stale_risk=artifact is not None)


@lru_cache(maxsize=3)
def load_index(path, inode, modified_ns):
    """Reuse a snapshot until a writer atomically replaces it."""
    return Index.load(path)


def retrieve(query, cfg, settings, index, path, llm, ledger, usage, trace):
    with query_op(ledger, "embed_query", "embed") as step:
        vectors, tokens = embed(llm, cfg, [query], "embed_query", step)
    usage.calls += 1
    usage.input_tokens += tokens
    usage.cost += step.cost_usd

    limit = settings.rerank_candidates if settings.bm25 else settings.top_k
    with query_op(ledger, "dense_search", "faiss", path):
        dense = dense_search(index, vectors[0], limit)
    trace["dense"] = dense
    ranking = dense
    if settings.bm25:
        with query_op(ledger, "bm25_search", "bm25", path):
            sparse = bm25_search(index.lexical, query, limit)
        with query_op(ledger, "fuse", "rrf"):
            ranking = rrf([dense, sparse], settings.rrf_k)[:limit]
        trace.update(bm25=sparse, fused=ranking)

    candidates = [key for key, _ in ranking]
    if settings.rerank and candidates:
        result = usage.ask(llm, ledger, "rerank", "rerank", rerank_prompt(query, ranking, index))
        candidates = parse_rerank(result.text, candidates)
        # The model supplies an ordering without numeric relevance scores.
        trace["reranked"] = [(key, None) for key in candidates]
        trace["rerank_response"] = result.text
    return candidates[:settings.top_k]


def evidence_block(doc_id, custodian, parts, catalog=None):
    lines = []
    if catalog is not None:
        fields = ", ".join(f"{k}: {v}" for k, v in catalog.fields.items())
        lines.append(f"[{doc_id}] {catalog.description}" + (f" ({fields})" if fields else ""))
    lines.append(f"--- {doc_id} ({custodian}) ---")
    lines.extend(f"[{doc_id}#p{number}] {text}" for number, text in parts)
    return "\n".join(lines)


def parent_evidence(corpus, doc_ids, token_limit):
    remaining = token_limit * 4
    blocks = []
    for doc_id in doc_ids:
        header = evidence_block(doc_id, corpus.custodian_of(doc_id), [])
        lines = [header]
        remaining -= len(header) + (2 if blocks else 0)
        for number, text in enumerate(paragraphs(corpus.read(doc_id))):
            prefix = f"\n[{doc_id}#p{number}] "
            if remaining <= len(prefix):
                break
            excerpt = text[:remaining - len(prefix)]
            lines.append(prefix + excerpt)
            remaining -= len(prefix) + len(excerpt)
        if len(lines) == 1:
            break
        blocks.append("".join(lines))
    return "\n\n".join(blocks)


def glossary_block(entries):
    return "\n".join(f"{e.term}: {e.definition}" for e in entries)


def guide_briefing(guides):
    cards = "\n\n".join(guides.cards[c] for c in sorted(guides.cards))
    return f"{guides.corpus_guide}\n\n{cards}"


def rewrite_queries(question, guides, entries, limit, llm, ledger, usage):
    prompt = (
        f"Rewrite the question into at most {limit} search queries that use the collections' own "
        "vocabulary, drawing on the corpus guide and glossary below. "
        "Return only a JSON array of strings.\n\n"
        f"Corpus guide:\n{guides.corpus_guide}\n\nGlossary:\n{glossary_block(entries)}\n\n"
        f"Question: {question}"
    )
    result = usage.ask(llm, ledger, "answer", "rewrite_queries", prompt)
    queries = dict.fromkeys(query.strip() for query in json_list(result.text)
                            if isinstance(query, str) and query.strip())
    return list(queries)[:limit]


def subqueries(question, limit, llm, ledger, usage):
    prompt = (
        f"Split the question into at most {limit} standalone search queries that together "
        "cover what is needed to answer it. For a simple question, return one query. "
        f"Return only a JSON array of strings.\n\nQuestion: {question}"
    )
    result = usage.ask(llm, ledger, "answer", "decompose", prompt)
    queries = dict.fromkeys(query.strip() for query in json_list(result.text)
                            if isinstance(query, str) and query.strip())
    return list(queries)[:limit] or [question]


def run_answer(question, rung, cfg, llm, ledger):
    start = time.monotonic()
    path = trace_file(cfg, "tyson", rung, question.id)
    usage = Usage()
    trace = {"sub_queries": [], "retrieval": [], "final_prompt": None, "raw_response": None}
    try:
        settings = rung_config(rung)
        snapshot = snapshot_path(cfg, settings)
        with query_op(ledger, "load_index", "index", snapshot):
            stat = snapshot.stat()
            index = load_index(snapshot, stat.st_ino, stat.st_mtime_ns)
        guides = load_guides(ROOT / cfg["guides"]["out"], sorted(set(cfg["custodians"].values()))) \
            if settings.guides else None
        entries = guides.glossary_for(question.question) if settings.guides else []
        queries = [question.question]
        if settings.decompose:
            queries = subqueries(question.question, settings.max_subqueries, llm, ledger, usage)
        elif settings.guides:
            rewrites = rewrite_queries(
                question.question, guides, entries, settings.max_subqueries, llm, ledger, usage)
            trace["rewrites"] = rewrites
            queries = list(dict.fromkeys([question.question, *rewrites]))
        trace["sub_queries"] = queries
        rankings = []
        for query in queries:
            stages = {"query": query}
            trace["retrieval"].append(stages)
            ids = retrieve(query, cfg, settings, index, snapshot, llm, ledger, usage, stages)
            stages["selected"] = ids
            if settings.parents:
                ids = list(dict.fromkeys(index.chunks[key].doc_id for key in ids))
                stages["parents"] = ids
            rankings.append(ids)
        selected = merge_by_best_rank(rankings)
        trace["evidence_ids"] = selected

        if settings.parents:
            with query_op(ledger, "expand_parents", "corpus"):
                corpus = Corpus(ensure_work_corpus(cfg))
                evidence = parent_evidence(corpus, selected, settings.evidence_tokens)
        else:
            evidence = "\n\n".join(
                evidence_block(chunk.doc_id, chunk.custodian, chunk.parts,
                               guides.catalog.get(chunk.doc_id) if settings.guides else None)
                for chunk in (index.chunks[key] for key in selected)
            )

        if settings.guides:
            system_text = f"{ANSWER_RULES}\n\n{guide_briefing(guides)}"
            prompt = (f"Question: {question.question}\n\n"
                     f"Glossary:\n{glossary_block(entries)}\n\nEvidence:\n{evidence}")
            trace["glossary_entries"] = [e.term for e in entries]
            trace["briefing_chars"] = len(system_text)
        else:
            system_text = ANSWER_RULES
            prompt = f"Question: {question.question}\n\nEvidence:\n{evidence}"
        trace["final_prompt"] = {"system": system_text, "user": prompt}
        system_blocks = [{"text": system_text}]
        if settings.guides:
            # The briefing is identical for every question: mark it so the provider reuses it (#61).
            system_blocks.append({"cachePoint": {"type": "default"}})
        result = usage.ask(llm, ledger, "answer", "answer_llm", prompt, system=system_blocks)
        trace.update(raw_response=result.raw, response_text=result.text)
        try:
            answer, citations, abstained = parse_answer(result.text)
        except AttributeError:
            # A JSON scalar or array has no answer object for the shared parser to read.
            answer, citations, abstained = result.text, [], False
        # The shared parser accepts JSON abstentions. The prompt also asks for this bare token.
        abstained = abstained or result.text.strip() == cfg["abstain_token"]
        citations = [
            c for c in citations
            if isinstance(c, str) and "#p" in c and CITATION_RE.fullmatch(c)
        ] if isinstance(citations, list) else []
        if abstained:
            answer, citations = cfg["abstain_token"], []
    except Exception as error:
        trace["error"] = str(error)
        raise
    finally:
        trace["usage"] = vars(usage)
        trace["latency_s"] = time.monotonic() - start
        with query_op(ledger, "write_trace", "trace"):
            with atomic_file(path) as temporary:
                temporary.write_text(json.dumps(trace, ensure_ascii=False, default=str) + "\n")

    return AnswerRecord(
        question_id=question.id, system="tyson", rung=rung, split=question.split,
        answer=answer, citations=citations, abstained=abstained, llm_calls=usage.calls,
        tool_calls=0, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
        cost_usd=usage.cost, latency_s=trace["latency_s"], model=cfg["models"]["answer"],
        trace_path=str(path), cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
    )
