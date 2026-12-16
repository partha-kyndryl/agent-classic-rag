"""Grep baseline system (G1-G3): analyse the question, search the whole corpus with ripgrep, take
+-N lines around every match, and answer in one LLM call. No index, no top-k, no reader, no
iteration. The LLM is used only to choose search terms (G1, G2) and to answer.

  G1: spaCy analysis -> LLM chooses terms -> rg -> passages -> LLM answer        (2 calls)
  G2: G1 + each matched file's frontmatter                                        (2 calls)
  G3: G2 with terms chosen deterministically (spaCy + corpus document frequency)  (1 call)
  G3x: G3 with the overflow check on exact gpt-oss token counts                    (1 call)
  G3.1: G3x, but evidence that overflows is ranked by document (BM25F) and the best-ranked
        documents are sent whole, in G3's order, until the token budget is reached  (1 call)
"""
import json
import time

from common.corpus import ensure_work_corpus
from common.prompts import ANSWER_RULES, parse_answer
from common.records import CITATION_RE, AnswerRecord, trace_file

from .search import analyse, bm25f_scores, count_tokens, deterministic_terms, passages

RUNGS = {"G1": {"llm_terms": True, "frontmatter": False},
         "G2": {"llm_terms": True, "frontmatter": True},
         "G3": {"llm_terms": False, "frontmatter": True},
         "G3x": {"llm_terms": False, "frontmatter": True, "exact": True},
         "G3.1": {"llm_terms": False, "frontmatter": True, "exact": True, "rank": True}}

TERMS_SYSTEM = [{"text": (
    "You turn a question into search terms for a case-insensitive, whole-word search (ripgrep) "
    "over an organisation's internal markdown documents: weekly reports, knowledge-base articles "
    "and incident post-mortems. Every line that matches any term will be read, so choose the "
    "terms that identify what the question is about - names of systems, projects, teams, people, "
    "identifiers - spelled as they would literally appear in the documents. Avoid generic words "
    "that would match a large part of the corpus. A spaCy analysis of the question is given: use "
    "it, correct it, and add spelling variants where useful.\n"
    'Reply with JSON exactly in this form: {"terms": ["...", ...]}')}]


def _rung(rung):
    if rung not in RUNGS:
        raise ValueError(f"unknown rung: {rung!r}")
    return RUNGS[rung]


def build(cfg, rung, ledger):
    _rung(rung)
    ensure_work_corpus(cfg)
    ledger.log("grep", "build", "none_required", component="corpus", trigger="once",
               notes="no index: ripgrep reads the work corpus at query time")


def sync(changes, cfg, rung, ledger):
    ledger.log("grep", "maintain", "none_required", component="corpus", trigger="per_change",
               notes="files are the source of truth; nothing to rebuild")


def _json_terms(text):
    decoder = json.JSONDecoder()
    found = None
    for i, ch in enumerate(text or ""):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except ValueError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("terms"), list):
                found = [t.strip() for t in obj["terms"] if isinstance(t, str) and t.strip()]
    return found


def _exact(prompt, settings):
    """Bedrock's input-token count for one answer call: system + user text + chat framing."""
    return count_tokens(ANSWER_RULES) + count_tokens(prompt) + settings["framing_tokens"]


def _first_page(question, terms, found, corpus, settings, budget, trace):
    """Rank the matched documents by BM25F and keep the best-ranked ones whole, stopping at the
    first that does not fit. Kept passages are verbatim and in G3's order. None if none fits."""
    by_doc = {}
    for p in found:
        by_doc.setdefault(p.doc_id, []).append(p)
    bm = settings["bm25f"]
    scores = bm25f_scores(corpus, terms, list(by_doc), bm["k1"], bm["b"], bm["weights"])
    ranked = sorted(by_doc, key=lambda d: (-scores[d], d))
    size = {d: count_tokens("\n\n".join(p.render() for p in by_doc[d])) + 1 for d in ranked}

    def build(kept):
        return (f"Question: {question.question}\n\nEvidence: passages from the {len(kept)} of "
                f"{len(ranked)} corpus documents matching {json.dumps(terms)} that rank highest "
                f"(BM25F) and fit the context window, with {settings['context_lines']} lines either "
                "side. Each passage is headed by its document id and line range; [doc_id#pN] "
                "marks where paragraph N of that document begins.\n\n"
                + "\n\n".join(p.render() for p in found if p.doc_id in kept))

    kept, used = [], _exact(build(()), settings)
    for d in ranked:
        if used + size[d] > budget:
            break
        kept.append(d)
        used += size[d]
    prompt = build(set(kept))
    while kept and _exact(prompt, settings) > budget:  # token counts are not exactly additive
        kept.pop()
        prompt = build(set(kept))
    trace.update(ranked=[[d, round(scores[d], 4)] for d in ranked], packed=kept,
                 candidate_tokens=trace["input_tokens_exact"],
                 input_tokens_exact=_exact(prompt, settings))
    return prompt if kept else None


def answer(question, rung, cfg, llm, ledger) -> AnswerRecord:
    params, settings = _rung(rung), cfg["grep"]
    corpus = ensure_work_corpus(cfg)
    start = time.monotonic()
    calls, in_tok, out_tok, cost = 0, 0, 0, 0.0
    trace = {"rung": rung, "question": question.question, "terms": [], "files": [], "passages": []}
    answer_value, citations, abstained, error = "INSUFFICIENT_EVIDENCE", [], True, None

    def ask(model, system_prompt, prompt, purpose):
        nonlocal calls, in_tok, out_tok, cost
        result = llm.converse(model, [{"role": "user", "content": [{"text": prompt}]}],
                              system=system_prompt, max_tokens=settings["max_output_tokens"],
                              purpose=purpose)
        calls, in_tok, out_tok = calls + 1, in_tok + result.input_tokens, out_tok + result.output_tokens
        cost += result.cost_usd
        ledger.log("grep", "query", purpose.split(":")[-1], component="llm", trigger="per_question",
                   wall_s=result.latency_s, cost_usd=result.cost_usd)
        return result

    trace["spacy"] = analysis = analyse(question.question)
    if params["llm_terms"]:
        prompt = (f"Question: {question.question}\n\nspaCy analysis of the question:\n"
                  f"{json.dumps({k: v for k, v in analysis.items() if k != 'candidates'})}")
        terms = None
        for _ in range(2):
            raw = ask("answer", TERMS_SYSTEM, prompt, "grep:terms")
            terms = _json_terms(raw.text)
            trace.setdefault("terms_raw", []).append(raw.text)
            if terms:
                break
    else:
        t0 = time.monotonic()
        terms = deterministic_terms(question.question, corpus, settings["max_df"])
        trace["terms_s"] = time.monotonic() - t0

    if not terms:
        error = "keyword_extraction_failed"
    else:
        trace["terms"] = terms
        t0 = time.monotonic()
        found = passages(corpus, terms, settings["context_lines"], params["frontmatter"])
        trace["search_s"] = time.monotonic() - t0
        trace["files"] = sorted({p.doc_id for p in found})
        trace["passages"] = [[p.doc_id, p.start, p.end] for p in found]
        if not found:
            trace["outcome"] = "no_matches"
        else:
            evidence = "\n\n".join(p.render() for p in found)
            prompt = (f"Question: {question.question}\n\nEvidence: every passage in the corpus "
                      f"matching {json.dumps(terms)}, with {settings['context_lines']} lines either "
                      "side. Each passage is headed by its document id and line range; "
                      "[doc_id#pN] marks where paragraph N of that document begins.\n\n" + evidence)
            trace["evidence_chars"] = len(evidence)
            budget = settings["context_tokens"] - settings["max_output_tokens"]
            if params.get("exact"):
                est = trace["input_tokens_exact"] = _exact(prompt, settings)
                if est > budget and params.get("rank"):
                    prompt = _first_page(question, terms, found, corpus, settings, budget, trace)
                    est = trace["input_tokens_exact"] if prompt else est
            else:
                est = trace["est_input_tokens"] = (len(prompt) + len(ANSWER_RULES)) // settings["chars_per_token"]
            if est > budget or prompt is None:
                error = f"context_overflow: ~{est} input tokens > {budget} available"
            else:
                result = ask("answer", [{"text": ANSWER_RULES}], prompt, "grep:answer")
                trace["response"] = result.text
                answer_value, citations, abstained = parse_answer(result.text)
                citations = [c for c in citations if isinstance(c, str) and CITATION_RE.fullmatch(c)]

    if error:
        trace["outcome"] = error
    latency = time.monotonic() - start
    trace.update(llm_calls=calls, input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost,
                 latency_s=latency)
    path = trace_file(cfg, "grep", rung, question.id)
    path.write_text(json.dumps(trace, ensure_ascii=False))
    return AnswerRecord(
        question_id=question.id, system="grep", rung=rung, split=question.split,
        answer=answer_value, citations=citations, abstained=abstained, llm_calls=calls,
        tool_calls=0, input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost,
        latency_s=latency, model=cfg["models"]["answer"], error=error, trace_path=str(path))
