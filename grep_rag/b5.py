"""B5 (grep series): project the asked-for field from the complete candidate set, then combine.
The model never reads whole documents.

  locate:  B3 (the model's question-word phrases, on grep.b3_model) + B4's rare-word guard
  decide:  one small call: question + computed corpus map -> the labels whose values answer it
           (frontmatter keys, labelled fields, or section headings, as written in the documents)
  project: code, per candidate: identity (frontmatter + first body lines), every line/section carrying
           a chosen label, and the lines matching the search words; each line with its [doc#pN]
  combine: one call over the complete table (ANSWER_RULES)

TODO(shortcut): corpus_map.txt was computed once (2026-12-16) from the corpus and is sent verbatim;
the proper version recomputes it from the work corpus at build time.
"""
import json
import re
import time
from functools import lru_cache
from pathlib import Path

from common.config import ROOT
from common.corpus import ensure_work_corpus
from common.prompts import ANSWER_RULES, parse_answer
from common.records import CITATION_RE, AnswerRecord, trace_file

from .locate import Locator, choose_units
from .search import count_tokens, paragraph_numbers

BUDGET = 100_000
IDENTITY_LINES, LINE_CHARS, SECTION_TOKENS, ANCHOR_LINES = 6, 240, 400, 5
CMAP = (Path(__file__).resolve().parent / "corpus_map.txt").read_text()
DECIDE = [{"text": "You plan how to read documents for a question. Corpus map (computed):\n" + CMAP}]
ASK = """Question: {q}

Which labels in the documents carry the values this question asks about, and the values that identify which documents it means? A label is a frontmatter key, a labelled field (- **Label:**), or a section heading, written as in the documents (see the map). Give at most 4.
Reply with JSON only: {{"labels": ["Label", ...]}}"""
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*$")


@lru_cache(maxsize=None)
def _locator(corpus: str) -> Locator:
    return Locator(Path(corpus))


def _rung(rung):
    if rung != "B5":
        raise ValueError(f"unknown rung: {rung!r}")


def build(cfg, rung, ledger):
    _rung(rung)
    ensure_work_corpus(cfg)
    ledger.log("grep", "build", "none_required", component="index", trigger="once",
               notes="no index: ripgrep reads the work corpus at query time")


def sync(changes, cfg, rung, ledger):
    _locator.cache_clear()  # search results are cached per run; the files changed
    ledger.log("grep", "maintain", "none_required", component="corpus", trigger="per_change",
               notes="files are the source of truth; nothing to rebuild")


def _labels(text):
    decoder, found = json.JSONDecoder(), []
    for i, ch in enumerate(text or ""):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except ValueError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("labels"), list):
                found = [l.strip() for l in obj["labels"] if isinstance(l, str) and l.strip()][:4]
    return found


def project(doc_id, labels, words, paths):
    lines = paths[doc_id].read_text().split("\n")
    para = paragraph_numbers(lines)
    fm_end = 0
    if lines and lines[0].strip() == "---":
        fm_end = next((n for n, l in enumerate(lines[1:], 1) if l.strip() == "---"), 0)
    keep, values = {}, []

    def add(n):
        if lines[n].strip() and n not in keep:
            keep[n] = lines[n].strip()[:LINE_CHARS]

    for n in range(1, fm_end):                                    # identity: frontmatter
        add(n)
    body = [n for n in range(fm_end + (1 if fm_end else 0), len(lines)) if lines[n].strip()]
    for n in body[:IDENTITY_LINES]:                               # identity: first body lines
        add(n)
    low = [l.lower() for l in labels]
    for n, line in enumerate(lines):
        s = line.strip().lower().lstrip("-* ").replace("**", "")
        h = HEADING.match(line.strip())
        if h and any(h.group(1).strip().lower() == l for l in low):   # a chosen section: its content
            size, m = 0, n
            add(n)
            while m + 1 < len(lines) and not HEADING.match(lines[m + 1].strip()) and size < SECTION_TOKENS:
                m += 1
                add(m)
                size += count_tokens(lines[m])
        elif any(s.startswith(l + ":") for l in low):              # labelled field / frontmatter key
            add(n)
            label = next(labels[i] for i, l in enumerate(low) if s.startswith(l + ":"))
            items = [v for v in re.split(r"[,;，、]", line.strip().lstrip("-* ").replace("**", "").split(":", 1)[1]) if v.strip()]
            m = n
            while m + 1 < len(lines) and re.match(r"^\s+-\s", lines[m + 1]):   # frontmatter list items
                m += 1
                add(m)
                items.append(lines[m].strip().lstrip("- "))
            values += [(label, v.strip().strip('"\'').strip()) for v in items if v.strip().strip('"\'')]
    pattern = re.compile("|".join(r"(?<!\w)" + re.escape(w) + r"(?!\w)" for w in words), re.I) if words else None
    hits = [n for n, l in enumerate(lines) if pattern and pattern.search(l) and n not in keep][:ANCHOR_LINES]
    for n in hits:
        add(n)
    out = [f"=== {doc_id} ({paths[doc_id].parent.name}) ==="]
    for n in sorted(keep):
        pointer = f"[{doc_id}#p{para[n]}] " if para[n] is not None else ""
        out.append(pointer + keep[n])
    return "\n".join(out), values


def value_index(projected):
    """For each chosen label: every distinct value across the candidates, with its count and documents."""
    index = {}
    for doc_id, (_, values) in projected.items():
        for label, value in values:
            index.setdefault(label, {}).setdefault(value.lower(), (value, set()))[1].add(doc_id)
    out = []
    for label, vals in index.items():
        out.append(f"Values of {label} across the candidates (value (documents): ids):")
        for value, ids in sorted(vals.values(), key=lambda v: (-len(v[1]), v[0].lower())):
            out.append(f"- {value} ({len(ids)}): {', '.join(sorted(ids))}")
    return "\n".join(out)


def answer(question, rung, cfg, llm, ledger) -> AnswerRecord:
    _rung(rung)
    start = time.monotonic()
    loc = _locator(str(ROOT / cfg["paths"]["work_corpus"]))
    paths = {p.stem: p for p in loc.corpus.rglob("*.md")}
    b3 = choose_units(question.question, loc, llm, cfg["grep"]["b3_model"], CMAP)
    calls, in_tok, out_tok, cost = b3["llm_calls"], b3["input_tokens"], b3["output_tokens"], b3["cost_usd"]
    found = loc.b4_locate(question.question, b3["units"])
    docs = found["candidates"]
    words = sorted({p for u in found["units"] for p in u} | set(found["guard"]))
    trace = {"rung": rung, "question": question.question, "b3": b3, "candidates": docs, "words": words}

    def ask(system, prompt, purpose, max_tokens):
        nonlocal calls, in_tok, out_tok, cost
        r = llm.converse("answer", [{"role": "user", "content": [{"text": prompt}]}], system=system,
                         max_tokens=max_tokens, purpose=purpose)
        calls, in_tok, out_tok, cost = calls + 1, in_tok + r.input_tokens, out_tok + r.output_tokens, cost + r.cost_usd
        ledger.log("grep", "query", purpose.split(":")[-1], component="llm", trigger="per_question",
                   wall_s=r.latency_s, cost_usd=r.cost_usd)
        return r.text

    labels = _labels(ask(DECIDE, ASK.format(q=question.question), "grep:decide", 4000))
    projected = {d: project(d, labels, words, paths) for d in sorted(docs, key=lambda d: (paths[d].parent.name, d))}
    index = value_index(projected)
    table = (index + "\n\n" if index else "") + "\n\n".join(text for text, _ in projected.values())
    trace.update(labels=labels, table_tokens=count_tokens(table))
    answer_value, citations, abstained, error = "INSUFFICIENT_EVIDENCE", [], True, None
    if not docs:
        trace["outcome"] = "no_matches"
    elif trace["table_tokens"] > BUDGET:
        error = f"context_overflow: table {trace['table_tokens']} tokens > {BUDGET}"
    else:
        prompt = (f"Question: {question.question}\n\nEvidence: one entry for every corpus document matching the "
                  f"search words {json.dumps(words)} ({len(docs)} documents; the list is complete). First, an index of every "
                  f"value of {json.dumps(labels)} found in them, with the documents holding it. Then one entry per document "
                  "showing "
                  f"its identifying lines, its lines for {json.dumps(labels)}, and the lines where the "
                  "search words occur; [doc_id#pN] marks the paragraph each line is from.\n\n" + table +
                  "\n\nFirst decide which documents the question means, by their identifying lines. Then combine "
                  "explicitly before answering: list each distinct item once; for 'both' or 'in common', "
                  "intersect; for counts, count distinct records.")
        text = ask([{"text": ANSWER_RULES}], prompt, "grep:combine", 16_000)
        trace["response"] = text
        answer_value, citations, abstained = parse_answer(text)
        citations = [c for c in citations if isinstance(c, str) and CITATION_RE.fullmatch(c)]
    latency = time.monotonic() - start
    trace.update(llm_calls=calls, input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost, latency_s=latency,
                 outcome=error or trace.get("outcome", "answered"))
    path = trace_file(cfg, "grep", rung, question.id)
    path.write_text(json.dumps(trace, ensure_ascii=False))
    return AnswerRecord(question_id=question.id, system="grep", rung=rung, split=question.split,
                        answer=answer_value, citations=citations, abstained=abstained, llm_calls=calls,
                        tool_calls=0, input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost,
                        latency_s=latency, model=cfg["models"]["answer"], error=error, trace_path=str(path))
