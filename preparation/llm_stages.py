"""LLM-backed stages (H5): survey, glossary triage and definitions, catalog descriptions, corpus
guide.

Every stage degrades gracefully: on bad or missing LLM output (after one retry), the item is
skipped (and the caller records it in the manifest) rather than raising, except the corpus guide
and custodian cards, which always need valid content and fall back to mechanical text.
"""
import json
from dataclasses import dataclass

from botocore.exceptions import ClientError

from common.guides import CARD_SECTIONS, STATUSES
from preparation.profile import HEADING_ANY_RE, mechanical_fields


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def _extract_json(text, key):
    """The last JSON object in text with top-level key `key`. gpt-oss on Bedrock often writes
    reasoning text before the JSON, and sometimes emits more than one JSON object."""
    decoder, data = json.JSONDecoder(), None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, i)
        except ValueError:
            continue
        if isinstance(obj, dict) and key in obj:
            data = obj
    return data


def call_llm(llm, model, prompt, system, purpose, usage, max_tokens=None):
    """One LLM call, recorded into usage. Returns the response text, or None if Bedrock rejected
    this request. Anything else (expired credentials, budget stop) propagates: skipping every item
    would publish empty guides."""
    try:
        result = llm.converse(model, [{"role": "user", "content": [{"text": prompt}]}],
                              system=system, max_tokens=max_tokens, purpose=purpose)
    except ClientError:
        return None
    usage.calls += 1
    usage.input_tokens += result.input_tokens
    usage.output_tokens += result.output_tokens
    usage.cost_usd += result.cost_usd
    return result.text


def call_json(llm, model, prompt, system, purpose, usage, key, max_tokens=None):
    """Call once, retry once more on exception or output with no JSON object containing `key`.
    Returns (data, last_text); data is None if neither attempt produced one."""
    last_text = None
    for _ in range(2):
        text = call_llm(llm, model, prompt, system, purpose, usage, max_tokens)
        if text is None:
            continue
        last_text = text
        data = _extract_json(text, key)
        if data is not None:
            return data, last_text
    return None, last_text


SURVEY_SYSTEM = [{"text": (
    "You own this document collection and publish it as a data product. Write the briefing you "
    "would give a capable new colleague after half a day of reading it: someone who will answer "
    "questions by searching and reading these documents (full-text search, reading whole "
    "documents, filtering on metadata), and who cannot ask you anything. They only read; they "
    "do not build indexes, databases or pipelines. Use only the sampled documents and profile "
    "statistics given; do not invent structure, fields, or entities not shown there.\n"
    'Reply with JSON exactly in this form: {"sections": {"Domain overview": "...", '
    '"Information landscape": "...", "How documents are organised": "...", '
    '"Structural metadata": "...", "Consumption guide": "...", "Sample questions": "..."}, '
    '"significant_terms": ["..."]}\n'
    "Each value under \"sections\" is markdown body text for that section (do not repeat the "
    "heading):\n"
    "- Domain overview: what the collection is about, who writes it, and why it exists.\n"
    "- Information landscape: what kinds of facts it records (which systems, teams, events, "
    "decisions, measurements) and what it does not record.\n"
    "- How documents are organised: document types, file naming, recurring sections and labels, "
    "and what each typically contains.\n"
    "- Structural metadata: each metadata field, what it means, how complete it is, and what it "
    "lets the reader establish (for example who wrote a document, for which team, and when).\n"
    "- Consumption guide: for the investigator. Explain what information is available here, "
    "where in the documents to find it, when to consult this collection rather than another, "
    "and how to interpret what is found: caveats such as missing fields, plans versus "
    "completed work, the same thing named inconsistently, and how to attribute a mention to a "
    "team, system or date.\n"
    "- Sample questions: 4-6 questions this collection can answer, each saying where in the "
    "documents the answer is found. Do not cite specific file names.\n"
    "\"significant_terms\" lists the internal systems, projects, platforms, products, "
    "components, teams, acronyms and organisational terms a newcomer would need explained."
)}]


def _profile_summary(profile):
    return {
        "doc_count": profile["doc_count"],
        "filename_patterns": profile["filename_patterns"],
        "frontmatter_fields": {f: {"coverage": i["coverage"], "values": list(i["values"])[:20]}
                                for f, i in profile["frontmatter_fields"].items()},
        "top_headings": list(profile["headings"])[:10],
        "top_bold_labels": list(profile["bold_labels"])[:10],
        "wikilink_count": profile["wikilink_count"],
    }


def _doc_sample_block(doc, text, max_chars):
    headings = "\n".join(HEADING_ANY_RE.findall(text))
    return f"### {doc.id}\n{headings}\n\n{text[:max_chars]}"


def run_survey(custodian, profile, sample_docs, texts, llm, cfg, usage):
    """Returns (card_markdown, significant_terms, ok)."""
    blocks = [_doc_sample_block(d, texts[d.id], cfg["guides"]["sample_doc_chars"]) for d in sample_docs]
    prompt = (
        f"Custodian: {custodian}\n\nProfile statistics:\n{json.dumps(_profile_summary(profile))}\n\n"
        f"Sampled documents ({len(sample_docs)} of {profile['doc_count']}):\n\n" + "\n\n".join(blocks)
    )
    data, _ = call_json(llm, "answer", prompt, SURVEY_SYSTEM, f"guides:survey:{custodian}", usage,
                        "sections")

    ok = isinstance(data, dict) and isinstance(data.get("sections"), dict)
    if ok:
        sections = {s: str(data["sections"].get(s) or "") for s in CARD_SECTIONS}
        raw_terms = data.get("significant_terms")
        terms = [t.strip() for t in raw_terms if isinstance(t, str) and t.strip()] \
            if isinstance(raw_terms, list) else []
    else:
        sections = {s: "" for s in CARD_SECTIONS}
        terms = []
    card = "\n\n".join(f"## {s}\n\n{sections[s]}" for s in CARD_SECTIONS)
    return card, terms, ok


TRIAGE_SYSTEM = [{"text": (
    "You own this document collection and are choosing which terms belong in its glossary: the "
    "terms a capable newcomer investigating these documents would need explained to understand "
    "what they read. Judge by meaning, using the example usage given, not by spelling or case. "
    "Select internal systems, projects, platforms, products, components, clusters, services, "
    "departments and teams, acronyms, and organisational terminology, including ordinary words "
    "used here as a name or with an internal meaning. Leave out ordinary words used in their "
    "everyday sense, widely known technology whose meaning is standard here, section headings, "
    "and personal names (people are listed in the documents' own metadata).\n"
    'Reply with JSON exactly in this form: {"selected": ["term", ...]}, copying each selected '
    "term exactly as offered."
)}]


def run_triage_batch(custodian, candidates, llm, usage):
    """candidates: [(term, doc_freq, example_context)]. Returns (selected, skipped): the offered
    terms the model selected, in offered order and spelling, and [(term, reason)] when the batch
    could not be judged."""
    lines = [f"- {term} (docs: {n}): {context}" for term, n, context in candidates]
    prompt = (f"Custodian: {custodian}\n\nCandidate terms ({len(candidates)}), each with the "
              f"number of documents using it and an example usage:\n\n" + "\n".join(lines))
    data, _ = call_json(llm, "answer", prompt, TRIAGE_SYSTEM, f"guides:triage:{custodian}", usage,
                        "selected")
    chosen = data.get("selected") if isinstance(data, dict) else None
    if not isinstance(chosen, list):
        return [], [(term, "unparseable triage output") for term, _, _ in candidates]
    chosen = {t.strip().lower() for t in chosen if isinstance(t, str)}
    return [term for term, _, _ in candidates if term.lower() in chosen], []


GLOSSARY_SYSTEM = [{"text": (
    "You are writing glossary entries for a document collection, the way a domain owner would "
    "after reading it, so that a newcomer can look up an unfamiliar term. Base each definition "
    "only on the snippets given for that term; relationships to other named things in the "
    "snippets are fine to mention. If a term has no snippets, or they do not establish its "
    "meaning, say so and mark it unknown.\n"
    'Reply with JSON exactly in this form: {"entries": [{"term": "...", "definition": "...", '
    '"kind": "...", "aliases": ["..."], "status": "established|ambiguous|unknown", '
    '"sources": ["doc_id#pN", ...]}, ...]}\n'
    "\"sources\" must only be pointers taken from the snippets given for that term. \"kind\" is "
    "a short category such as system, term, role, process, or acronym."
)}]


def _term_block(term, hits):
    if not hits:
        return f"Term: {term}\n  (no sourced snippets found)"
    lines = [f"Term: {term}"]
    lines.extend(f"  [{doc_id}#p{i}] {para}" for doc_id, i, para in hits)
    return "\n".join(lines)


def run_glossary_batch(custodian, terms, snippets_by_term, llm, usage):
    """terms: candidate terms in this batch. snippets_by_term: {term: [(doc_id, i, paragraph)]}.
    Returns (entries, skipped) where entries are dicts matching common.guides.GlossaryEntry
    fields and skipped is [(term, reason)]."""
    prompt = (
        f"Custodian: {custodian}\n\nDefine each of these {len(terms)} terms:\n\n"
        + "\n\n".join(_term_block(t, snippets_by_term[t]) for t in terms)
    )
    data, _ = call_json(llm, "answer", prompt, GLOSSARY_SYSTEM, f"guides:glossary:{custodian}", usage,
                        "entries")
    if not (isinstance(data, dict) and isinstance(data.get("entries"), list)):
        return [], [(t, "unparseable glossary batch output") for t in terms]

    by_term = {}
    for raw_entry in data["entries"]:
        if isinstance(raw_entry, dict) and isinstance(raw_entry.get("term"), str):
            by_term.setdefault(raw_entry["term"].strip().lower(), raw_entry)

    entries, skipped = [], []
    for term in terms:
        raw_entry = by_term.get(term.lower())
        if raw_entry is None:
            skipped.append((term, "missing from glossary response"))
            continue
        sent = {f"{doc_id}#p{i}" for doc_id, i, _ in snippets_by_term[term]}
        sources = [s for s in (raw_entry.get("sources") or []) if isinstance(s, str) and s in sent]
        status = raw_entry.get("status")
        if status not in STATUSES:
            status = "ambiguous"
        if not sources:
            status = "unknown"
        entries.append({
            "term": term,
            "aliases": [a for a in (raw_entry.get("aliases") or []) if isinstance(a, str)],
            "kind": str(raw_entry.get("kind") or "term"),
            "definition": str(raw_entry.get("definition") or ""),
            "status": status,
            "sources": sources,
        })
    return entries, skipped


CATALOG_SYSTEM = [{"text": (
    "Write a one or two sentence description of each document below, based only on what is "
    "shown of it. Describe that document only; do not generalize across documents or invent "
    "content not shown.\n"
    'Reply with JSON exactly in this form: {"descriptions": {"doc_id": "...", ...}}'
)}]


def run_catalog_batch(custodian, docs, texts, llm, cfg, usage):
    """docs: Doc objects for this batch. Returns (entries, skipped) where entries are dicts
    matching common.guides.CatalogEntry fields and skipped is [(doc_id, reason)]."""
    prompt = (
        f"Custodian: {custodian}\n\nDescribe each of these {len(docs)} documents:\n\n"
        + "\n\n".join(_doc_sample_block(d, texts[d.id], cfg["guides"]["catalog_doc_chars"])
                       for d in docs)
    )
    data, _ = call_json(llm, "rerank", prompt, CATALOG_SYSTEM, f"guides:catalog:{custodian}", usage,
                        "descriptions")
    descriptions = data.get("descriptions") if isinstance(data, dict) else None
    if not isinstance(descriptions, dict):
        return [], [(d.id, "unparseable catalog batch output") for d in docs]

    entries, skipped = [], []
    for doc in docs:
        description = descriptions.get(doc.id)
        if not isinstance(description, str) or not description.strip():
            skipped.append((doc.id, "missing or empty description"))
            continue
        entries.append({
            "doc_id": doc.id,
            "fields": mechanical_fields(custodian, doc.id, texts[doc.id]),
            "description": description.strip(),
        })
    return entries, skipped


CORPUS_GUIDE_SYSTEM = [{"text": (
    "You have just read the briefing card each custodian (document collection owner) published "
    "for their collection. Write the orientation briefing for a capable new investigator who "
    "will answer questions across all of them by searching and reading documents; they only "
    "read, and do not build indexes, databases or pipelines, or edit documents. Explain what "
    "each collection holds, which kinds of question each is the place to start, how the same "
    "systems, teams and people show up in each collection (in which fields or sections), and "
    "how to combine collections to answer a question none answers alone. Use only the material "
    "in the cards given; do not invent collections, fields or relationships not shown there. "
    "Reply with markdown prose; no required structure."
)}]


def run_corpus_guide(cards, llm, usage):
    """Returns (text, ok). Falls back to a mechanical summary if the model never returns text."""
    prompt = "\n\n".join(f"# {c} card\n\n{text}" for c, text in sorted(cards.items()))
    for _ in range(2):
        text = call_llm(llm, "answer", prompt, CORPUS_GUIDE_SYSTEM, "guides:corpus_guide", usage)
        if text and text.strip():
            return text.strip(), True
    fallback = "# Corpus guide\n\n" + "\n".join(f"- {c}: see {c}/guide.md" for c in sorted(cards))
    return fallback, False
