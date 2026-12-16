"""Profile stage (H5): mechanical, LLM-free statistics about one custodian's documents."""
import random
import re
from collections import Counter

import yaml

from common.corpus import paragraphs

HEX_RE = re.compile(r"(?<![0-9a-zA-Z])[0-9a-f]{6,}(?![0-9a-zA-Z])", re.IGNORECASE)
DIGITS_RE = re.compile(r"\d+")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n?", re.DOTALL)
HEADING2_RE = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
HEADING_ANY_RE = re.compile(r"^#+\s+(.+?)\s*$", re.MULTILINE)
BOLD_LABEL_RE = re.compile(r"\*\*([^*\n]+?):\*\*")
BOLD_LABEL_VALUE_RE = re.compile(r"\*\*([^*\n]+?):\*\*\s*(.*)")
WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
PAREN_EXPANSION_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]+(?:[ -][A-Z][A-Za-z0-9]+){0,3})\s\(([A-Z][A-Z0-9]{1,7})\)")
TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*\b")


def filename_pattern(stem: str) -> str:
    """A doc_id with digit runs and hex-looking hashes generalised, e.g.
    report_2027-02-05_Amber-Irwin_bd5a93bd -> report_#-#-#_Amber-Irwin_<hash>."""
    s = HEX_RE.sub("<hash>", stem)
    return DIGITS_RE.sub("#", s)


def parse_frontmatter(text: str) -> dict:
    m = FRONTMATTER_RE.match(text)
    if not m:
        return {}
    try:
        data = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        return {}
    return data if isinstance(data, dict) else {}


def _is_candidate_token(token: str) -> bool:
    if "-" in token and any(c.isupper() for c in token):
        return True
    if token.isupper() and len(token) >= 2:
        return True
    if re.search(r"[a-z0-9][A-Z]", token):  # internal caps: CamelCase
        return True
    return token[:1].isupper() and token[1:].islower() and len(token) >= 3


def candidate_tokens(text: str) -> set:
    found = {t for t in TOKEN_RE.findall(text) if _is_candidate_token(t)}
    for full, acronym in PAREN_EXPANSION_RE.findall(text):
        found.add(full.strip())
        found.add(acronym.strip())
    return found


def acronym_expansions(text: str) -> dict:
    return {acronym.strip(): full.strip() for full, acronym in PAREN_EXPANSION_RE.findall(text)}


def mechanical_fields(custodian: str, doc_id: str, text: str) -> dict:
    """Structured fields pulled straight from the document, no LLM."""
    if custodian == "reports":
        return parse_frontmatter(text)
    if custodian == "incidents":
        return {label.strip(): value.strip() for label, value in BOLD_LABEL_VALUE_RE.findall(text)}
    heading = HEADING_ANY_RE.search(text)
    return {"title": heading.group(1).strip() if heading else None,
            "type": "gitlab" if doc_id.startswith("gitlab_") else "kb_doc"}


def build_profile(custodian: str, docs: list, texts: dict) -> dict:
    """docs: list of common.corpus.Doc for this custodian. texts: {doc_id: text}."""
    filename_patterns = Counter()
    frontmatter_coverage = Counter()
    frontmatter_values: dict = {}
    headings = Counter()
    bold_labels = Counter()
    wikilink_count = 0
    candidate_doc_freq = Counter()
    expansions: dict = {}

    for doc in docs:
        text = texts[doc.id]
        filename_patterns[filename_pattern(doc.id)] += 1

        for field, value in parse_frontmatter(text).items():
            frontmatter_coverage[field] += 1
            values = value if isinstance(value, list) else [value]
            bucket = frontmatter_values.setdefault(field, Counter())
            for item in values:
                bucket[str(item)] += 1

        for heading in HEADING2_RE.findall(text):
            headings[heading.strip()] += 1
        for label in BOLD_LABEL_RE.findall(text):
            bold_labels[label.strip()] += 1
        wikilink_count += len(WIKILINK_RE.findall(text))

        for token in candidate_tokens(text):
            candidate_doc_freq[token] += 1
        expansions.update(acronym_expansions(text))

    return {
        "custodian": custodian,
        "doc_count": len(docs),
        "filename_patterns": dict(filename_patterns),
        "frontmatter_fields": {
            field: {"coverage": frontmatter_coverage[field], "values": dict(frontmatter_values[field])}
            for field in frontmatter_coverage
        },
        "headings": dict(headings.most_common(20)),
        "bold_labels": dict(bold_labels.most_common(20)),
        "wikilink_count": wikilink_count,
        "candidate_terms": dict(candidate_doc_freq),
        "acronym_expansions": expansions,
    }


def low_cardinality_fields(profile: dict, max_values: int) -> dict:
    """{field: [values]} for frontmatter fields with at most max_values distinct values."""
    return {field: sorted(info["values"]) for field, info in profile["frontmatter_fields"].items()
            if 0 < len(info["values"]) <= max_values}


def _sample_key(doc, text):
    fm = parse_frontmatter(text)
    date = None
    m = DATE_RE.search(doc.id)
    if m:
        date = m.group(0)[:7]  # year-month
    value = None
    for v in fm.values():
        if isinstance(v, (str, int, float)):
            value = str(v)
            break
        if isinstance(v, list) and v and isinstance(v[0], (str, int, float)):
            value = str(v[0])
            break
    return (filename_pattern(doc.id), date, value)


def stratified_sample(docs: list, texts: dict, size: int, seed: int) -> list:
    """~size docs spread across filename patterns, frontmatter values, and dates. Deterministic
    for a given seed; returns every doc when there are fewer than size."""
    if len(docs) <= size:
        return list(docs)

    strata: dict = {}
    for doc in docs:
        strata.setdefault(_sample_key(doc, texts[doc.id]), []).append(doc)

    rng = random.Random(seed)
    for bucket in strata.values():
        bucket.sort(key=lambda d: d.id)
        rng.shuffle(bucket)
    keys = sorted(strata, key=lambda k: tuple(str(x) for x in k))
    rng.shuffle(keys)

    picked = []
    while len(picked) < size:
        progressed = False
        for key in keys:
            bucket = strata[key]
            if bucket:
                picked.append(bucket.pop())
                progressed = True
                if len(picked) >= size:
                    break
        if not progressed:
            break
    return picked


def glossary_candidates(profile: dict, survey_terms: list, cfg: dict) -> list:
    """Candidate terms for the glossary: top candidate terms by document frequency, every value
    of low-cardinality frontmatter fields, the survey's terms, and known acronyms. Deduplicated,
    order preserved."""
    guides_cfg = cfg["guides"]
    ranked = sorted(profile["candidate_terms"].items(), key=lambda kv: (-kv[1], kv[0]))
    candidates = [term for term, _ in ranked[: guides_cfg["glossary_terms"]]]
    for values in low_cardinality_fields(profile, guides_cfg["low_cardinality_max"]).values():
        candidates += values
    candidates += list(survey_terms)
    candidates += list(profile["acronym_expansions"])

    seen, out = set(), []
    for term in candidates:
        if term and term not in seen:
            seen.add(term)
            out.append(term)
    return out


def term_snippets(term: str, docs: list, texts: dict, max_snippets: int, rng: random.Random) -> list:
    """Up to max_snippets (doc_id, paragraph_index, paragraph_text) for term as a whole word,
    case-insensitive, chosen deterministically from rng."""
    pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)
    hits = []
    for doc in sorted(docs, key=lambda d: d.id):
        for i, para in enumerate(paragraphs(texts[doc.id])):
            if pattern.search(para):
                hits.append((doc.id, i, para))
    if len(hits) > max_snippets:
        hits = rng.sample(hits, max_snippets)
        hits.sort(key=lambda h: (h[0], h[1]))
    return hits
