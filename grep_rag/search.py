"""The deterministic layer of the grep baseline: question analysis (spaCy), whole-corpus search
(ripgrep), passages of +-N lines around every match (merged), and their rendering with the
scorer's paragraph pointers. Nothing here calls an LLM."""
import math
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

SKIP_ENTITY_LABELS = {"DATE", "TIME", "CARDINAL", "ORDINAL", "PERCENT", "QUANTITY", "MONEY"}
IDENTIFIER_RE = re.compile(
    r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)+"   # dotted, hyphenated, path-like
    r"|\b\w*\d\w*\b"                         # carries a digit
    r"|\b[A-Za-z]+[a-z][A-Z]\w*\b"           # internal capitals: PostgreSQL, qwenMax
    r"|\b[A-Z]{2,}\b")                       # acronym
QUOTED_RE = re.compile(r"[\"“‘']([^\"”’']{2,})[\"”’']")


@lru_cache(maxsize=1)
def _nlp():
    import spacy
    return spacy.load("en_core_web_sm")


def _dedupe(items):
    seen, out = set(), []
    for item in items:
        item = item.strip()
        if item and item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out


def analyse(question: str) -> dict:
    """spaCy's reading of the question: entities, proper-noun runs, identifiers, noun chunks, and
    content nouns; `candidates` is their de-duplicated union, most specific kinds first."""
    doc = _nlp()(question)
    entities = [e.text for e in doc.ents if e.label_ not in SKIP_ENTITY_LABELS]
    proper, run = [], []
    for token in list(doc) + [None]:
        if token is not None and token.pos_ == "PROPN":
            run.append(token.text)
        elif run:
            proper.append(" ".join(run))
            run = []
    identifiers = IDENTIFIER_RE.findall(question) + QUOTED_RE.findall(question)
    nouns = [t.text for t in doc if t.pos_ in ("NOUN", "PROPN") and not t.is_stop]
    return {"entities": _dedupe(entities), "proper_nouns": _dedupe(proper),
            "identifiers": _dedupe(identifiers), "noun_chunks": _dedupe(c.text for c in doc.noun_chunks),
            "nouns": _dedupe(nouns),
            "candidates": _dedupe(entities + proper + identifiers + nouns)}


def _rg(args, corpus):
    return subprocess.run(["rg", "-i", "-F", "-w", "-g", "*.md", *args, str(corpus)],
                          capture_output=True, text=True, check=False).stdout


def document_frequency(term: str, corpus: Path) -> int:
    return len(_rg(["-l", "-e", term], corpus).splitlines())


def deterministic_terms(question: str, corpus: Path, max_df: float) -> list:
    """spaCy candidates that occur in the corpus and in at most max_df of its documents (a word in
    more documents than that does not narrow the search). If every candidate is that common, the
    least common one is kept."""
    n_docs = len(list(Path(corpus).rglob("*.md")))
    df = {t: document_frequency(t, corpus) for t in analyse(question)["candidates"]}
    present = [t for t in df if df[t] > 0]
    kept = [t for t in present if df[t] <= max_df * n_docs]
    if not kept and present:
        kept = [min(present, key=lambda t: df[t])]
    return kept


@dataclass
class Passage:
    doc_id: str
    collection: str
    start: int          # 1-based, inclusive
    end: int
    lines: list         # the whole document's lines
    paragraph_of: list  # paragraph index per line (None for blank lines)

    def render(self) -> str:
        out = [f"=== {self.doc_id} ({self.collection}) lines {self.start}-{self.end} ==="]
        marked = None
        for n in range(self.start, self.end + 1):
            p = self.paragraph_of[n - 1]
            begins = p is not None and p != marked
            if begins:
                marked = p
            marker = f"[{self.doc_id}#p{p}] " if begins else ""
            out.append(f"{n}: {marker}{self.lines[n - 1]}")
        return "\n".join(out)


def paragraph_numbers(lines: list) -> list:
    """Paragraph index of each line, numbered as common.corpus.paragraphs numbers them."""
    out, index, inside = [], -1, False
    for line in lines:
        if not line.strip():
            out.append(None)
            inside = False
            continue
        if not inside:
            index, inside = index + 1, True
        out.append(index)
    return out


def _frontmatter_end(lines: list):
    if lines and lines[0].strip() == "---":
        for n, line in enumerate(lines[1:], start=2):
            if line.strip() == "---":
                return n
    return None


def passages(corpus: Path, terms: list, context: int, frontmatter: bool) -> list:
    """Every line of the corpus matching any term (case-insensitive, whole word), with `context`
    lines either side; overlapping or adjacent windows in a file are merged. With frontmatter,
    each matched file's frontmatter block is added as a window too."""
    corpus = Path(corpus)
    hits = {}
    for row in _rg(["-n", "--no-heading", "--sort", "path",
                    *[a for t in terms for a in ("-e", t)]], corpus).splitlines():
        path, line_no, _ = row.split(":", 2)
        hits.setdefault(path, []).append(int(line_no))
    found = []
    for path in sorted(hits):
        lines = Path(path).read_text(errors="replace").split("\n")
        windows = [(max(1, n - context), min(len(lines), n + context)) for n in hits[path]]
        end = _frontmatter_end(lines) if frontmatter else None
        if end:
            windows.append((1, end))
        merged = []
        for lo, hi in sorted(windows):
            if merged and lo <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        rel = Path(path).relative_to(corpus)
        numbers = paragraph_numbers(lines)
        found += [Passage(rel.stem, rel.parts[0], lo, hi, lines, numbers) for lo, hi in merged]
    return found


@lru_cache(maxsize=1)
def _encoding(name="o200k_harmony"):
    import tiktoken
    return tiktoken.get_encoding(name)


def count_tokens(text: str) -> int:
    """Exact token count under gpt-oss's tokenizer (o200k_harmony)."""
    return len(_encoding().encode(text, disallowed_special=()))


WORD_RE = re.compile(r"\w+")


def split_fields(text: str) -> dict:
    """A document's BM25F fields: its frontmatter block, its markdown heading lines, the rest."""
    lines = text.split("\n")
    end = _frontmatter_end(lines) or 0
    rest = lines[end:]
    return {"frontmatter": "\n".join(lines[:end]),
            "headings": "\n".join(l for l in rest if l.lstrip().startswith("#")),
            "body": "\n".join(l for l in rest if not l.lstrip().startswith("#"))}


def _field_index(corpus: str):
    """Fields and lengths of every document, rebuilt whenever the corpus changes."""
    paths = list(Path(corpus).rglob("*.md"))
    return _field_index_at(corpus, len(paths), max((q.stat().st_mtime_ns for q in paths), default=0))


@lru_cache(maxsize=2)
def _field_index_at(corpus: str, n_files: int, latest_mtime: int):
    docs = {}
    for path in Path(corpus).rglob("*.md"):
        fields = split_fields(path.read_text(errors="replace"))
        docs[path.stem] = {f: (t.lower(), len(WORD_RE.findall(t))) for f, t in fields.items()}
    avg = {}
    for f in ("frontmatter", "headings", "body"):
        lengths = [d[f][1] for d in docs.values() if d[f][1]]
        avg[f] = sum(lengths) / len(lengths) if lengths else 1.0
    return docs, avg


def bm25f_scores(corpus: Path, terms: list, doc_ids: list, k1: float, b: float, weights: dict) -> dict:
    """BM25F (Robertson & Zaragoza 2009, section 3.5) of each document for the query `terms`, with
    corpus-wide statistics. A term matches as rg matches it: case-insensitive, whole word."""
    docs, avg = _field_index(str(corpus))
    n = len(docs)
    scores = {d: 0.0 for d in doc_ids}
    for term in terms:
        rx = re.compile(r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)")
        tf = {d: {f: len(rx.findall(text)) for f, (text, _) in fields.items()}
              for d, fields in docs.items()}
        df = sum(1 for counts in tf.values() if any(counts.values()))
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        for d in doc_ids:
            pseudo = sum(weights[f] * tf[d][f] / (1 - b + b * docs[d][f][1] / avg[f])
                         for f in weights if tf[d][f])
            scores[d] += idf * pseudo / (k1 + pseudo)
    return scores
