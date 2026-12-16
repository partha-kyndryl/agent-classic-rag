"""Custodians' published domain guides: the 'data as a product' documentation (H5).

Each custodian publishes a card (fixed sections, always in the investigator's prompt), a glossary
and a file catalog. Both Holyfield and Tyson consume them. Layout: see tests/contract/test_guides.py.
The guides help an investigator navigate; the original documents remain the only citable evidence.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CARD_SECTIONS = ["Domain overview", "Information landscape", "How documents are organised",
                 "Structural metadata", "Consumption guide", "Sample questions"]
STATUSES = {"established", "ambiguous", "unknown"}
POINTER_RE = re.compile(r"^([A-Za-z0-9_.\-]+)#p\d+$")


class GuideError(ValueError):
    pass


@dataclass
class GlossaryEntry:
    term: str
    aliases: list
    kind: str
    definition: str
    status: str
    sources: list
    custodian: str = ""


@dataclass
class CatalogEntry:
    doc_id: str
    description: str
    fields: dict = field(default_factory=dict)
    custodian: str = ""


@dataclass
class Guides:
    corpus_guide: str
    cards: dict
    glossary: list
    catalog: dict
    manifest: dict

    def glossary_for(self, text):
        """Entries whose term or an alias appears in text as a whole word, case-insensitive."""
        found = []
        for entry in self.glossary:
            names = [entry.term, *entry.aliases]
            pattern = r"(?<!\w)(" + "|".join(re.escape(n) for n in names if n) + r")(?!\w)"
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                found.append((match.start(), entry))
        return [entry for _, entry in sorted(found, key=lambda pair: pair[0])]


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] \
        if path.exists() else []


def _read(root, custodians):
    root = Path(root)
    glossary, catalog, cards = [], [], {}
    for c in custodians:
        cards[c] = (root / c / "guide.md").read_text() if (root / c / "guide.md").exists() else ""
        glossary += [GlossaryEntry(**{**e, "custodian": c}) for e in _jsonl(root / c / "glossary.jsonl")]
        catalog += [CatalogEntry(**{**e, "custodian": c}) for e in _jsonl(root / c / "catalog.jsonl")]
    corpus = root / "corpus_guide.md"
    manifest = root / "manifest.json"
    return (corpus.read_text() if corpus.exists() else "", cards, glossary, catalog,
            json.loads(manifest.read_text()) if manifest.exists() else {})


def card_problems(text):
    """Sections of a custodian card that are missing or have no text."""
    bodies = dict(re.findall(r"^## (.+?)\s*$\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL))
    return ([f"missing section '{s}'" for s in CARD_SECTIONS if s not in bodies]
            + [f"empty section '{s}'" for s in CARD_SECTIONS if s in bodies and not bodies[s].strip()])


def validate(root, custodians, doc_ids=None):
    """Problems with the published guides, as readable strings. doc_ids: {custodian: {doc_id}}."""
    corpus, cards, glossary, catalog, _ = _read(root, custodians)
    problems = [] if corpus.strip() else ["corpus_guide.md is missing or empty"]
    for c, text in cards.items():
        problems += [f"{c}/guide.md: {p}" for p in card_problems(text)]
    for e in glossary:
        where = f"{e.custodian} glossary '{e.term}'"
        if e.status not in STATUSES:
            problems.append(f"{where}: status {e.status!r} not in {sorted(STATUSES)}")
        if e.status != "unknown" and not e.sources:
            problems.append(f"{where}: a definition needs at least one source pointer, or status 'unknown'")
        for s in e.sources:
            m = POINTER_RE.match(s)
            if not m:
                problems.append(f"{where}: source {s!r} is not a doc_id#pN pointer")
            elif doc_ids is not None and m.group(1) not in doc_ids.get(e.custodian, ()):
                problems.append(f"{where}: source {s!r} is not a document of {e.custodian}")
    seen = set()
    for e in catalog:
        if e.doc_id in seen:
            problems.append(f"catalog: {e.doc_id} listed twice")
        seen.add(e.doc_id)
        if doc_ids is not None and e.doc_id not in doc_ids.get(e.custodian, ()):
            problems.append(f"{e.custodian} catalog: {e.doc_id} is not a document of {e.custodian}")
        if not e.description.strip():
            problems.append(f"{e.custodian} catalog: {e.doc_id} has an empty description")
    return problems


def load_guides(root, custodians, doc_ids=None) -> Guides:
    problems = validate(root, custodians, doc_ids)
    if problems:
        raise GuideError("; ".join(problems[:20]))
    corpus, cards, glossary, catalog, manifest = _read(root, custodians)
    return Guides(corpus, cards, glossary, {e.doc_id: e for e in catalog}, manifest)
