"""Locate for the B-series grep rungs: which documents a question is about, found by literal search.

A question is turned into UNITS: one unit per thing it names, each a list of alternative phrases.
For each phrase (Locator.locate):
  1. search the whole phrase (rg -i -F -w, document level); keep its documents if 0 < hits <= max_df;
  2. otherwise start from its rarest word (df <= max_df) and AND the phrase's other words, rare then
     common, skipping a word that would empty the set. Common words (df > max_df) only narrow inside
     a located set; they are returned as read words and never searched corpus-wide.
Candidates = union over units. If no unit locates anything: the least common word that occurs.

B3 (choose_units): the model picks the phrases under three rules, in up to 3 rounds:
  1. only words copied from the question (other phrases are rejected and reported back);
  2. words naming a type of document (per the corpus map) select a folder, not a phrase;
  3. after each round it sees every phrase's document count by folder, and may revise.
B4 (Locator.b4_locate): B3's phrases, possessives stripped, plus a rare-word guard: every G3 term.
"""
import json
import re
import subprocess
from pathlib import Path

from .search import deterministic_terms

POSSESSIVE = re.compile(r"(?<=\w)['’]s\b")

B3_SYSTEM = ("You choose search phrases for ripgrep over a folder of Markdown documents. Matching is literal, "
             "case-insensitive and whole-word.\n\nCorpus map (computed):\n")
B3_ASK = """Question: {q}

Rules:
1. Use only words copied from the question, in the order they appear. You may drop words; never add or change one.
2. A word that names a type of document in the corpus map (for example the kind of record a folder holds) is not a search word: list it under "type" with its folder.
3. You will be shown how many documents each phrase matches, by folder, and may revise.

Give one unit per distinct thing the question names; each unit is a list of 1-3 phrases. List under "read" the words that only say what to find out (not searched).
Reply with JSON only: {{"units": [["phrase", ...], ...], "type": {{"word": "folder"}}, "read": ["word", ...]}}"""
B3_REVISE = """Results:
{results}

A phrase with 0 documents should be shortened (drop words, keep the rarest). A phrase matching more than {max_df} documents is too broad to locate with: move its words to "read". Words must still come only from the question.
Reply with the same JSON, revised; add "done": true if nothing needs changing."""


def strip_possessive(phrase):
    return " ".join(POSSESSIVE.sub("", phrase).split())


class Locator:
    def __init__(self, corpus: Path, max_df_fraction: float = 0.05):
        self.corpus = Path(corpus)
        self.folder = {p.stem: p.parent.name for p in self.corpus.rglob("*.md")}
        self.folders = sorted(set(self.folder.values()))
        self.max_df_fraction = max_df_fraction
        self.max_df = max_df_fraction * len(self.folder)
        self._docs = {}

    def docs(self, phrase: str) -> frozenset:
        if phrase not in self._docs:
            out = subprocess.run(["rg", "-i", "-F", "-w", "-l", "-g", "*.md", phrase, str(self.corpus)],
                                 capture_output=True, text=True, check=False).stdout
            self._docs[phrase] = frozenset(Path(p).stem for p in out.split("\n") if p)
        return self._docs[phrase]

    def _phrase(self, phrase, steps, read):
        phrase = " ".join(phrase.split())
        if not phrase:
            return set()
        hits = self.docs(phrase)
        steps.append({"search": phrase, "docs": len(hits)})
        if 0 < len(hits) <= self.max_df:
            return set(hits)
        words = phrase.split()
        if len(words) == 1 and hits:
            read.append(phrase)
            return set()
        present = [(len(self.docs(w)), w) for w in dict.fromkeys(words) if self.docs(w)]
        rare = sorted((df, w) for df, w in present if df <= self.max_df)
        common = sorted((df, w) for df, w in present if df > self.max_df)
        read.extend(w for _, w in common)
        if not rare:
            return set()
        found = set(self.docs(rare[0][1]))
        steps.append({"search": rare[0][1], "docs": len(found)})
        for _, w in rare[1:] + common:  # common words only narrow inside what rare words found
            narrowed = found & self.docs(w)
            steps.append({"and": w, "docs": len(narrowed), "kept": bool(narrowed)})
            if narrowed:
                found = narrowed
        return found

    def locate(self, units):
        steps, read, candidates = [], [], set()
        for unit in units:
            for phrase in unit:
                candidates |= self._phrase(phrase, steps, read)
        if not candidates:
            words = {w for unit in units for p in unit for w in p.split() if self.docs(w)}
            if words:
                w = min(words, key=lambda w: (len(self.docs(w)), w))
                candidates = set(self.docs(w))
                steps.append({"fallback": w, "docs": len(candidates)})
        return {"candidates": sorted(candidates), "steps": steps, "read_words": sorted(set(read))}

    def b4_locate(self, question, model_units):
        units = [[strip_possessive(p) for p in u] for u in model_units]
        found = self.locate(units)
        guard = [strip_possessive(t) if self.docs(strip_possessive(t)) else t
                 for t in deterministic_terms(question, self.corpus, self.max_df_fraction)]
        extra = set().union(*[self.docs(t) for t in guard]) if guard else set()
        found["candidates"] = sorted(set(found["candidates"]) | extra)
        found["steps"] += [{"guard": t, "docs": len(self.docs(t))} for t in guard]
        return {"units": units, "guard": guard, **found}


def _words(text):
    return re.findall(r"\w+", text.lower())


def _plan(text):
    decoder, found = json.JSONDecoder(), None
    for i, ch in enumerate(text or ""):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except ValueError:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("units"), list):
                found = obj
    return found


def _check(plan, question, locator):
    allowed, lines, units = set(_words(question)), [], []
    for unit in plan.get("units", []):
        kept = []
        for p in unit if isinstance(unit, list) else []:
            if not isinstance(p, str) or not p.strip():
                continue
            if not set(_words(p)) <= allowed:
                lines.append(f'- "{p}": REJECTED (words not in the question: {sorted(set(_words(p)) - allowed)})')
                continue
            hits = locator.docs(" ".join(p.split()))
            by = ", ".join(f"{f} {sum(locator.folder[d] == f for d in hits)}" for f in locator.folders)
            lines.append(f'- "{p}": {len(hits)} documents ({by})')
            kept.append(p)
        if kept:
            units.append(kept)
    return units, "\n".join(lines) or "(no phrases)"


def choose_units(question, locator, llm, model, corpus_map, purpose="locate:B3"):
    """B3: the model's search phrases, after up to 3 rounds of document-count feedback."""
    system = [{"text": B3_SYSTEM + corpus_map}]
    messages = [{"role": "user", "content": [{"text": B3_ASK.format(q=question)}]}]
    calls, in_tok, out_tok, cost, units, rounds = 0, 0, 0, 0.0, [], 0
    for rounds in range(1, 4):
        r = llm.converse(model, messages, system=system, max_tokens=4000, purpose=purpose)
        calls, in_tok, out_tok, cost = calls + 1, in_tok + r.input_tokens, out_tok + r.output_tokens, cost + r.cost_usd
        plan = _plan(r.text)
        messages.append({"role": "assistant", "content": [{"text": r.text or "(empty)"}]})
        if plan is None:
            messages.append({"role": "user", "content": [{"text": "Reply with the JSON only."}]})
            continue
        units, results = _check(plan, question, locator)
        if plan.get("done") or rounds == 3:
            break
        messages.append({"role": "user", "content": [{"text": B3_REVISE.format(
            results=results, max_df=int(locator.max_df))}]})
    return {"units": units, "rounds": rounds, "llm_calls": calls, "input_tokens": in_tok,
            "output_tokens": out_tok, "cost_usd": cost,
            "transcript": [m["content"][0]["text"] for m in messages]}
