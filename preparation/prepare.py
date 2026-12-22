"""Custodian preparation pipeline (H5): build and maintain the published domain guides.

Reads only the work corpus (common.corpus.ensure_work_corpus) - never questions, gold, results,
or analysis. See tests/contract/test_guides.py for the output contract this writes to, and
common/guides.py for how Tyson/Holyfield load it.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from common.config import ROOT, load_config
from common.corpus import Corpus, ensure_work_corpus
from common.guides import GuideError, card_problems, load_guides
from common.ledger import Ledger
from common.llm import LLM

from preparation.llm_stages import (
    Usage, run_catalog_batch, run_corpus_guide, run_glossary_batch, run_survey, run_triage_batch,
)
from preparation.profile import (
    build_profile, direct_glossary_terms, glossary_candidates, stratified_sample, term_contexts,
    term_snippets,
)

STAGE_NAMES = ["profile", "survey", "glossary", "catalog", "corpus_guide"]


def _out_root(cfg, out):
    return Path(out) if out is not None else ROOT / cfg["guides"]["out"]


def _docs_by_custodian(corpus):
    groups = {}
    for doc in corpus.docs:
        groups.setdefault(doc.custodian, []).append(doc)
    return groups


def _load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _reused(reuse, custodian, name):
    """Rows of an earlier run's <custodian>/<name>, or [] when not reusing."""
    return _load_jsonl(reuse / custodian / name) if reuse else []


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _log_stage(ledger, operation, wall_s, cost_usd, phase="build", trigger="once"):
    ledger.log("holyfield", phase, operation, component="guides", trigger=trigger,
               wall_s=wall_s, cost_usd=cost_usd, notes="shared with tyson")
    print(f"[prepare] {operation}: {wall_s:.0f}s ${cost_usd:.4f}", file=sys.stderr, flush=True)


def _add_usage(target: Usage, source: Usage) -> None:
    target.calls += source.calls
    target.input_tokens += source.input_tokens
    target.output_tokens += source.output_tokens
    target.cost_usd += source.cost_usd


def _run_batches(batches, run_batch, max_workers):
    """batches: ordered list of positional-arg tuples for run_batch(*args, usage) -> (entries,
    skipped). Runs batches concurrently; each gets its own Usage (no shared mutable state across
    threads), so totals are merged in the calling thread once every batch has finished. Returns
    (entries, skipped, usage) with entries/skipped flattened in batch order regardless of which
    batch's call completes first."""
    local_usages = [Usage() for _ in batches]
    results = [None] * len(batches)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(run_batch, *args, local_usages[i]): i for i, args in enumerate(batches)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()

    usage = Usage()
    entries, skipped = [], []
    for (batch_entries, batch_skipped), batch_usage in zip(results, local_usages):
        entries.extend(batch_entries)
        skipped.extend(batch_skipped)
        _add_usage(usage, batch_usage)
    return entries, skipped, usage


def _run_in_passes(items, key, make_args, run_batch, sizes, workers):
    """Runs items in batches of sizes[0]; items a batch left undone get one more pass at each
    later size (gpt-oss sometimes reasons past its output limit on a large batch). Returns
    (results, skipped, usage); skipped is what the last pass left undone."""
    results, skipped, usage = [], [], Usage()
    todo = list(items)
    for size in sizes:
        if not todo:
            break
        batches = [make_args(todo[i:i + size]) for i in range(0, len(todo), size)]
        out, skipped, pass_usage = _run_batches(batches, run_batch, workers)
        results += out
        _add_usage(usage, pass_usage)
        left = {item for item, _ in skipped}
        todo = [x for x in todo if key(x) in left]
    return results, skipped, usage


def _smaller(size):
    return [size, max(1, size // 10)]


def _estimate_call(cfg, model_role, chars):
    price = cfg["pricing_per_mtok"][cfg["models"][model_role]]
    max_out = cfg["inference"]["max_output_tokens"]
    input_tokens = int(chars / 4)
    cost = input_tokens * price["input"] / 1e6 + max_out * price["output"] / 1e6
    return input_tokens, cost


def _dry_run_report(cfg, custodians, profiles):
    guides_cfg = cfg["guides"]

    def totals(model_role, n_calls, chars_per_call):
        tok = cost = 0
        for _ in range(n_calls):
            t, c = _estimate_call(cfg, model_role, chars_per_call)
            tok += t
            cost += c
        return {"calls": n_calls, "estimated_input_tokens": tok, "estimated_cost_usd": cost}

    report = {"profile": {"calls": 0, "estimated_input_tokens": 0, "estimated_cost_usd": 0.0}}

    survey_chars = guides_cfg["sample_size"] * guides_cfg["sample_doc_chars"]
    report["survey"] = totals("answer", len(custodians), survey_chars)

    # Triage only: how many terms it selects for definition is not known before it runs.
    triage_calls = 0
    triage_chars = guides_cfg["triage_batch_size"] * (2 * guides_cfg["triage_context_chars"] + 40)
    for custodian in custodians:
        n_terms = len(glossary_candidates(profiles[custodian], cfg))
        triage_calls += -(-n_terms // guides_cfg["triage_batch_size"])
    report["glossary"] = totals("answer", triage_calls, triage_chars)

    catalog_calls = 0
    catalog_chars = guides_cfg["catalog_batch_size"] * guides_cfg["catalog_doc_chars"]
    for custodian in custodians:
        n_docs = profiles[custodian]["doc_count"]
        catalog_calls += -(-n_docs // guides_cfg["catalog_batch_size"]) if n_docs else 0
    report["catalog"] = totals("rerank", catalog_calls, catalog_chars)

    report["corpus_guide"] = totals("answer", 1, len(custodians) * 2000)
    return report


def _write_guides(out_root, custodians, cards, glossary, catalog, corpus_guide_text):
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "corpus_guide.md").write_text(corpus_guide_text)
    for custodian in custodians:
        custodian_dir = out_root / custodian
        custodian_dir.mkdir(parents=True, exist_ok=True)
        (custodian_dir / "guide.md").write_text(cards.get(custodian, ""))
        _write_jsonl(custodian_dir / "glossary.jsonl", glossary.get(custodian, []))
        _write_jsonl(custodian_dir / "catalog.jsonl", catalog.get(custodian, []))


def _write_profiles(out_root, custodians, profiles):
    for custodian in custodians:
        custodian_dir = out_root / custodian
        custodian_dir.mkdir(parents=True, exist_ok=True)
        (custodian_dir / "profile.json").write_text(json.dumps(profiles[custodian], indent=2))


class _OutputLimit:
    """Gives every preparation call the guides' output limit: gpt-oss writes its reasoning into
    the output, so the default limit truncates the JSON answer."""

    def __init__(self, llm, max_tokens):
        self.llm, self.max_tokens = llm, max_tokens

    def converse(self, *args, max_tokens=None, **kw):
        return self.llm.converse(*args, max_tokens=max_tokens or self.max_tokens, **kw)


def prepare(cfg, llm, ledger, out=None, dry_run=False, reuse=None):
    llm = _OutputLimit(llm, cfg["guides"]["max_output_tokens"])
    out_root = _out_root(cfg, out)
    reuse = Path(reuse) if reuse else None
    work = ensure_work_corpus(cfg)
    corpus = Corpus(work)
    custodians = sorted(set(cfg["custodians"].values()))
    groups = _docs_by_custodian(corpus)
    texts = {doc.id: corpus.read(doc.id) for doc in corpus.docs}
    seed = cfg["guides"]["seed"]

    start = time.monotonic()
    profiles = {c: build_profile(c, groups.get(c, []), texts) for c in custodians}
    profile_wall = time.monotonic() - start

    if dry_run:
        return _dry_run_report(cfg, custodians, profiles)

    _log_stage(ledger, "profile", profile_wall, 0.0)

    skipped = []
    walls = {"profile": profile_wall}
    cards, survey_terms = {}, {}
    survey_usage = Usage()
    start = time.monotonic()
    for custodian in custodians:
        reused_card = reuse / custodian / "guide.md" if reuse else None
        if reused_card and reused_card.exists() and not card_problems(reused_card.read_text()):
            cards[custodian], survey_terms[custodian] = reused_card.read_text(), []
            continue
        sample = stratified_sample(groups.get(custodian, []), texts, cfg["guides"]["sample_size"], seed)
        card, terms, ok = run_survey(custodian, profiles[custodian], sample, texts, llm, cfg,
                                     survey_usage)
        if not ok:  # every later stage builds on the cards: stop before spending on them
            raise GuideError(f"{custodian}: the survey produced no usable card")
        cards[custodian] = card
        survey_terms[custodian] = terms
        # Each finished stage is written as it ends, so a run that dies later can --reuse it.
        (out_root / custodian).mkdir(parents=True, exist_ok=True)
        (out_root / custodian / "guide.md").write_text(card)
    walls["survey"] = time.monotonic() - start
    _log_stage(ledger, "survey", walls["survey"], survey_usage.cost_usd)

    workers = cfg["guides"]["workers"]

    glossary, triage = {}, {}
    glossary_usage = Usage()
    start = time.monotonic()
    for custodian in custodians:
        docs = groups.get(custodian, [])
        judged = {row["term"].lower(): row for row in _reused(reuse, custodian, "triage.jsonl")}
        candidates = [t for t in glossary_candidates(profiles[custodian], cfg)
                      if t.lower() not in judged]
        contexts = term_contexts(candidates, docs, texts, cfg["guides"]["triage_context_chars"])
        offered = [(t, profiles[custodian]["candidate_terms"].get(t, 0), contexts[t])
                   for t in candidates]
        selected, batch_skipped, usage = _run_in_passes(
            offered, lambda o: o[0], lambda part: (custodian, part, llm), run_triage_batch,
            _smaller(cfg["guides"]["triage_batch_size"]), workers)
        _add_usage(glossary_usage, usage)
        skipped.extend({"stage": "glossary", "custodian": custodian, "item": term, "reason": r}
                       for term, r in batch_skipped)
        unjudged = {term for term, _ in batch_skipped}  # left for a later run to judge
        chosen = {t.lower() for t in selected}
        triage[custodian] = list(judged.values()) + [
            {"term": t, "doc_freq": n, "selected": t.lower() in chosen}
            for t, n, _ in offered if t not in unjudged]

        kept = _reused(reuse, custodian, "glossary.jsonl")
        defined = {e["term"].lower() for e in kept}
        terms = []
        for t in (direct_glossary_terms(profiles[custodian], survey_terms[custodian], cfg)
                  + [r["term"] for r in triage[custodian] if r["selected"]]):
            if t.lower() not in defined:
                defined.add(t.lower())
                terms.append(t)
        rng = random.Random(seed)
        snippets = {term: term_snippets(term, docs, texts, cfg["guides"]["glossary_snippets"], rng,
                                        cfg["guides"]["glossary_snippet_chars"])
                   for term in terms}
        entries, batch_skipped, usage = _run_in_passes(
            terms, lambda t: t, lambda part: (custodian, part, snippets, llm), run_glossary_batch,
            _smaller(cfg["guides"]["glossary_batch_size"]), workers)
        glossary[custodian] = kept + entries
        skipped.extend({"stage": "glossary", "custodian": custodian, "item": term, "reason": r}
                       for term, r in batch_skipped)
        _write_jsonl(out_root / custodian / "triage.jsonl", triage[custodian])
        _write_jsonl(out_root / custodian / "glossary.jsonl", glossary[custodian])
        _add_usage(glossary_usage, usage)
    walls["glossary"] = time.monotonic() - start
    _log_stage(ledger, "glossary", walls["glossary"], glossary_usage.cost_usd)

    catalog = {}
    catalog_usage = Usage()
    start = time.monotonic()
    for custodian in custodians:
        docs = sorted(groups.get(custodian, []), key=lambda d: d.id)
        reused = {e["doc_id"]: e for e in _reused(reuse, custodian, "catalog.jsonl")}
        todo = [d for d in docs if d.id not in reused]
        batch_size = cfg["guides"]["catalog_batch_size"]
        # A fresh run describes documents in batches; any left undescribed (and every document a
        # reused catalog lacks) gets exactly one more attempt, on its own.
        new_entries, batch_skipped, usage = _run_in_passes(
            todo, lambda d: d.id, lambda part: (custodian, part, texts, llm, cfg), run_catalog_batch,
            [1] if reuse else [batch_size, 1], workers)
        _add_usage(catalog_usage, usage)
        catalog[custodian] = sorted(list(reused.values()) + new_entries, key=lambda e: e["doc_id"])
        _write_jsonl(out_root / custodian / "catalog.jsonl", catalog[custodian])
        skipped.extend({"stage": "catalog", "custodian": custodian, "item": doc_id, "reason": r}
                       for doc_id, r in batch_skipped)
    walls["catalog"] = time.monotonic() - start
    _log_stage(ledger, "catalog", walls["catalog"], catalog_usage.cost_usd)

    corpus_guide_usage = Usage()
    start = time.monotonic()
    corpus_guide_text, corpus_guide_ok = run_corpus_guide(cards, llm, corpus_guide_usage)
    if not corpus_guide_ok:
        skipped.append({"stage": "corpus_guide", "custodian": None, "item": "corpus_guide",
                        "reason": "unparseable corpus guide output"})
    walls["corpus_guide"] = time.monotonic() - start
    _log_stage(ledger, "corpus_guide", walls["corpus_guide"], corpus_guide_usage.cost_usd)

    _write_guides(out_root, custodians, cards, glossary, catalog, corpus_guide_text)
    for custodian in custodians:
        _write_jsonl(out_root / custodian / "triage.jsonl", triage[custodian])
    _write_profiles(out_root, custodians, profiles)

    usages = {"profile": Usage(), "survey": survey_usage, "glossary": glossary_usage,
              "catalog": catalog_usage, "corpus_guide": corpus_guide_usage}
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": {"answer": cfg["models"]["answer"], "rerank": cfg["models"]["rerank"]},
        "stages": {name: {**asdict(usages[name]), "wall_s": walls.get(name, 0.0)}
                  for name in STAGE_NAMES},
        "skipped": skipped,
        "reused_from": str(reuse) if reuse else None,
        "corpus_fingerprint": {doc.id: hashlib.sha256(texts[doc.id].encode()).hexdigest()
                               for doc in corpus.docs},
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    doc_ids = {c: {doc.id for doc in groups.get(c, [])} for c in custodians}
    load_guides(out_root, custodians, doc_ids)  # fail loudly if invalid
    return manifest


def _detect_drift(old_profile, new_profile, min_doc_freq):
    """Readable drift descriptions, new frontmatter values (defined directly), and new shared
    terms (offered to triage). None for old_profile (nothing built yet) -> no drift."""
    if old_profile is None:
        return [], [], []
    flags, to_glossary, new_terms = [], [], []

    for pattern in sorted(set(new_profile["filename_patterns"]) - set(old_profile["filename_patterns"])):
        flags.append(f"new filename pattern: {pattern}")

    old_fields = old_profile["frontmatter_fields"]
    for field, info in new_profile["frontmatter_fields"].items():
        if field not in old_fields:
            flags.append(f"new frontmatter field: {field}")
            continue
        for value in sorted(set(info["values"]) - set(old_fields[field]["values"])):
            flags.append(f"new frontmatter value: {field}={value}")
            to_glossary.append(value)

    old_terms = old_profile["candidate_terms"]
    for term in sorted(set(new_profile["candidate_terms"]) - set(old_terms)):
        if new_profile["candidate_terms"][term] >= min_doc_freq:
            flags.append(f"new candidate term: {term}")
            new_terms.append(term)

    return flags, to_glossary, new_terms


def update(changes, cfg, llm, ledger, out=None):
    llm = _OutputLimit(llm, cfg["guides"]["max_output_tokens"])
    out_root = _out_root(cfg, out)
    work = ensure_work_corpus(cfg)
    corpus = Corpus(work)
    groups = _docs_by_custodian(corpus)
    texts = {doc.id: corpus.read(doc.id) for doc in corpus.docs}

    by_custodian = {}
    for change in changes:
        parts = Path(change.path).parts
        custodian = cfg["custodians"].get(parts[0]) if parts else None
        if custodian is None:
            continue
        by_custodian.setdefault(custodian, []).append((change.op, Path(change.path).stem))

    summary = {"reprofiled": [], "catalog_removed": [], "catalog_regenerated": [],
              "flagged_drift": {}, "glossary_added": [], "cards_regenerated": []}
    skipped = []
    manifest_path = out_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    fingerprint = manifest.setdefault("corpus_fingerprint", {})

    for custodian, ops in by_custodian.items():
        custodian_dir = out_root / custodian
        profile_path = custodian_dir / "profile.json"
        old_profile = json.loads(profile_path.read_text()) if profile_path.exists() else None

        start = time.monotonic()
        new_profile = build_profile(custodian, groups.get(custodian, []), texts)
        custodian_dir.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(json.dumps(new_profile, indent=2))
        summary["reprofiled"].append(custodian)
        _log_stage(ledger, "reprofile", time.monotonic() - start, 0.0, phase="maintain",
                  trigger="per_change")

        catalog_path = custodian_dir / "catalog.jsonl"
        catalog_entries = {entry["doc_id"]: entry for entry in _load_jsonl(catalog_path)}
        for op, doc_id in ops:
            if op == "delete":
                if catalog_entries.pop(doc_id, None) is not None:
                    summary["catalog_removed"].append(doc_id)
                fingerprint.pop(doc_id, None)

        docs_by_id = {doc.id: doc for doc in groups.get(custodian, [])}
        batch_docs = [docs_by_id[doc_id] for op, doc_id in ops
                     if op in ("add", "modify") and doc_id in docs_by_id]
        if batch_docs:
            start = time.monotonic()
            batch_size = cfg["guides"]["catalog_batch_size"]
            batches = [(custodian, batch_docs[i:i + batch_size], texts, llm, cfg)
                      for i in range(0, len(batch_docs), batch_size)]
            entries, batch_skipped, catalog_usage = _run_batches(batches, run_catalog_batch,
                                                                  cfg["guides"]["workers"])
            for entry in entries:
                catalog_entries[entry["doc_id"]] = entry
                summary["catalog_regenerated"].append(entry["doc_id"])
                fingerprint[entry["doc_id"]] = hashlib.sha256(texts[entry["doc_id"]].encode()) \
                    .hexdigest()
            skipped.extend({"stage": "catalog", "custodian": custodian, "item": doc_id,
                            "reason": r} for doc_id, r in batch_skipped)
            _log_stage(ledger, "update_catalog", time.monotonic() - start, catalog_usage.cost_usd,
                      phase="maintain", trigger="per_change")
        _write_jsonl(catalog_path, sorted(catalog_entries.values(), key=lambda e: e["doc_id"]))

        flags, to_glossary, new_terms = _detect_drift(old_profile, new_profile,
                                                      cfg["guides"]["min_doc_freq"])
        if flags:
            summary["flagged_drift"][custodian] = flags

        if new_terms:
            start = time.monotonic()
            contexts = term_contexts(new_terms, groups.get(custodian, []), texts,
                                     cfg["guides"]["triage_context_chars"])
            offered = [(t, new_profile["candidate_terms"][t], contexts[t]) for t in new_terms]
            size = cfg["guides"]["triage_batch_size"]
            batches = [(custodian, offered[i:i + size], llm) for i in range(0, len(offered), size)]
            selected, batch_skipped, triage_usage = _run_batches(batches, run_triage_batch,
                                                                 cfg["guides"]["workers"])
            to_glossary += selected
            skipped.extend({"stage": "glossary", "custodian": custodian, "item": term,
                            "reason": r} for term, r in batch_skipped)
            _log_stage(ledger, "update_triage", time.monotonic() - start, triage_usage.cost_usd,
                      phase="maintain", trigger="per_change")

        if to_glossary:
            glossary_path = custodian_dir / "glossary.jsonl"
            glossary_entries = {entry["term"]: entry for entry in _load_jsonl(glossary_path)}
            rng = random.Random(cfg["guides"]["seed"])
            snippets = {term: term_snippets(term, groups.get(custodian, []), texts,
                                            cfg["guides"]["glossary_snippets"], rng,
                                            cfg["guides"]["glossary_snippet_chars"])
                       for term in to_glossary}
            start = time.monotonic()
            batch_size = cfg["guides"]["glossary_batch_size"]
            batches = [(custodian, to_glossary[i:i + batch_size], snippets, llm)
                      for i in range(0, len(to_glossary), batch_size)]
            entries, batch_skipped, glossary_usage = _run_batches(batches, run_glossary_batch,
                                                                   cfg["guides"]["workers"])
            for entry in entries:
                glossary_entries[entry["term"]] = entry
                summary["glossary_added"].append(entry["term"])
            skipped.extend({"stage": "glossary", "custodian": custodian, "item": term,
                            "reason": r} for term, r in batch_skipped)
            _log_stage(ledger, "update_glossary", time.monotonic() - start, glossary_usage.cost_usd,
                      phase="maintain", trigger="per_change")
            _write_jsonl(glossary_path, sorted(glossary_entries.values(), key=lambda e: e["term"]))

            card_usage = Usage()
            start = time.monotonic()
            sample = stratified_sample(groups.get(custodian, []), texts,
                                       cfg["guides"]["sample_size"], cfg["guides"]["seed"])
            card, _, ok = run_survey(custodian, new_profile, sample, texts, llm, cfg, card_usage)
            if ok:
                (custodian_dir / "guide.md").write_text(card)
                summary["cards_regenerated"].append(custodian)
            _log_stage(ledger, "update_card", time.monotonic() - start, card_usage.cost_usd,
                      phase="maintain", trigger="per_change")

    manifest.setdefault("skipped", []).extend(skipped)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--reuse", help="earlier guides folder: keep its complete cards, triage "
                    "decisions, glossary entries and catalog entries; do only what it lacks")
    args = ap.parse_args(argv)

    cfg = load_config()
    ledger = Ledger(cfg)
    llm = LLM(cfg)

    if args.dry_run:
        report = prepare(cfg, llm, ledger, out=args.out, dry_run=True)
        for stage, info in report.items():
            print(f"{stage}: calls={info['calls']} "
                 f"estimated_input_tokens={info['estimated_input_tokens']} "
                 f"estimated_cost_usd={info['estimated_cost_usd']:.4f}")
        return

    manifest = prepare(cfg, llm, ledger, out=args.out, dry_run=False,
                       reuse=args.reuse)
    print(f"wrote guides to {_out_root(cfg, args.out)} (generated_at={manifest['generated_at']})")


if __name__ == "__main__":
    main()
