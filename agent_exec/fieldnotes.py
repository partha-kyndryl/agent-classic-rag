"""Field notes: before any question arrives, profile a corpus deterministically, let the model explore
it briefly, self-test what it learned on questions it writes itself, and revise. The notes are the only
corpus-specific guidance the E7 agent gets; its skill holds nothing that would not hold for any corpus.

  python -m agent_exec.fieldnotes --runs 3 --out runs/field_notes [--answer-model M]
"""
import argparse
import difflib
import hashlib
import json
import random
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .agent import build_system_prompt, run_agent
from .sandbox import DockerSandbox

SKILLS = Path(__file__).resolve().parent / "skills"
EXPLORE_TASK = (
    "No questions are known yet. Explore the corpus at /corpus and write field notes for the agent that "
    "will later answer questions over it. Reply with JSON only: "
    '{{"notes": "<markdown>", "self_test": [{{"question": "...", "answer": "...", "doc_id": "..."}}]}} '
    "with exactly {n} self-test items."
)
REVISE_SYSTEM = (
    "You revise field notes for a question-answering agent that searches a document corpus with code. "
    "Keep what the self-test showed works, fix or drop what misled it, keep the same section headings, "
    "stay under 900 words, and do not copy the self-test questions or answers into the notes. "
    "Reply with the revised markdown notes only."
)
SAMPLE_QUESTIONS_LINE = ("\n\nSample questions from the self-test, each with the document that answers it: "
                         "/guides/self_test_questions.jsonl\n")
_FM_KEY = re.compile(r"^([A-Za-z_][\w-]*)\s*:", re.M)


def _docs(root: Path):
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and not p.name.startswith("."))


def _split_front_matter(text):
    if text.startswith("---\n") and "\n---" in text[4:]:
        end = text.index("\n---", 4)
        return text[4:end], text[end + 4:]
    return "", text


def _title(path, text):
    fm, body = _split_front_matter(text)
    m = (re.search(r"^title:\s*\"?(.+?)\"?\s*$", fm, re.M) or re.search(r"^#\s+(.+)$", body, re.M)
         or re.search(r"<h1[^>]*>(.*?)</h1>", body, re.I | re.S))
    return (m.group(1) if m else path.stem).strip()


def _quantiles(values):
    v = sorted(values)
    pick = lambda q: v[min(len(v) - 1, int(q * len(v)))]
    return {"min": v[0], "p10": pick(.1), "p25": pick(.25), "median": pick(.5), "p75": pick(.75),
            "p90": pick(.9), "max": v[-1]}


def length_bands(root: Path) -> dict:
    """relative path -> length quartile 0..3 (by characters)."""
    docs = sorted(_docs(root), key=lambda p: (p.stat().st_size, str(p)))
    return {str(p.relative_to(root)): i * 4 // len(docs) for i, p in enumerate(docs)}


def profile(root: Path, seed: int = 0) -> dict:
    """Deterministic facts about a corpus: formats, folders, sizes, structure, duplication."""
    root = Path(root)
    docs = _docs(root)
    texts = {p: p.read_text(errors="replace") for p in docs}
    rel = {p: p.relative_to(root) for p in docs}
    has = {"heading": r"(?m)^#{1,6}\s|<h[1-6]", "table": r"(?m)^\|?\s*:?-{3,}:?\s*\||<table", "image": r"!\[|<img",
           "code_block": r"```|<pre", "link": r"https?://|\]\("}
    keys, titles, bodies = Counter(), Counter(), Counter()
    for p, t in texts.items():
        fm, body = _split_front_matter(t)
        keys.update(set(_FM_KEY.findall(fm)))
        titles[re.sub(r"\W+", " ", _title(p, t).lower()).strip()] += 1
        bodies[hashlib.sha256(body.strip().encode()).hexdigest()] += 1
    leaf = Counter(str(r.parent) for r in rel.values())
    by_top = defaultdict(list)
    for p in docs:
        by_top[rel[p].parts[0] if len(rel[p].parts) > 1 else "."].append(p)
    rng = random.Random(seed)
    n = len(docs)
    return {
        "documents": n,
        "file_types": dict(sorted(Counter(p.suffix.lower() for p in docs).items())),
        "folders": {"top": {k: len(v) for k, v in sorted(by_top.items())}, "leaf": dict(sorted(leaf.items())),
                    "leaf_count": len(leaf)},
        "chars": _quantiles([len(t) for t in texts.values()]),
        "paragraphs": _quantiles([len([x for x in re.split(r"\n\s*\n", t) if x.strip()]) for t in texts.values()]),
        "front_matter_keys": dict(keys.most_common(20)),
        "share_with": {k: sum(bool(re.search(rx, _split_front_matter(t)[1], re.I)) for t in texts.values()) / n
                       for k, rx in has.items()},
        "duplicate_titles_share": sum(c for c in titles.values() if c > 1) / n,
        "duplicate_bodies_share": sum(c for c in bodies.values() if c > 1) / n,
        "sample_titles": {k: [_title(p, texts[p]) for p in rng.sample(v, min(5, len(v)))] for k, v in by_top.items()},
    }


def stratified_sample(root: Path, seed: int = 0) -> list:
    """At least one document from every leaf folder, file type and length band."""
    root = Path(root)
    bands = length_bands(root)
    rng = random.Random(seed)
    by_leaf = defaultdict(list)
    for r in sorted(bands):
        by_leaf[str(Path(r).parent)].append(r)
    chosen = []
    for i, (_, members) in enumerate(sorted(by_leaf.items())):
        preferred = [r for r in members if bands[r] == i % 4] or members
        chosen.append(rng.choice(preferred))
    for key in (lambda r: Path(r).suffix.lower(), lambda r: bands[r]):
        covered = {key(r) for r in chosen}
        for value in sorted({key(r) for r in bands} - covered):
            chosen.append(rng.choice([r for r in sorted(bands) if key(r) == value]))
    return [{"path": r, "chars": (root / r).stat().st_size, "band": bands[r]} for r in sorted(set(chosen))]


def dir_sha256(d: Path) -> str:
    h = hashlib.sha256()
    for p in _docs(d):
        h.update(str(p.relative_to(d)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def _parse_draft(text: str) -> dict:
    data = json.loads(text[text.index("{"):text.rindex("}") + 1])
    if not isinstance(data.get("notes"), str) or not isinstance(data.get("self_test"), list):
        raise ValueError(f"explorer reply lacks notes or self_test: {text[:200]!r}")
    return data


def _revise_prompt(draft, results):
    lines = ["Draft field notes:", "", draft, "", "Self-test: an agent following the draft answered your questions.", ""]
    for i, r in enumerate(results, 1):
        lines += [f"Q{i}: {r['question']}", f"Expected: {r['answer']} (from {r['doc_id']})",
                  f"Agent's answer: {json.dumps(r['agent_answer'], ensure_ascii=False)[:500]}",
                  f"Cited: {', '.join(r['cited']) or 'nothing'}",
                  f"found the source document: {'yes' if r['found'] else 'no'}", "Commands it ran:"]
        lines += [f"- {c}" for c in r["commands"]] + [""]
    return "\n".join(lines)


def generate(cfg, corpus: Path, out: Path, llm, model, n_questions=5, explore_steps=10, selftest_steps=8, seed=0):
    from .system import investigate  # system imports this module for dir_sha256
    acfg = cfg["agent_exec"]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        ctx, notes_dir = Path(tmp) / "ctx", Path(tmp) / "notes"
        ctx.mkdir(), notes_dir.mkdir()
        prof, sample = profile(corpus, seed), stratified_sample(corpus, seed)
        (ctx / "profile.json").write_text(json.dumps(prof, indent=2, ensure_ascii=False))
        (ctx / "sample.txt").write_text("\n".join(f"/corpus/{s['path']}\t{s['chars']} chars\tlength band {s['band'] + 1} of 4"
                                                  for s in sample) + "\n")
        prompt = build_system_prompt(SKILLS / "notes_explorer.md", corpus, ctx)
        with DockerSandbox(corpus, ctx, **acfg["sandbox"]) as box:
            explore = run_agent(EXPLORE_TASK.format(n=n_questions), llm, model, box, prompt, explore_steps,
                                acfg["max_output_tokens"], purpose="fieldnotes:explore")
        if explore.error:
            raise RuntimeError(f"exploration failed: {explore.error}")
        draft = _parse_draft(explore.final_text)
        items = [{k: str(t[k]) for k in ("question", "answer", "doc_id")} for t in draft["self_test"][:n_questions]]
        (notes_dir / "field_notes.md").write_text(draft["notes"])
        results, cost = [], explore.cost_usd
        for i, t in enumerate(items):
            o = investigate(t["question"], skill="E7", corpus=corpus, guides=notes_dir, llm=llm, model=model,
                            acfg={**acfg, "max_steps": selftest_steps}, purpose=f"fieldnotes:selftest{i}")
            cited = [c.split("#")[0] for c in o.citations]
            results.append({**t, "found": t["doc_id"] in cited, "agent_answer": o.answer, "cited": cited,
                            "commands": [e["command"][:300] for s in o.run.steps for e in s["executions"]]})
            cost += o.run.cost_usd
        res = llm.converse(model, [{"role": "user", "content": [{"text": _revise_prompt(draft["notes"], results)}]}],
                           system=[{"text": REVISE_SYSTEM}], purpose="fieldnotes:revise")
        cost += res.cost_usd
    (out / "field_notes.md").write_text(res.text.strip() + SAMPLE_QUESTIONS_LINE)
    (out / "self_test_questions.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in items))
    (out / "generation.json").write_text(json.dumps(
        {"model": model, "corpus": str(corpus), "profile": prof, "sample": sample, "draft_notes": draft["notes"],
         "explore_steps": len(explore.steps), "self_test": results, "cost_usd": cost}, indent=2, ensure_ascii=False))
    return cost


def _sections(text):
    parts = re.split(r"(?m)^##\s+(.+)$", text)
    return {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def compare(texts: list) -> dict:
    """How much repeated generations differ: line similarity per pair and per section."""
    sim = lambda a, b: difflib.SequenceMatcher(None, a.splitlines(), b.splitlines()).ratio()
    pairs = [{"a": i + 1, "b": j + 1, "line_similarity": round(sim(texts[i], texts[j]), 3)}
             for i in range(len(texts)) for j in range(i + 1, len(texts))]
    secs = [_sections(t) for t in texts]
    sections = {}
    for name in sorted({k for s in secs for k in s}):
        present = [s[name] for s in secs if name in s]
        ratios = [sim(a, b) for i, a in enumerate(present) for b in present[i + 1:]]
        sections[name] = {"present_in": len(present),
                          "mean_line_similarity": round(statistics.mean(ratios), 3) if ratios else None}
    return {"pairs": pairs, "mean_line_similarity": round(statistics.mean(p["line_similarity"] for p in pairs), 3),
            "words": [len(t.split()) for t in texts], "sections": sections}


def main():
    from common.config import ROOT, load_config
    from common.corpus import ensure_work_corpus
    from common.llm import LLM
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--answer-model")
    args = ap.parse_args()
    cfg = load_config()
    if args.answer_model:
        cfg["models"]["answer"] = args.answer_model
    corpus, out, llm = ensure_work_corpus(cfg), ROOT / args.out, LLM(cfg)
    for i in range(1, args.runs + 1):
        if (out / f"run{i}" / "field_notes.md").is_file():
            continue
        cost = generate(cfg, corpus, out / f"run{i}", llm, cfg["models"]["answer"])
        print(f"[fieldnotes] run{i}: ${cost:.3f}")
    report = compare([(out / f"run{i}" / "field_notes.md").read_text() for i in range(1, args.runs + 1)])
    (out / "compare.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
