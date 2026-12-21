"""Holyfield E-series: one agent, one run_bash tool, a Docker sandbox over the work corpus and the
custodians' guides. No index, no chunking, no retrieval pipeline. Rungs differ only in the skill:

  E1: plan and write minimal code (skills/E1.md)
  E2: E1 + explicit instructions to use /guides first
  E3: E1 + consolidate each phase into one richer Python script
  E4: E2 + E3
  E5: E3 + strict abstention, atomic list items, exhaustive two-hop fan-out
  E5-noguides: E5 with no /guides mounted (ablation)
  E5-mesh: E5 over the 20-domain Data Mesh corpus (EntLORE's 3 collections + 17 synthetic domains)
  E6: E5 + print the one to three answering articles in full before answering (added after WixQA)
  E7: a corpus-agnostic skill + the corpus's frozen field notes (agent_exec/fieldnotes.py), no guides
  E7-nonotes: the E7 skill alone (ablation)
  E9: E7-nonotes, answering as the expert: "answer comprehensively" replaces "print only what you use"
"""
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from common.config import ROOT
from common.corpus import ensure_work_corpus, paragraphs
from common.prompts import parse_answer
from common.records import AnswerRecord, trace_file

from .agent import Run, build_system_prompt, run_agent
from .datamesh import mesh_corpus
from .sandbox import DockerSandbox

SKILLS = Path(__file__).resolve().parent / "skills"
RUNGS = {"E1": ("E1", True), "E2": ("E2", True), "E3": ("E3", True), "E4": ("E4", True),
         "E5": ("E5", True), "E5-noguides": ("E5", False),
         "E5-mesh": ("E5", True), "E6": ("E6", True),
         "E7": ("E7", "notes"), "E7-nonotes": ("E7", False),
         "E8": ("E8", False), "E9": ("E9", False)}  # rung -> (skill, /guides: True, "notes" or False)
MESH_RUNGS = {"E5-mesh"}


def _rung(rung):
    if rung not in RUNGS:
        raise ValueError(f"unknown rung: {rung!r}")
    return RUNGS[rung]


def normalize_citation(raw: str) -> str:
    """'knowledge_base/kb_doc_x.md#p3' -> 'kb_doc_x#p3': the model often cites the file path."""
    s = raw.strip().rsplit("/", 1)[-1]
    doc, sep, para = s.partition("#p")
    return (doc[:-3] if doc.endswith(".md") else doc) + sep + para


def citation_check(folders):
    """A check for run_agent: names each cited paragraph that is not in the mounted corpus."""
    def check(final_text):
        _, citations, abstained = parse_answer(final_text, normalize=normalize_citation)
        if abstained or not citations:
            return None
        docs = {p.stem: p for f in folders for p in Path(f).rglob("*.md")}
        bad = []
        for c in dict.fromkeys(citations):
            doc, _, para = c.partition("#p")
            if doc not in docs:
                bad.append(f"{c} (no document {doc!r} in /corpus)")
            elif not para.isdigit() or int(para) >= len(paragraphs(docs[doc].read_text())):
                n = len(paragraphs(docs[doc].read_text()))
                bad.append(f"{c} ({doc} has paragraphs p0..p{n - 1}: blank-line separated, from p0)")
        if not bad:
            return None
        return ("These citations do not point to a paragraph in the corpus: " + "; ".join(bad)
                + ". Check them, then reply again with your final JSON answer.")
    return check


@dataclass
class Outcome:
    answer: object
    citations: list
    abstained: bool
    run: Run
    faq_hit: bool = False
    prompt_chars: int = 0
    latency_s: float = 0.0
    trace: dict = field(default_factory=dict)


def investigate(question, *, skill, corpus, guides, llm, model, acfg, purpose, faq=None) -> Outcome:
    """Answer one question: a verified FAQ answer if one is fresh, otherwise the agent.

    corpus is a folder, or {domain: folder} for a partitioned corpus; guides may be None.
    """
    start = time.monotonic()
    folders = list(corpus.values()) if isinstance(corpus, dict) else [corpus]
    hit = faq.lookup_exact(question, visible=folders) if faq is not None else None
    if hit is not None:
        return Outcome(hit["answer"], list(hit.get("citations", [])), False, Run(), faq_hit=True,
                       latency_s=time.monotonic() - start)
    skill_path = SKILLS / f"{skill}.md"
    prompt = build_system_prompt(skill_path, corpus, guides)
    with DockerSandbox(corpus, guides, **acfg["sandbox"]) as sandbox:
        run = run_agent(question, llm, model, sandbox, prompt, acfg["max_steps"],
                        acfg["max_output_tokens"], purpose=purpose, check=citation_check(folders))
        image_id = getattr(sandbox, "image_id", None)
    answer, citations, abstained = ("", [], False) if run.error else \
        parse_answer(run.final_text, normalize=normalize_citation)
    trace = {"question": question, "model": model, "system_prompt_chars": len(prompt),
             "skill_sha256": hashlib.sha256(skill_path.read_bytes()).hexdigest(),
             "sandbox_image_id": image_id,
             "error": run.error, "final_text": run.final_text, "steps": run.steps}
    return Outcome(answer, list(dict.fromkeys(citations)), abstained, run, prompt_chars=len(prompt),
                   latency_s=time.monotonic() - start, trace=trace)


def frozen_notes(acfg) -> Path:
    """The field-notes folder, refused if it changed after its hash was committed."""
    from .fieldnotes import dir_sha256
    notes = ROOT / acfg["field_notes"]["path"]
    if dir_sha256(notes) != acfg["field_notes"]["sha256"]:
        raise ValueError(f"field notes in {notes} differ from the frozen sha256 in the config")
    return notes


def build(cfg, rung, ledger):
    _, use_guides = _rung(rung)
    ensure_work_corpus(cfg)
    if use_guides == "notes":
        frozen_notes(cfg["agent_exec"])
    guides = ROOT / cfg["agent_exec"]["guides"]
    if use_guides is True and not guides.is_dir():
        raise FileNotFoundError(f"guides not built: {guides} (run preparation first)")
    ledger.log("holyfield", "build", "none_required", component="corpus", trigger="once",
               notes="no index: the agent reads the work corpus and guides at query time")


def sync(changes, cfg, rung, ledger):
    ledger.log("holyfield", "maintain", "none_required", component="corpus", trigger="per_change",
               notes="files are the source of truth; nothing to rebuild")


def answer(question, rung, cfg, llm, ledger) -> AnswerRecord:
    skill, use_guides = _rung(rung)
    acfg = cfg["agent_exec"]
    model = cfg["models"]["answer"]
    if rung in MESH_RUNGS:
        corpus, guides = mesh_corpus(cfg)
    elif use_guides == "notes":
        corpus, guides = ROOT / cfg["paths"]["work_corpus"], frozen_notes(acfg)
    else:
        corpus, guides = ROOT / cfg["paths"]["work_corpus"], ROOT / acfg["guides"] if use_guides else None
    out = investigate(question.question, skill=skill, corpus=corpus, guides=guides, llm=llm, model=model,
                      acfg=acfg, purpose=f"holyfield:{rung}:{question.id}")
    path = trace_file(cfg, "holyfield", rung, question.id)
    extra = {"notes_sha256": acfg["field_notes"]["sha256"]} if use_guides == "notes" else {}
    path.write_text(json.dumps({**out.trace, "rung": rung, **extra}, indent=2, ensure_ascii=False))
    run = out.run
    return AnswerRecord(question_id=question.id, system="holyfield", rung=rung,
                        split=question.split, answer=out.answer, citations=out.citations,
                        abstained=out.abstained, llm_calls=run.llm_calls, tool_calls=run.tool_calls,
                        input_tokens=run.input_tokens, output_tokens=run.output_tokens,
                        cost_usd=run.cost_usd, latency_s=out.latency_s, model=model,
                        error=run.error, trace_path=str(path),
                        cache_read_tokens=run.cache_read_tokens, cache_write_tokens=run.cache_write_tokens)
