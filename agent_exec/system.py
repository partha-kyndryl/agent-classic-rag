"""Holyfield E-series: one agent, one run_bash tool, a Docker sandbox over the work corpus and the
custodians' guides. No index, no chunking, no retrieval pipeline. Rungs differ only in the skill:

  E1: plan and write minimal code (skills/E1.md)
  E2: E1 + explicit instructions to use /guides first
  E3: E1 + consolidate each phase into one richer Python script
  E4: E2 + E3
  E5: E3 + strict abstention, atomic list items, exhaustive two-hop fan-out
"""
import json
import time
from pathlib import Path

from common.config import ROOT
from common.corpus import ensure_work_corpus
from common.prompts import parse_answer
from common.records import AnswerRecord, trace_file

from .agent import build_system_prompt, run_agent
from .sandbox import DockerSandbox

SKILLS = Path(__file__).resolve().parent / "skills"
RUNGS = ("E1", "E2", "E3", "E4", "E5")


def _skill(rung):
    if rung not in RUNGS:
        raise ValueError(f"unknown rung: {rung!r}")
    return SKILLS / f"{rung}.md"


def normalize_citation(raw: str) -> str:
    """'knowledge_base/kb_doc_x.md#p3' -> 'kb_doc_x#p3': the model often cites the file path."""
    s = raw.strip().rsplit("/", 1)[-1]
    doc, sep, para = s.partition("#p")
    return (doc[:-3] if doc.endswith(".md") else doc) + sep + para


def build(cfg, rung, ledger):
    _skill(rung)
    ensure_work_corpus(cfg)
    guides = ROOT / cfg["agent_exec"]["guides"]
    if not guides.is_dir():
        raise FileNotFoundError(f"guides not built: {guides} (run preparation first)")
    ledger.log("holyfield", "build", "none_required", component="corpus", trigger="once",
               notes="no index: the agent reads the work corpus and guides at query time")


def sync(changes, cfg, rung, ledger):
    ledger.log("holyfield", "maintain", "none_required", component="corpus", trigger="per_change",
               notes="files are the source of truth; nothing to rebuild")


def answer(question, rung, cfg, llm, ledger) -> AnswerRecord:
    acfg = cfg["agent_exec"]
    corpus, guides = ROOT / cfg["paths"]["work_corpus"], ROOT / acfg["guides"]
    prompt = build_system_prompt(_skill(rung), corpus, guides)
    model = cfg["models"]["answer"]
    start = time.monotonic()
    with DockerSandbox(corpus, guides, **acfg["sandbox"]) as sandbox:
        run = run_agent(question.question, llm, model, sandbox, prompt, acfg["max_steps"],
                        acfg["max_output_tokens"], purpose=f"holyfield:{rung}:{question.id}")
    latency = time.monotonic() - start

    answer_, citations, abstained = ("", [], False) if run.error else \
        parse_answer(run.final_text, normalize=normalize_citation)
    citations = list(dict.fromkeys(citations))
    path = trace_file(cfg, "holyfield", rung, question.id)
    path.write_text(json.dumps({"question": question.question, "rung": rung, "model": model,
                                "system_prompt_chars": len(prompt), "error": run.error,
                                "final_text": run.final_text, "steps": run.steps},
                               indent=2, ensure_ascii=False))
    return AnswerRecord(question_id=question.id, system="holyfield", rung=rung,
                        split=question.split, answer=answer_, citations=citations,
                        abstained=abstained, llm_calls=run.llm_calls, tool_calls=run.tool_calls,
                        input_tokens=run.input_tokens, output_tokens=run.output_tokens,
                        cost_usd=run.cost_usd, latency_s=latency, model=model, error=run.error,
                        trace_path=str(path))
