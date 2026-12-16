"""Holyfield system module: the common interface evaluation.run drives (see
tests/contract/dummy_system.py). Build registers the custodians; there is no index. Sync
is a no-op because the custodian servers read the work corpus live. Answer runs one agent
turn per question through the coordinator's MCP tools.
"""
import json
import time
from pathlib import Path

import yaml

from common.config import ROOT
from common.corpus import ensure_work_corpus
from common.records import AnswerRecord, trace_file
from common.guides import load_guides

from . import agent
from .coordinator import Coordinator

RUNGS_PATH = Path(__file__).resolve().parent / "rungs.yaml"
SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def _rung_params(rung: str):
    with open(RUNGS_PATH) as f:
        rungs = yaml.safe_load(f)
    if rung not in rungs:
        raise ValueError(f"unknown rung: {rung!r}")
    return rungs[rung], rungs["limits"]


def build(cfg, rung, ledger):
    _rung_params(rung)  # validate early
    ensure_work_corpus(cfg)
    ledger.log("holyfield", "build", "register_custodians", component="coordinator",
               trigger="once", notes=f"custodians={sorted(cfg['custodians'].values())}")


def sync(changes, cfg, rung, ledger):
    start = time.monotonic()
    ledger.log("holyfield", "maintain", "none_required", component="coordinator",
               trigger="per_change", wall_s=time.monotonic() - start,
               notes="files are the source of truth; nothing to rebuild")


def answer(question, rung, cfg, llm, ledger) -> AnswerRecord:
    params, limits = _rung_params(rung)
    work = ensure_work_corpus(cfg)

    guides = (load_guides(ROOT / cfg["guides"]["out"], sorted(set(cfg["custodians"].values())))
              if params.get("guides") else None)
    coordinator = Coordinator(cfg, work, ledger, compact=params.get("compact", False),
                              catalog=params.get("catalog", False))
    coordinator.start()
    try:
        result = agent.run(question.question, params, limits, llm, coordinator, SKILLS_DIR, ledger,
                           guides=guides)
    finally:
        coordinator.stop()

    trace_path = trace_file(cfg, "holyfield", rung, question.id)
    trace_path.write_text(json.dumps(result["trace"], default=str))

    return AnswerRecord(
        question_id=question.id, system="holyfield", rung=rung, split=question.split,
        answer=result["answer"], citations=result["citations"], abstained=result["abstained"],
        llm_calls=result["llm_calls"], tool_calls=result["tool_calls"],
        input_tokens=result["input_tokens"], output_tokens=result["output_tokens"],
        cost_usd=result["cost_usd"], latency_s=result["latency_s"], model=cfg["models"]["answer"],
        error=None, trace_path=str(trace_path.relative_to(ROOT)),
    )
