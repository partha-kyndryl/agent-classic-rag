"""Minimal system module: the interface Tyson and Holyfield must both expose."""
import json
import os

from common.records import AnswerRecord, trace_file


def build(cfg, rung, ledger):
    """One-off preparation for this rung (index build, server start). Idempotent."""


def answer(question, rung, cfg, llm, ledger) -> AnswerRecord:
    if os.environ.get("DUMMY_TRACE_ROOT"):  # keep test traces out of the real runs/ folder
        cfg["paths"]["runs"] = os.environ["DUMMY_TRACE_ROOT"]
    path = trace_file(cfg, "tyson", rung, question.id)
    path.write_text(json.dumps({"question": question.id}))
    return AnswerRecord(question_id=question.id, system="tyson", rung=rung, split=question.split,
                        answer="INSUFFICIENT_EVIDENCE", citations=[], abstained=True, llm_calls=0,
                        tool_calls=0, input_tokens=0, output_tokens=0, cost_usd=0.0, latency_s=0.0,
                        model=cfg["models"]["answer"], error=None, trace_path=str(path))


def sync(changes, cfg, rung, ledger):
    """Bring the system up to date with work-corpus changes: [Change(op, path)], op in add|modify|delete."""
