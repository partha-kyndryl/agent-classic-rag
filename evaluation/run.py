import argparse
import importlib
import sys
from pathlib import Path

from common.config import load_config
from common.ledger import Ledger
from common.llm import LLM, BudgetExceeded
from common.questions import load_questions
from common.records import AnswerRecord, run_name, write_jsonl

SYSTEM_MODULES = {"tyson": "classic_rag.system", "holyfield": "agent_files.system",
                  "grep": "grep_rag.system"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--system", choices=sorted(SYSTEM_MODULES))
    group.add_argument("--system-module")
    ap.add_argument("--rung", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--packets", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids")
    ap.add_argument("--answer-model", help="override models.answer, e.g. us.openai.gpt-6.2-sol")
    ap.add_argument("--rerank-model", help="override models.rerank, e.g. us.openai.gpt-6-luna")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    module_name = args.system_module or SYSTEM_MODULES[args.system]
    system = importlib.import_module(module_name)

    cfg = load_config()
    cfg["run_name"] = run_name(Path(args.out).stem)
    if args.answer_model:
        cfg["models"]["answer"] = args.answer_model
    if args.rerank_model:
        cfg["models"]["rerank"] = args.rerank_model
    ledger = Ledger(cfg)
    llm = LLM(cfg)

    questions = load_questions(cfg, split=args.split, path=args.questions)
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q.id in wanted]
    if args.limit is not None:
        questions = questions[: args.limit]

    system.build(cfg, args.rung, ledger)

    records = []
    spent = 0.0
    for n, question in enumerate(questions, 1):
        try:
            record = system.answer(question, args.rung, cfg, llm, ledger)
        except BudgetExceeded:
            break
        except Exception as e:
            record = AnswerRecord(
                question_id=question.id, system=args.system or "oracle", rung=args.rung,
                split=question.split, answer="", citations=[], abstained=False,
                llm_calls=0, tool_calls=0, input_tokens=0, output_tokens=0,
                cost_usd=0.0, latency_s=0.0, model=cfg["models"]["answer"],
                error=str(e), trace_path=None,
            )
        records.append(record)
        spent += record.cost_usd
        outcome = (f"error: {record.error[:80]}" if record.error else
                   "abstained" if record.abstained else "answered")
        print(f"[run] {n}/{len(questions)} {question.id} {outcome} calls={record.llm_calls} "
              f"in={record.input_tokens} ${record.cost_usd:.4f} {record.latency_s:.0f}s "
              f"total=${spent:.3f}", file=sys.stderr, flush=True)

    write_jsonl(args.out, records)


if __name__ == "__main__":
    main()
