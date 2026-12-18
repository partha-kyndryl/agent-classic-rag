import argparse
import hashlib
import importlib
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from common.config import ROOT, load_config
from common.corpus import ensure_work_corpus
from common.ledger import Ledger
from common.llm import LLM
from common.questions import load_questions
from common.records import AnswerRecord, run_name
from evaluation.run import SYSTEM_MODULES


@dataclass
class Change:
    op: str  # add | modify | delete
    path: str


@dataclass
class FreshnessResult:
    id: str
    system: str
    rung: str
    sync_wall_s: float
    sync_cost_usd: float
    ledger_ops: int
    before: AnswerRecord
    after: AnswerRecord
    fresh_ok: bool
    restored_ok: bool


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ledger_rows(path: Path) -> list:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def apply_change(work_root: Path, mutation: dict) -> Change:
    kind = mutation["kind"]
    path = mutation["path"]
    work_file = work_root / path
    if kind == "modify":
        text = work_file.read_text()
        count = text.count(mutation["old"])
        if count != 1:
            raise ValueError(
                f"mutation {mutation['id']!r}: expected exactly one occurrence of 'old' "
                f"in {path}, found {count}")
        work_file.write_text(text.replace(mutation["old"], mutation["new"], 1))
        return Change("modify", path)
    if kind == "add":
        if work_file.exists():
            raise ValueError(f"mutation {mutation['id']!r}: {path} already exists")
        work_file.parent.mkdir(parents=True, exist_ok=True)
        work_file.write_text(mutation["content"])
        return Change("add", path)
    if kind == "delete":
        work_file.unlink()
        return Change("delete", path)
    raise ValueError(f"bad kind: {kind!r}")


def restore_change(work_root: Path, source_root: Path, mutation: dict) -> Change:
    kind = mutation["kind"]
    path = mutation["path"]
    work_file = work_root / path
    if kind == "add":
        work_file.unlink()
        return Change("delete", path)
    work_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(source_root / path, work_file)
    return Change("add" if kind == "delete" else "modify", path)


def run_mutation(mutation, questions, work_root, source_root, system, system_name, rung, cfg, llm,
                  ledger) -> FreshnessResult:
    path = mutation["path"]
    source_file = source_root / path
    source_hash_before = _sha256(source_file) if source_file.exists() else None
    question = questions[mutation["question_id"]]

    run = cfg.setdefault("run_name", rung)
    cfg["run_name"] = f"{run}/{mutation['id']}-before"
    before = system.answer(question, rung, cfg, llm, ledger)

    change = apply_change(work_root, mutation)

    ledger_path = ROOT / cfg["paths"]["ops_ledger"]
    rows_before = _ledger_rows(ledger_path)
    start = time.monotonic()
    system.sync([change], cfg, rung, ledger)
    sync_wall_s = time.monotonic() - start
    new_rows = _ledger_rows(ledger_path)[len(rows_before):]
    sync_cost_usd = sum(r["cost_usd"] for r in new_rows)

    cfg["run_name"] = f"{run}/{mutation['id']}-after"
    after = system.answer(question, rung, cfg, llm, ledger)
    cfg["run_name"] = run
    answer = after.answer
    after_text = answer if isinstance(answer, str) else json.dumps(answer) if answer is not None else ""
    after_lower = after_text.lower()
    expect_after = mutation.get("expect_after")
    expect_before = mutation.get("expect_before")
    fresh_ok = True
    if expect_after:
        fresh_ok = fresh_ok and str(expect_after).lower() in after_lower
    if expect_before:
        fresh_ok = fresh_ok and str(expect_before).lower() not in after_lower

    restore = restore_change(work_root, source_root, mutation)
    system.sync([restore], cfg, rung, ledger)

    if mutation["kind"] == "add":
        restored_ok = not (work_root / path).exists()
    else:
        restored_ok = _sha256(work_root / path) == _sha256(source_file)

    if source_file.exists():
        assert _sha256(source_file) == source_hash_before, f"source corpus mutated: {path}"

    return FreshnessResult(id=mutation["id"], system=system_name, rung=rung, sync_wall_s=sync_wall_s,
                            sync_cost_usd=sync_cost_usd, ledger_ops=len(new_rows), before=before,
                            after=after, fresh_ok=fresh_ok, restored_ok=restored_ok)


def write_results(path, results):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--system", choices=sorted(SYSTEM_MODULES))
    group.add_argument("--system-module")
    ap.add_argument("--rung", required=True)
    ap.add_argument("--mutations", required=True)
    ap.add_argument("--answer-model", help="override models.answer, e.g. us.openai.gpt-6.2-sol")
    ap.add_argument("--rerank-model", help="override models.rerank, e.g. us.openai.gpt-6-luna")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    module_name = args.system_module or SYSTEM_MODULES[args.system]
    system = importlib.import_module(module_name)
    system_name = args.system or args.system_module

    cfg = load_config()
    cfg["run_name"] = run_name(Path(args.out).stem)
    if args.answer_model:
        cfg["models"]["answer"] = args.answer_model
    if args.rerank_model:
        cfg["models"]["rerank"] = args.rerank_model
    ledger = Ledger(cfg)
    llm = LLM(cfg)

    mutations = yaml.safe_load(Path(args.mutations).read_text()) or []
    questions = {q.id: q for q in load_questions(cfg, split=None)}

    work_root = ensure_work_corpus(cfg)
    source_root = ROOT / cfg["paths"]["source_corpus"]

    system.build(cfg, args.rung, ledger)

    results = [
        run_mutation(m, questions, work_root, source_root, system, system_name, args.rung, cfg, llm,
                     ledger)
        for m in mutations
    ]

    write_results(args.out, results)


if __name__ == "__main__":
    main()
