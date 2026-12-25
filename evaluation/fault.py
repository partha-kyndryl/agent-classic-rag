"""Fault test (paper section 9.2): the same parser regression in both systems.

A bad parser release drops table rows. It hits every part of the filings behind a seeded sample of questions.
Both systems then answer those questions; afterwards the files are restored and each system catches up.
Holyfield reads the files, so it recovers when they are fixed; Tyson must re-chunk, re-contextualize and
re-embed the restored parts. Records each system's sync wall time and cost, for the fault and the recovery.

    python -m evaluation.fault apply   --n 30 --seed 92 --sync tyson:R3G --sync agent_exec.system:E9
    python -m evaluation.fault restore --sync tyson:R3G --sync agent_exec.system:E9
"""
import argparse
import importlib
import json
import random
import re
import shutil
import time
from pathlib import Path

from common.config import ROOT, load_config
from common.corpus import ensure_work_corpus
from common.ledger import Ledger
from evaluation.freshness import Change, _ledger_rows
from evaluation.run import SYSTEM_MODULES

_NUMBER = re.compile(r"\(?-?\$? ?\d[\d,]*(?:\.\d+)?%?\)?")


def is_table_row(line: str) -> bool:
    """A layout-table row: at least two numbers in cells kept apart by runs of 3+ spaces."""
    cells = [c for c in re.split(r" {3,}", line.strip()) if c]
    return len(cells) >= 2 and sum(bool(_NUMBER.fullmatch(c.strip())) for c in cells) >= 2


def drop_table_rows(text: str) -> tuple[str, int]:
    kept, dropped = [], 0
    for line in text.splitlines():
        if is_table_row(line):
            dropped += 1
        else:
            kept.append(line)
    return "\n".join(kept) + ("\n" if text.endswith("\n") else ""), dropped


def faulted_parts(cfg: dict, n: int, seed: int) -> tuple[list[str], list[str]]:
    """(question ids, part paths): every part of every filing that a sampled question's evidence sits in."""
    packets = [json.loads(l) for l in open(ROOT / cfg["paths"]["entlore"] / "golden_packets.jsonl")]
    sample = sorted(random.Random(seed).sample(sorted(p["id"] for p in packets), n))
    by_id = {p["id"]: p for p in packets}
    filings = {re.sub(r"_p\d+-\d+$", "", e.split("#")[0])
               for q in sample for f in by_id[q]["required_facts"] for e in f.get("required_evidence") or []}
    source = ROOT / cfg["paths"]["source_corpus"]
    parts = sorted(str(p.relative_to(source)) for p in source.rglob("*.md") if p.parent.name in filings)
    return sample, parts


def catch_up(specs, changes, cfg, ledger) -> dict:
    out, path = {}, ROOT / cfg["paths"]["ops_ledger"]
    for spec in specs:
        name, rung = spec.rsplit(":", 1)
        system = importlib.import_module(SYSTEM_MODULES.get(name, name))
        before, start = len(_ledger_rows(path)), time.monotonic()
        system.sync(changes, cfg, rung, ledger)
        rows = _ledger_rows(path)[before:]
        out[spec] = {"wall_s": round(time.monotonic() - start, 3), "cost_usd": sum(r["cost_usd"] for r in rows),
                     "ledger_ops": len(rows)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["apply", "restore"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=92)
    ap.add_argument("--sync", action="append", default=[])
    ap.add_argument("--state", type=Path, default=Path("runs/financebench/fault_state.json"))
    args = ap.parse_args(argv)
    cfg, work = load_config(), None
    ledger, work = Ledger(cfg), ensure_work_corpus(cfg)
    source = ROOT / cfg["paths"]["source_corpus"]
    if args.step == "apply":
        assert not args.state.exists(), f"{args.state} exists: restore first"
        ids, parts = faulted_parts(cfg, args.n, args.seed)
        dropped = 0
        for rel in parts:
            text, d = drop_table_rows((source / rel).read_text())
            (work / rel).write_text(text)
            dropped += d
        state = {"ids": ids, "parts": parts, "rows_dropped": dropped}
        state["fault_sync"] = catch_up(args.sync, [Change("modify", p) for p in parts], cfg, ledger)
    else:
        state = json.loads(args.state.read_text())
        for rel in state["parts"]:
            shutil.copy(source / rel, work / rel)
        state["restore_sync"] = catch_up(args.sync, [Change("modify", p) for p in state["parts"]], cfg, ledger)
        args.state = args.state.with_name("fault_state_restored.json")
    args.state.write_text(json.dumps(state, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in state.items()}))


if __name__ == "__main__":
    main()
