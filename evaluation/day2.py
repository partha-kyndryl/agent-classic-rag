"""Day 2 of the scale test: apply the manifest's additions and deletions to the work corpus once,
then let each system catch up (Tyson re-indexes the changed documents; Holyfield has nothing to
rebuild). Records each system's sync wall time and cost; a rerun resumes without repeating work."""
import argparse
import importlib
import json
import shutil
import time
from pathlib import Path

from common.config import ROOT, load_config
from common.corpus import ensure_work_corpus
from common.ledger import Ledger
from evaluation.freshness import Change, _ledger_rows
from evaluation.run import SYSTEM_MODULES


def apply_manifest(work: Path, arrivals: Path, manifest: list) -> list:
    missing = [c["path"] for c in manifest if c["op"] == "add" and not (arrivals / c["path"]).is_file()]
    missing += [c["path"] for c in manifest if c["op"] == "delete" and not (work / c["path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"day-2 manifest names files that are not there: {missing[:5]}")
    for c in manifest:
        target = work / c["path"]
        if c["op"] == "add":
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(arrivals / c["path"], target)
        else:
            target.unlink()
    return [Change(c["op"], c["path"]) for c in manifest]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--day2-dir", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True, help="records what is done, for resuming")
    ap.add_argument("--sync", action="append", default=[], help="<system or module>:<rung>")
    args = ap.parse_args(argv)

    cfg = load_config()
    ledger = Ledger(cfg)
    manifest = json.loads(args.manifest.read_text())
    state = json.loads(args.state.read_text()) if args.state.exists() else {"applied": False, "synced": {}}
    if not state["applied"]:
        apply_manifest(ensure_work_corpus(cfg), args.day2_dir, manifest)
        state["applied"] = True
        args.state.write_text(json.dumps(state, indent=2))
    changes = [Change(c["op"], c["path"]) for c in manifest]
    ledger_path = ROOT / cfg["paths"]["ops_ledger"]
    for spec in args.sync:
        if spec in state["synced"]:
            continue
        name, rung = spec.rsplit(":", 1)
        system = importlib.import_module(SYSTEM_MODULES.get(name, name))
        before = len(_ledger_rows(ledger_path))
        start = time.monotonic()
        system.sync(changes, cfg, rung, ledger)
        rows = _ledger_rows(ledger_path)[before:]
        state["synced"][spec] = {"wall_s": round(time.monotonic() - start, 3),
                                 "cost_usd": sum(r["cost_usd"] for r in rows), "ledger_ops": len(rows)}
        args.state.write_text(json.dumps(state, indent=2))
        print(f"[day2] {spec}: {state['synced'][spec]}", flush=True)


if __name__ == "__main__":
    main()
