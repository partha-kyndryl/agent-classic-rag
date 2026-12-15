import json
import time
from contextlib import contextmanager

from common.config import ROOT

PHASES = {"build", "query", "maintain"}
TRIGGERS = {"once", "per_question", "per_change", "per_rung"}


class Ledger:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def log(self, system, phase, operation, component, trigger, wall_s=0, cost_usd=0,
            artifacts=(), stale_risk=False, notes=""):
        if phase not in PHASES:
            raise ValueError(f"bad phase: {phase!r}")
        if trigger not in TRIGGERS:
            raise ValueError(f"bad trigger: {trigger!r}")
        row = {
            "ts": time.time(),
            "system": system,
            "phase": phase,
            "operation": operation,
            "component": component,
            "trigger": trigger,
            "wall_s": wall_s,
            "cost_usd": cost_usd,
            "artifacts": list(artifacts),
            "stale_risk": stale_risk,
            "notes": notes,
        }
        path = ROOT / self.cfg["paths"]["ops_ledger"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")

    @contextmanager
    def op(self, system, phase, operation, component, trigger, artifacts=(), stale_risk=False, notes=""):
        class _Op:
            cost_usd = 0.0

        o = _Op()
        start = time.monotonic()
        try:
            yield o
        finally:
            wall_s = time.monotonic() - start
            self.log(system, phase, operation, component=component, trigger=trigger,
                      wall_s=wall_s, cost_usd=o.cost_usd, artifacts=artifacts,
                      stale_risk=stale_risk, notes=notes)
