import json
import os
import subprocess
import sys
from pathlib import Path

from common.records import trace_file

from .conftest import ROOT


def test_trace_files_are_keyed_per_run_not_per_rung(cfg):
    cfg["run_name"] = "dev_holyfield_H4-20261216T000000"
    dev = trace_file(cfg, "holyfield", "H4", "q1")
    cfg["run_name"] = "fresh_holyfield_H4-20261216T010000/m1-before"
    fresh = trace_file(cfg, "holyfield", "H4", "q1")
    assert dev != fresh and dev.name == fresh.name == "q1.json"
    assert dev.parent.is_dir() and fresh.parent.is_dir()


def test_trace_file_without_a_run_name_never_uses_the_shared_rung_folder(cfg):
    path = trace_file(cfg, "tyson", "R3", "q1")
    assert path.parent.name != "R3" and path.parent.name.startswith("R3-")


def test_rerunning_the_same_out_file_keeps_both_runs_traces(tmp_path):
    out = tmp_path / "dev_dummy_D0.jsonl"
    cmd = [sys.executable, "-m", "evaluation.run", "--system-module", "tests.contract.dummy_system",
           "--rung", "D0", "--split", "dev", "--limit", "1", "--out", str(out)]
    paths = []
    for _ in range(2):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                           env={**os.environ, "DUMMY_TRACE_ROOT": str(tmp_path)})
        assert r.returncode == 0, r.stderr
        paths.append(json.loads(out.read_text().splitlines()[0])["trace_path"])
    assert paths[0] != paths[1] and all(Path(p).exists() for p in paths)
    assert all("dev_dummy_D0" in p for p in paths)
