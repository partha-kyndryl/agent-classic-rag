import json
from collections import Counter

from common.config import load_config
from common.corpus import Corpus
from common.questions import load_questions
from common.select import select_questions

from .conftest import ROOT, needs_data

EXPECTED = {"cross": 44, "l2_single": 28, "l1": 12, "l3_single": 6, "unanswerable_single": 6}


@needs_data
def test_selection_is_deterministic_and_matches_bucket_sizes():
    cfg = load_config()
    a, b = select_questions(cfg), select_questions(cfg)
    assert a == b
    assert Counter(q["bucket"] for q in a) == EXPECTED
    assert len({q["id"] for q in a}) == 96


@needs_data
def test_selection_carries_no_gold_and_splits_each_bucket_evenly():
    qs = select_questions(load_config())
    for q in qs:
        assert set(q) == {"id", "question", "tier", "bucket", "split"}
        assert q["split"] in ("dev", "test")
    for bucket in EXPECTED:
        c = Counter(q["split"] for q in qs if q["bucket"] == bucket)
        assert abs(c["dev"] - c["test"]) <= 1, bucket


@needs_data
def test_cross_bucket_really_crosses_collections():
    corpus = Corpus(ROOT / "data/entlore/corpus")
    gold = {}
    for line in open(ROOT / "data/entlore/golden_packets.jsonl"):
        p = json.loads(line)
        ev = set(p.get("required_evidence") or [])
        for f in p.get("required_facts") or []:
            ev |= set(f.get("required_evidence") or [])
        gold[p["id"]] = {corpus.custodian_of(e.split("#")[0]) for e in ev}
    for q in select_questions(load_config()):
        assert (len(gold[q["id"]]) > 1) == (q["bucket"] == "cross"), q["id"]


@needs_data
def test_committed_selection_file_matches_and_loads_by_split():
    cfg = load_config()
    on_disk = json.loads((ROOT / cfg["paths"]["questions"]).read_text())
    assert on_disk == select_questions(cfg)
    dev = load_questions(cfg, split="dev")
    assert dev and all(q.split == "dev" for q in dev)
    assert not hasattr(dev[0], "gold_answer")
