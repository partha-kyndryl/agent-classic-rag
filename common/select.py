import json
import random

from common.config import ROOT, load_config
from common.corpus import Corpus


def _bucket_for(custodians: set, tier: str, status: str) -> str | None:
    if len(custodians) > 1:
        return "cross"
    if status == "unanswerable":
        return "unanswerable_single"
    if tier == "l1" and status == "answerable":
        return "l1"
    if tier == "l2" and status == "answerable":
        return "l2_single"
    if tier == "l3" and status == "answerable":
        return "l3_single"
    return None


def select_questions(cfg: dict) -> list[dict]:
    corpus = Corpus(ROOT / cfg["paths"]["source_corpus"])
    packets_path = ROOT / cfg["paths"]["entlore"] / "golden_packets.jsonl"

    buckets: dict[str, list[str]] = {name: [] for name in cfg["selection"]["buckets"]}
    meta: dict[str, tuple[str, str]] = {}

    for line in packets_path.read_text().splitlines():
        packet = json.loads(line)
        evidence = set(packet.get("required_evidence") or [])
        for fact in packet.get("required_facts") or []:
            evidence |= set(fact.get("required_evidence") or [])
        custodians = {corpus.custodian_of(e.split("#")[0]) for e in evidence}

        tier = packet["s7_track"].lower()
        bucket = _bucket_for(custodians, tier, packet["answer_status"])
        if bucket is None:
            continue
        meta[packet["id"]] = (packet["question_text"], tier)
        buckets[bucket].append(packet["id"])

    rng = random.Random(cfg["selection"]["seed"])
    dev_fraction = cfg["selection"]["dev_fraction"]
    out = []
    for name, count in cfg["selection"]["buckets"].items():
        pool = sorted(buckets[name])
        selected = pool if count is None else sorted(rng.sample(pool, count))

        by_tier: dict[str, list[str]] = {}
        for qid in selected:
            by_tier.setdefault(meta[qid][1], []).append(qid)

        for tier, ids in sorted(by_tier.items()):
            ids = sorted(ids)
            rng.shuffle(ids)
            n_dev = round(len(ids) * dev_fraction)
            dev_ids = set(ids[:n_dev])
            for qid in ids:
                question, _ = meta[qid]
                out.append({
                    "id": qid,
                    "question": question,
                    "tier": tier,
                    "bucket": name,
                    "split": "dev" if qid in dev_ids else "test",
                })

    out.sort(key=lambda r: r["id"])
    return out


if __name__ == "__main__":
    cfg = load_config()
    selected = select_questions(cfg)
    out_path = ROOT / cfg["paths"]["questions"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(selected, indent=2) + "\n")
    print(f"wrote {len(selected)} questions to {out_path}")
