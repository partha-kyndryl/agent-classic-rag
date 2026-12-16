"""Create a frozen, seeded evaluation sample from unused EntLORE packets."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from common.config import ROOT, load_config
from common.corpus import Corpus
from common.select import _bucket_for

AGGREGATION_TASKS = {
    "project_roster", "department_blast_radius", "department_attribution",
    "customer_service", "campaign_attribution", "person_project_list",
    "project_headcount",
}


def _aggregate(task: str) -> bool:
    return task in AGGREGATION_TASKS or task.startswith("cross_document_")


def build_holdout(cfg: dict, seed: int) -> list[dict]:
    used_path = ROOT / cfg["paths"]["questions"]
    used = {q["id"] for q in json.loads(used_path.read_text())}
    corpus = Corpus(ROOT / cfg["paths"]["source_corpus"])
    packet_path = ROOT / cfg["paths"]["entlore"] / "golden_packets.jsonl"
    packets = [json.loads(line) for line in packet_path.read_text().splitlines() if line.strip()]
    groups = {"l1": [], "l2": [], "l3_aggregation": [], "l3_other": [], "unanswerable": []}
    for packet in packets:
        if packet["id"] in used:
            continue
        tier, status = packet["s7_track"].lower(), packet["answer_status"]
        evidence = set(packet.get("required_evidence") or ())
        for fact in packet.get("required_facts") or ():
            evidence.update(fact.get("required_evidence") or ())
        custodians = {corpus.custodian_of(pointer.split("#", 1)[0]) for pointer in evidence}
        bucket = _bucket_for(custodians, tier, status)
        if status == "unanswerable":
            key = "unanswerable"
        elif tier in {"l1", "l2"}:
            key = tier
        elif tier == "l3":
            key = "l3_aggregation" if _aggregate(packet.get("task_type", "")) else "l3_other"
        else:
            continue
        groups[key].append((packet, bucket))

    counts = cfg["selection"].get("holdout", {})
    l3_total = counts.get("l3_answerable", counts.get("l3", 24))
    aggregate_count = counts.get("l3_aggregation", counts.get("l3_aggregate", l3_total // 2))
    requested = {
        "l1": counts.get("l1_answerable", counts.get("l1", 8)),
        "l2": counts.get("l2_answerable", counts.get("l2", 12)),
        "l3_aggregation": aggregate_count,
        "l3_other": counts.get("l3_other", l3_total - aggregate_count),
        "unanswerable": counts.get("unanswerable", 4),
    }
    rng = random.Random(seed)
    output = []
    for group, count in requested.items():
        pool = sorted(groups[group], key=lambda item: item[0]["id"])
        if count > len(pool):
            raise ValueError(f"holdout requests {count} from {group}, only {len(pool)} available")
        for packet, bucket in rng.sample(pool, count):
            output.append({"id": packet["id"], "question": packet["question_text"],
                           "tier": packet["s7_track"].lower(), "bucket": bucket,
                           "split": "holdout"})
    return sorted(output, key=lambda row: row["id"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", type=Path, default=ROOT / "data/holdout_questions.json")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite frozen holdout file: {args.out}")
    questions = build_holdout(load_config(), args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(questions, indent=2) + "\n")
    tiers, buckets, tasks = Counter(), Counter(), Counter()
    packets = {json.loads(line)["id"]: json.loads(line) for line in
               (ROOT / load_config()["paths"]["entlore"] / "golden_packets.jsonl").read_text().splitlines() if line.strip()}
    for question in questions:
        tiers[question["tier"]] += 1
        buckets[question["bucket"]] += 1
        tasks[packets[question["id"]].get("task_type", "unknown")] += 1
    print(json.dumps({"tier": dict(sorted(tiers.items())), "bucket": dict(sorted(buckets.items())),
                      "task_type": dict(sorted(tasks.items()))}, sort_keys=True))


if __name__ == "__main__":
    main()
