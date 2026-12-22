"""Tests for corpora.techqa: id_title_text parsing, folder mapping, sampling, and dataset build."""
import json
from pathlib import Path

from corpora import realworld, techqa


def test_technotes_parses_multiline_text_and_last_record_without_trailing_header(tmp_path: Path):
    fixture = tmp_path / "technotes.id_title_text"
    fixture.write_text(
        "====== ID ======\n"
        "swg21672100\n"
        "====== TITLE ======\n"
        "First Technote\n"
        "====== TEXT ======\n"
        "Line one.\n"
        "Line two.\n"
        "====== ID ======\n"
        "swg1PK13560\n"
        "====== TITLE ======\n"
        "Second Technote\n"
        "====== TEXT ======\n"
        "Final line without trailing header.\n",
        encoding="utf-8",
    )

    records = list(techqa.technotes(fixture))
    assert records == [
        ("swg21672100", "First Technote", "Line one.\nLine two."),
        ("swg1PK13560", "Second Technote", "Final line without trailing header."),
    ]


def test_folder_maps_id_prefixes():
    assert techqa.folder("swg1PK13560") == "apar"
    assert techqa.folder("swg21672100") == "technote"
    assert techqa.folder("swg22001234") == "technote"
    assert techqa.folder("swg24042191") == "download"
    assert techqa.folder("swg27012345") == "documentation"
    assert techqa.folder("nas8N1012345") == "other"


def test_build_writes_questions_and_packets_from_tiny_fixture(tmp_path: Path, monkeypatch):
    raw = tmp_path / "raw"
    (raw / "training_and_dev").mkdir(parents=True)
    (raw / "technote_corpus").mkdir(parents=True)

    (raw / "technote_corpus/technotes.id_title_text").write_text(
        "====== ID ======\n"
        "swg21000001\n"
        "====== TITLE ======\n"
        "Install Guide\n"
        "====== TEXT ======\n"
        "Run setup.exe to install. Restart afterwards.\n"
        "====== ID ======\n"
        "swg10000002\n"
        "====== TITLE ======\n"
        "APAR Fix\n"
        "====== TEXT ======\n"
        "Apply fix pack 2.\n"
        "====== ID ======\n"
        "nas80000003\n"
        "====== TITLE ======\n"
        "\n"
        "====== TEXT ======\n"
        "Extra note.\n",
        encoding="utf-8",
    )

    dev = [
        {
            "QUESTION_ID": "q_ans",
            "QUESTION_TITLE": "  How to install? ",
            "QUESTION_TEXT": " Need steps for setup.\n",
            "ANSWERABLE": "Y",
            "DOCUMENT": "swg21000001",
            "ANSWER": "Run setup.exe to install. Restart afterwards.",
            "DOC_IDS": ["swg21000001", "swg10000002"],
        },
        {
            "QUESTION_ID": "q_unans",
            "QUESTION_TITLE": "Missing feature?",
            "QUESTION_TEXT": "Is X supported?",
            "ANSWERABLE": "N",
            "DOCUMENT": "-",
            "ANSWER": "-",
            "DOC_IDS": ["swg10000002", "nas80000003"],
        },
    ]
    (raw / "training_and_dev/dev_Q_A.json").write_text(json.dumps(dev), encoding="utf-8")

    monkeypatch.setattr(techqa, "TOTAL", 2)
    out = tmp_path / "out"
    summary = techqa.build(raw, out)

    assert summary == {"documents": 2, "gold_documents": 1}

    questions = json.loads((out / "selected_questions.json").read_text(encoding="utf-8"))
    assert questions == [
        {
            "id": "q_ans",
            "question": "How to install?\n\nNeed steps for setup.",
            "tier": "answerable",
            "bucket": "answerable",
            "split": "test",
        },
        {
            "id": "q_unans",
            "question": "Missing feature?\n\nIs X supported?",
            "tier": "unanswerable",
            "bucket": "unanswerable",
            "split": "test",
        },
    ]

    packets = [json.loads(line) for line in (out / "golden_packets.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(packets) == 2

    ans_pkt, unans_pkt = packets
    assert ans_pkt["answer_status"] == "answerable"
    assert ans_pkt["question_text"] == "How to install?\n\nNeed steps for setup."
    assert ans_pkt["evidence"] == ["swg21000001"]
    assert [f["fact_preview"] for f in ans_pkt["required_facts"]] == [
        "Run setup.exe to install.",
        "Restart afterwards.",
    ]

    assert unans_pkt["answer_status"] == "unanswerable"
    assert unans_pkt["gold_answer"] == realworld.NOT_IN_CORPUS
    assert [f["fact_preview"] for f in unans_pkt["required_facts"]] == [realworld.NOT_IN_CORPUS]

    gold_doc = out / "corpus/technote/swg21000001.md"
    assert gold_doc.exists()
    assert '# Install Guide' in gold_doc.read_text(encoding="utf-8")
