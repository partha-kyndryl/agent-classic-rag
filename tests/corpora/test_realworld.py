"""The three real-world corpora (FinanceBench, TechQA, LegalBench-RAG-mini): gold facts are the dataset's
own answer split by sentence, never rewritten; unanswerable questions get "not in corpus"."""
import json
import random

from corpora import financebench, legalbench_rag, realworld, techqa


def test_facts_are_the_answer_split_by_sentence_unchanged():
    answer = "Revenue grew 4% in FY2022. Margins fell to 34.6% from 36.8%! Why? Costs rose."
    assert realworld.split_facts(answer) == [
        "Revenue grew 4% in FY2022.", "Margins fell to 34.6% from 36.8%!", "Why?", "Costs rose."]


def test_abbreviations_initials_and_decimals_do_not_split():
    answer = "3M Co. pays $1.50 per share to U.S. holders, per Sec. 4.2 of the plan by J. Smith."
    assert realworld.split_facts(answer) == [answer]


def test_list_lines_split_and_wrapped_lines_join():
    answer = ("Notes listed on the NYSE:\n-1.500% Notes due 2026\n- 1.750% Notes due 2030\n"
              "The Receiving Party shall not disclose\nany Confidential Information.")
    assert realworld.split_facts(answer) == [
        "Notes listed on the NYSE:", "1.500% Notes due 2026", "1.750% Notes due 2030",
        "The Receiving Party shall not disclose any Confidential Information."]


def test_single_value_answer_is_one_fact():
    assert realworld.split_facts("$1577.00") == ["$1577.00"]


def test_a_value_or_verdict_is_never_mistaken_for_a_list_marker():
    # FinanceBench answers that lost a sign, a leading digit or their verdict to the list-marker rule.
    for value in ("-0.02", "-3.7", "24.26", "1.9%", "101.5%", "0.66"):
        assert realworld.split_facts(value) == [value]
    assert realworld.split_facts("Yes. It decreased.") == ["Yes.", "It decreased."]
    assert realworld.split_facts("No. Microsoft decreased its debt by $2.5bn.") == [
        "No. Microsoft decreased its debt by $2.5bn."]
    assert realworld.split_facts("a) first\n(b) second\n1. third\n-0.4% fourth") == [
        "first", "second", "third", "0.4% fourth"]


def test_unanswerable_packet_has_the_not_in_corpus_gold():
    p = realworld.packet("q1", "Why?", None, [])
    assert p["answer_status"] == "unanswerable"
    assert [f["fact_preview"] for f in p["required_facts"]] == ["not in corpus"]


def test_answerable_packet_keeps_gold_answer_and_evidence():
    p = realworld.packet("q2", "How much?", [("A is 1.", ["doc_a"]), ("B is 2. C is 3.", ["doc_b"])], ["doc_a", "doc_b"])
    assert p["answer_status"] == "answerable" and p["gold_answer"] == "A is 1.\n\nB is 2. C is 3."
    assert [(f["fact_preview"], f["required_evidence"]) for f in p["required_facts"]] == [
        ("A is 1.", ["doc_a"]), ("B is 2.", ["doc_b"]), ("C is 3.", ["doc_b"])]


def test_rendered_doc_has_front_matter_and_body():
    text = realworld.render_doc({"title": "3M 2018 10-K"}, "body")
    assert text == '---\ntitle: "3M 2018 10-K"\n---\n# 3M 2018 10-K\n\nbody\n'


def test_slug_is_citable():
    assert realworld.slug("The Michaels Companies, Inc._Apollo Global Management, LLC") == \
        "the-michaels-companies-inc-apollo-global-management-llc"


def test_financebench_pages_are_marked_and_layout_spaces_collapsed():
    body = financebench.body_from_pages("Total revenue        17,606     15,785   \n\fPage two\n")
    assert body == "## Page 1\n\nTotal revenue   17,606   15,785\n\n## Page 2\n\nPage two"


def test_techqa_folder_follows_the_technote_id_prefix():
    assert [techqa.folder(i) for i in ("swg1PK13560", "swg21672100", "swg22001234", "swg24042191",
                                       "swg27012345", "nas8N1012345")] == [
        "apar", "technote", "technote", "download", "documentation", "other"]


def test_techqa_sample_keeps_every_gold_and_is_seeded():
    ids = [f"swg21{i:06d}" for i in range(1000)]
    gold = {"swg21000003", "swg21000500"}
    a = techqa.sample_ids(ids, gold, total=50, seed=7)
    assert len(a) == 50 and gold <= a and a == techqa.sample_ids(ids, gold, total=50, seed=7)


def test_legalbench_mini_is_194_per_benchmark_ordered_by_file_path_seed():
    tests = [{"query": f"Consider X; q{i}?", "snippets": [{"file_path": f"cuad/doc{i % 40}.txt", "span": [0, 1],
                                                          "answer": "A."}]} for i in range(300)]
    mini = legalbench_rag.mini(tests)
    key = lambda path: (random.seed(path), random.random())[1]
    inside = {t["snippets"][0]["file_path"] for t in mini}
    outside = {t["snippets"][0]["file_path"] for t in tests} - inside
    assert len(mini) == 194
    assert max(map(key, inside - outside)) <= min(map(key, outside))  # whole documents first, lowest key


def test_legalbench_names_the_document_up_front():
    assert legalbench_rag.names_document("Consider the NDA between A and B; Is X?")
    assert not legalbench_rag.names_document("Is X in the NDA?")


def test_written_dataset_round_trips(tmp_path):
    docs = {"sector_a/co/doc_1.md": realworld.render_doc({"title": "D"}, "x")}
    questions = [realworld.question("q1", "Q?", tier="t", answerable=True)]
    packets = [realworld.packet("q1", "Q?", [("A.", ["doc_1"])], ["doc_1"])]
    realworld.write_dataset(tmp_path, docs, questions, packets)
    assert (tmp_path / "corpus/sector_a/co/doc_1.md").read_text().startswith("---")
    assert json.loads((tmp_path / "selected_questions.json").read_text())[0]["bucket"] == "answerable"
    assert json.loads((tmp_path / "golden_packets.jsonl").read_text().splitlines()[0])["id"] == "q1"


def test_stats_counts_documents_characters_and_facts(tmp_path):
    docs = {"a/d1.md": "x" * 10, "b/d2.md": "y" * 5}
    questions = [realworld.question("q1", "Q?", tier="t", answerable=True),
                 realworld.question("q2", "Q?", tier="t", answerable=True),
                 realworld.question("q3", "Q?", tier="t", answerable=False)]
    packets = [realworld.packet("q1", "Q?", [("Alpha. Beta. Gamma.", ["d1"])], ["d1"]),
               realworld.packet("q2", "Q?", [("A.", ["d2"])], ["d2"]), realworld.packet("q3", "Q?", None, [])]
    realworld.write_dataset(tmp_path, docs, questions, packets)
    assert realworld.stats(tmp_path) == {"documents": 2, "characters": 15, "questions": 3,
                                         "facts_median": 2.0, "facts_mean": 2.0, "unanswerable_share": 0.333}


def test_financebench_parts_group_whole_pages_under_the_cap():
    pages = ["a" * 6000, "b" * 6000, "c" * 6000, "d" * 30000, "e" * 100]
    parts = financebench.page_parts(pages, cap_tokens=4000)   # 4 chars per token: 16,000 chars
    assert [(first, last) for first, last, _ in parts] == [(1, 2), (3, 3), (4, 4), (5, 5)]
    assert parts[0][2] == "## Page 1\n\n" + "a" * 6000 + "\n\n## Page 2\n\n" + "b" * 6000


def test_financebench_evidence_page_maps_to_its_part():
    parts = [(1, 2, ""), (3, 3, ""), (4, 9, "")]
    assert financebench.part_id("3M_2018_10K", 4, 9) == "3M_2018_10K_p004-009"
    assert financebench.part_for_page("3M_2018_10K", parts, evidence_page_num=5) == "3M_2018_10K_p004-009"  # 0-based
    assert financebench.part_for_page("3M_2018_10K", parts, evidence_page_num=0) == "3M_2018_10K_p001-002"
