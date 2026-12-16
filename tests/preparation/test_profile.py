import random
from pathlib import Path

from common.corpus import Doc

from preparation.profile import (
    build_profile, filename_pattern, glossary_candidates, low_cardinality_fields,
    parse_frontmatter, stratified_sample, term_snippets,
)


def doc(doc_id, custodian="reports"):
    return Doc(id=doc_id, path=Path(f"/corpus/{custodian}/{doc_id}.md"), custodian=custodian)


def test_filename_pattern_generalises_digit_runs_and_hex_hashes():
    assert filename_pattern("report_2027-02-05_Amber-Irwin_bd5a93bd") == \
        "report_#-#-#_Amber-Irwin_<hash>"
    assert filename_pattern("gitlab_2027-05-27_na_034cc638") == "gitlab_#-#-#_na_<hash>"
    assert filename_pattern("kb_doc_a") == "kb_doc_a"  # too short to look like a hash


def test_parse_frontmatter_reads_yaml_block_and_handles_absence():
    text = "---\nauthors:\n  - A\ndepartment: X\n---\n\nBody."
    assert parse_frontmatter(text) == {"authors": ["A"], "department": "X"}
    assert parse_frontmatter("No frontmatter here.") == {}


def test_build_profile_finds_filenames_frontmatter_headings_bold_labels_wikilinks():
    texts = {
        "report_2027-02-05_Amber-Irwin_bd5a93bd": (
            "---\ndepartment: Platform Ops Dept\n---\n\n## This week's work\n\nText."),
        "report_2027-02-12_Bo-Smith_aaaaaaaa": (
            "---\ndepartment: Model Apps Group\n---\n\n## This week's work\n\nText."),
    }
    docs = [doc(d) for d in texts]

    profile = build_profile("reports", docs, texts)

    assert profile["doc_count"] == 2
    assert profile["filename_patterns"] == {"report_#-#-#_Amber-Irwin_<hash>": 1,
                                             "report_#-#-#_Bo-Smith_<hash>": 1}
    assert profile["frontmatter_fields"]["department"]["coverage"] == 2
    assert profile["frontmatter_fields"]["department"]["values"] == {
        "Platform Ops Dept": 1, "Model Apps Group": 1}
    assert profile["headings"]["This week's work"] == 2


def test_build_profile_finds_bold_labels_wikilinks_and_candidate_terms():
    text = ("## Incident\n\n- **Root cause:** PostgreSQL pool exhaustion\n\n"
            "See [[entities/zeleneon]] for ZeleneonInternal (ZIN) details.")
    docs = [doc("kb_doc_c", "incidents")]
    texts = {"kb_doc_c": text}

    profile = build_profile("incidents", docs, texts)

    assert profile["bold_labels"] == {"Root cause": 1}
    assert profile["wikilink_count"] == 1
    assert "PostgreSQL" in profile["candidate_terms"]
    assert "ZeleneonInternal" in profile["candidate_terms"]
    assert "ZIN" in profile["candidate_terms"]
    assert profile["acronym_expansions"]["ZIN"] == "ZeleneonInternal"


def test_low_cardinality_fields_respects_the_cap():
    profile = {"frontmatter_fields": {
        "department": {"coverage": 3, "values": {"A": 1, "B": 1, "C": 1}},
        "high_card": {"coverage": 3, "values": {"X": 1, "Y": 1, "Z": 1}},
    }}
    assert low_cardinality_fields(profile, max_values=2) == {}
    assert low_cardinality_fields(profile, max_values=3) == {
        "department": ["A", "B", "C"], "high_card": ["X", "Y", "Z"]}


def test_stratified_sample_returns_everything_when_corpus_smaller_than_sample_size():
    docs = [doc(f"d{i}") for i in range(5)]
    assert {d.id for d in stratified_sample(docs, {d.id: "" for d in docs}, 40, seed=1)} == \
        {d.id for d in docs}


def test_stratified_sample_is_deterministic_and_spreads_across_strata():
    texts = {}
    docs = []
    for i in range(20):
        d = doc(f"report_2027-0{i % 9 + 1}-01_Person-{i}_{'a' * 8}")
        docs.append(d)
        texts[d.id] = f"---\ndepartment: Dept{i % 4}\n---\n\nBody."

    first = [d.id for d in stratified_sample(docs, texts, 8, seed=7)]
    second = [d.id for d in stratified_sample(docs, texts, 8, seed=7)]
    assert first == second
    assert len(first) == 8
    assert len(set(first)) == 8


def test_term_snippets_finds_whole_word_case_insensitive_matches_with_pointers():
    docs = [doc("a", "knowledge_base")]
    texts = {"a": "Intro.\n\nZeleneon uses PostgreSQL.\n\nMore about zeleneon here."}
    hits = term_snippets("Zeleneon", docs, texts, max_snippets=4, rng=random.Random(1))
    assert hits == [("a", 1, "Zeleneon uses PostgreSQL."), ("a", 2, "More about zeleneon here.")]


def test_term_snippets_caps_at_max_snippets_deterministically():
    docs = [doc("a", "knowledge_base")]
    texts = {"a": "\n\n".join(f"needle paragraph {i}" for i in range(10))}
    hits = term_snippets("needle", docs, texts, max_snippets=4, rng=random.Random(3))
    assert len(hits) == 4
    again = term_snippets("needle", docs, texts, max_snippets=4, rng=random.Random(3))
    assert hits == again


def test_glossary_candidates_unions_top_terms_low_cardinality_values_survey_terms_and_acronyms():
    profile = {
        "candidate_terms": {"Zeleneon": 2, "PostgreSQL": 1},
        "frontmatter_fields": {"department": {"coverage": 2, "values": {"Platform Ops Dept": 1,
                                                                        "Model Apps Group": 1}}},
        "acronym_expansions": {"ZIN": "Zeleneon Internal Network"},
    }
    cfg = {"guides": {"glossary_terms": 150, "low_cardinality_max": 20}}
    candidates = glossary_candidates(profile, ["RareWord"], cfg)
    assert set(candidates) == {"Zeleneon", "PostgreSQL", "Platform Ops Dept", "Model Apps Group",
                               "RareWord", "ZIN"}


def test_build_profile_drops_ordinary_capitalised_words_but_keeps_proper_nouns():
    text = (
        "## Next Steps\n\n"
        "The team reviewed the next steps for Zeleneon today. "
        "This is the next update about Zeleneon. "
        "The migration steps come next.\n"
    )
    profile = build_profile("knowledge_base", [doc("d1", "knowledge_base")], {"d1": text})

    assert "Zeleneon" in profile["candidate_terms"]
    assert "Next" not in profile["candidate_terms"]
    assert "Steps" not in profile["candidate_terms"]


def test_build_profile_keeps_digit_bearing_tokens_regardless_of_case():
    text = "Site24x7 monitors uptime. site24x7 dashboards are shared across teams."
    profile = build_profile("knowledge_base", [doc("d1", "knowledge_base")], {"d1": text})

    assert "Site24x7" in profile["candidate_terms"]
    assert "site24x7" in profile["candidate_terms"]


def test_build_profile_collects_capitalised_multiword_names():
    text = "Zeleneon is owned by the Platform Ops Dept. Platform Ops Dept also owns PostgreSQL tuning."
    profile = build_profile("reports", [doc("d1", "reports")], {"d1": text})

    assert "Platform Ops Dept" in profile["candidate_terms"]


def test_build_profile_generalises_a_filename_segment_with_many_distinct_values():
    texts, docs = {}, []
    for i in range(25):
        letter = chr(ord("A") + i)
        doc_id = f"report_2027-02-05_Author-{letter}_aaaaaaaa"
        docs.append(doc(doc_id))
        texts[doc_id] = "---\ndepartment: Ops\n---\n\nText."

    profile = build_profile("reports", docs, texts)

    assert profile["filename_patterns"] == {"report_#-#-#_<var>_<hash>": 25}


def test_glossary_candidates_deduplicates_preserving_first_occurrence():
    profile = {"candidate_terms": {"Zeleneon": 1}, "frontmatter_fields": {},
              "acronym_expansions": {}}
    cfg = {"guides": {"glossary_terms": 150, "low_cardinality_max": 20}}
    assert glossary_candidates(profile, ["Zeleneon", "Other"], cfg) == ["Zeleneon", "Other"]
