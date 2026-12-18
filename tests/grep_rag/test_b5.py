import json

from common.ledger import Ledger
from common.llm import LLM
from common.prompts import ANSWER_RULES
from grep_rag import b5
from grep_rag.locate import B3_SYSTEM, Locator, choose_units

from .test_grep_rag import Fake, cfg, corpus, question  # noqa: F401  shared fixtures


def test_locator_keeps_specific_phrases_and_narrows_broad_ones(corpus):
    loc = Locator(corpus, max_df_fraction=0.5)  # 4 documents: a phrase may match at most 2
    assert loc.locate([["volcano scheduler"]])["candidates"] == ["report_a"]
    found = loc.locate([["scheduler departments"]])  # no exact match: rare word, then narrow
    assert found["candidates"] == ["kb_doc_c", "report_a"] and found["read_words"] == ["departments"]
    assert loc.locate([["nothing quux"]])["candidates"] == ["kb_doc_c"]  # fallback: least common word
    assert loc.locate([["quux zorp"]])["candidates"] == []


def test_b3_rejects_words_not_in_the_question_and_reports_counts(cfg, corpus):
    replies = iter(['{"units": [["volcano"], ["kubernetes"]]}', '{"units": [["volcano"]], "done": true}'])
    fake = Fake(lambda s, u: next(replies))
    out = choose_units("if Volcano broke, which departments would feel it?", Locator(corpus), LLM(cfg, client=fake),
                       "answer", "MAP")
    assert out["units"] == [["volcano"]] and out["rounds"] == 2 and out["llm_calls"] == 2
    feedback = fake.calls[1]["messages"][2]["content"][0]["text"]
    assert '"kubernetes": REJECTED' in feedback and '"volcano": 2 documents' in feedback
    assert fake.calls[0]["system"][0]["text"] == B3_SYSTEM + "MAP"


def test_b5_answers_from_the_projected_table(cfg):
    def reply(system_text, user_text):
        if system_text.startswith(B3_SYSTEM):
            return '{"units": [["volcano"]], "done": true}'
        if system_text == ANSWER_RULES:
            return '{"answer": ["Platform Ops Dept"], "citations": ["report_a#p0"]}'
        return '{"labels": ["department"]}'

    fake = Fake(reply)
    rec = b5.answer(question(), "B5", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert (rec.system, rec.rung, rec.answer, rec.citations) == ("grep", "B5", ["Platform Ops Dept"], ["report_a#p0"])
    assert rec.llm_calls == 3 and rec.error is None
    trace = json.loads(open(rec.trace_path).read())
    assert trace["labels"] == ["department"] and "report_a" in trace["candidates"]
    combine = fake.calls[-1]["messages"][0]["content"][0]["text"]
    assert "Values of department across the candidates" in combine
    assert "- Platform Ops Dept (1): report_a" in combine
    assert fake.calls[0]["modelId"] == cfg["grep"]["b3_model"]
