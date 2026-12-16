import json

from common.ledger import Ledger
from common.llm import LLM
from agent_files import agent
from agent_files.system import SKILLS_DIR, _rung_params

from .conftest import ScriptedBedrock, resp_text, resp_tool_use


class FakeCoordinator:
    """Stands in for Coordinator: scripted tool_specs, counts and records every call_tool."""

    def __init__(self, specs=None, result=""):
        self._specs = specs or [{"toolSpec": {"name": "kb__search", "description": "d",
                                                "inputSchema": {"json": {"type": "object",
                                                                          "properties": {}}}}}]
        self._result = result
        self.calls = []

    def tool_specs(self):
        return self._specs

    def call_tool(self, name, args):
        self.calls.append((name, args))
        return self._result(name, args) if callable(self._result) else self._result


def _model_iterations(trace):
    return [t for t in trace if "iteration" in t]


def test_keep_requires_prior_read_then_forget_removes(cfg, coordinator):
    fake = ScriptedBedrock([
        resp_tool_use("knowledge_base__search", {"pattern": "postgres"}, tool_use_id="t1"),
        resp_tool_use("keep", {"pointer": "kb_doc_a#p1", "note": "too early"}, tool_use_id="t2"),
        resp_tool_use("knowledge_base__read_document", {"doc_id": "kb_doc_a"}, tool_use_id="t3"),
        resp_tool_use("keep", {"pointer": "kb_doc_a#p1", "note": "db is postgres"}, tool_use_id="t4"),
        resp_tool_use("forget", {"pointer": "kb_doc_a#p1"}, tool_use_id="t5"),
        resp_text('{"answer": "PostgreSQL", "citations": []}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    result = agent.run("What database does Zeleneon use?", params, limits, llm, coordinator,
                        SKILLS_DIR, Ledger(cfg))

    keep_traces = [t for t in result["trace"] if t.get("tool") == "keep"]
    assert keep_traces[0]["is_error"] is True
    assert keep_traces[1]["is_error"] is False

    # Round 2's rebuilt messages carry round 1's (the failed keep's) tool result verbatim.
    round2_messages = fake.calls[2]["messages"]
    tool_result_text = round2_messages[2]["content"][0]["toolResult"]["content"][0]["text"]
    assert tool_result_text == "read the document first"

    model_iters = _model_iterations(result["trace"])
    assert model_iters[-1]["notebook_size"] == 0  # forgotten before the final call
    assert result["answer"] == "PostgreSQL"


def test_keep_stores_the_read_paragraph_text_alongside_the_note(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: "[doc#p0] the verified paragraph text")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t1"),
        resp_tool_use("keep", {"pointer": "doc#p0", "note": "why it matters"}, tool_use_id="t2"),
        resp_text('{"answer": "a", "citations": ["doc#p0"]}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    # Round 3's rebuilt context must show the evidence text, not just the note.
    round3_messages = fake.calls[2]["messages"]
    context_text = round3_messages[0]["content"][0]["text"]
    assert "doc#p0: why it matters | evidence: the verified paragraph text" in context_text


def test_duplicate_call_is_not_executed(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: json.dumps(
        {"total_hits": 0, "hits": []}))
    fake = ScriptedBedrock([
        resp_tool_use("kb__search", {"pattern": "postgres"}, tool_use_id="t1"),
        resp_tool_use("kb__search", {"pattern": "POSTGRES"}, tool_use_id="t2"),  # case-fold duplicate
        resp_text("INSUFFICIENT_EVIDENCE"),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    assert len(fake_coord.calls) == 1  # the duplicate was never dispatched
    round2_messages = fake.calls[2]["messages"]
    tool_result_text = round2_messages[2]["content"][0]["toolResult"]["content"][0]["text"]
    assert tool_result_text == "duplicate of #1"


def test_six_unproductive_rounds_with_empty_notebook_gives_insufficient_evidence_no_extra_call(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: json.dumps(
        {"total_hits": 0, "hits": []}))
    fake = ScriptedBedrock([
        resp_tool_use("kb__search", {"pattern": f"term{i}"}, tool_use_id=f"t{i}")
        for i in range(6)
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    assert result["llm_calls"] == 6  # no 7th (final) model call
    assert result["abstained"] is True
    assert result["answer"] == "INSUFFICIENT_EVIDENCE"
    assert result["trace"][-1] == {"stop_reason": "unproductive_limit"}


def test_message_chars_bounded_for_h3_but_grow_for_h0(cfg):
    big_result = f"[big#p0] {'z' * 11900}"
    fake_coord = FakeCoordinator(result=big_result)

    responses0 = [resp_tool_use("kb__search", {"start_paragraph": i}, tool_use_id=f"t{i}")
                  for i in range(10)] + [resp_text('{"answer": "a", "citations": []}')]
    llm0 = LLM(cfg, client=ScriptedBedrock(responses0))
    params0, limits0 = _rung_params("H0")
    limits0 = dict(limits0, max_llm_calls=50, max_tool_calls=50)
    result0 = agent.run("q", params0, limits0, llm0, fake_coord, SKILLS_DIR, Ledger(cfg))
    chars0 = [t["message_chars"] for t in _model_iterations(result0["trace"])]
    assert chars0 == sorted(chars0)
    assert chars0[-1] > chars0[0] * 5  # H0 keeps appending every round's full result

    responses3 = [resp_tool_use("kb__search", {"start_paragraph": i}, tool_use_id=f"t{i}")
                  for i in range(10)] + [resp_text('{"answer": "a", "citations": []}')]
    llm3 = LLM(cfg, client=ScriptedBedrock(responses3))
    params3, limits3 = _rung_params("H3")
    params3 = dict(params3, max_unproductive_rounds=20)  # isolate from the stopping behaviour
    limits3 = dict(limits3, max_llm_calls=50, max_tool_calls=50)
    result3 = agent.run("q", params3, limits3, llm3, fake_coord, SKILLS_DIR, Ledger(cfg))
    chars3 = [t["message_chars"] for t in _model_iterations(result3["trace"])]
    assert chars3[9] < 2 * (len(big_result) + 2000)  # one capped result + notebook + log


def test_budget_limit_with_a_non_empty_notebook_forces_one_final_call(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: "[doc#p0] some paragraph text")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t1"),
        resp_tool_use("keep", {"pointer": "doc#p0", "note": "n"}, tool_use_id="t2"),
        resp_text('{"answer": "forced-final", "citations": []}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")
    limits = dict(limits, max_tool_calls=2)

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    assert result["llm_calls"] == 3
    assert result["answer"] == "forced-final"
    assert result["trace"][-1] == {"stop_reason": "budget_limit"}


def test_budget_limit_and_model_still_calls_tool_gives_forced_stop(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: "[doc#p0] some paragraph text")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t1"),
        resp_tool_use("keep", {"pointer": "doc#p0", "note": "n"}, tool_use_id="t2"),
        resp_tool_use("kb__search", {"pattern": "more"}, tool_use_id="t3"),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")
    limits = dict(limits, max_tool_calls=2)

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    assert result["llm_calls"] == 3  # no further call after the model disobeyed
    assert result["abstained"] is True
    assert result["answer"] == "INSUFFICIENT_EVIDENCE"
    assert result["trace"][-1] == {"stop_reason": "forced_stop"}


def test_trace_has_per_iteration_fields_for_h0_and_h3(cfg, coordinator):
    fields = {"iteration", "input_tokens", "output_tokens", "cumulative_input_tokens",
              "message_chars", "notebook_size", "tools_called"}

    fake0 = ScriptedBedrock([
        resp_tool_use("knowledge_base__search", {"pattern": "postgres"}),
        resp_text('{"answer": "PostgreSQL", "citations": []}'),
    ])
    params0, limits0 = _rung_params("H0")
    result0 = agent.run("q", params0, limits0, LLM(cfg, client=fake0), coordinator, SKILLS_DIR,
                         Ledger(cfg))
    for t in _model_iterations(result0["trace"]):
        assert fields <= t.keys()
    assert result0["trace"][-1] == {"stop_reason": "answered"}

    fake3 = ScriptedBedrock([
        resp_tool_use("knowledge_base__search", {"pattern": "postgres"}),
        resp_text('{"answer": "PostgreSQL", "citations": []}'),
    ])
    params3, limits3 = _rung_params("H3")
    result3 = agent.run("q", params3, limits3, LLM(cfg, client=fake3), coordinator, SKILLS_DIR,
                         Ledger(cfg))
    for t in _model_iterations(result3["trace"]):
        assert fields <= t.keys()
    assert result3["trace"][-1] == {"stop_reason": "answered"}


def test_trace_keeps_full_tool_result_and_exact_messages_sent(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: json.dumps(
        {"total_hits": 0, "hits": []}))
    fake = ScriptedBedrock([
        resp_tool_use("kb__search", {"pattern": "postgres"}, tool_use_id="t1"),
        resp_text("INSUFFICIENT_EVIDENCE"),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    tool_trace = next(t for t in result["trace"] if t.get("tool") == "kb__search")
    assert tool_trace["result_text"] == json.dumps({"total_hits": 0, "hits": []})

    model_iters = _model_iterations(result["trace"])
    assert model_iters[1]["messages"] == fake.calls[1]["messages"]


def test_answer_without_read_document_or_keep_is_flagged_ungrounded(cfg):
    fake_coord = FakeCoordinator()
    fake = ScriptedBedrock([
        resp_text('{"answer": "PostgreSQL", "citations": ["kb_doc_a#p1"]}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    assert result["abstained"] is False
    assert result["answer"] == "PostgreSQL"  # original response kept in the record for diagnosis
    assert result["error"] is not None


def test_citation_not_in_notebook_is_flagged_ungrounded(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: f"[{args.get('doc_id')}#p0] evidence")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t1"),
        resp_tool_use("keep", {"pointer": "doc#p0", "note": "n"}, tool_use_id="t2"),
        resp_text('{"answer": "a", "citations": ["doc#p9"]}'),  # never read or kept
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    assert result["abstained"] is False
    assert result["error"] is not None


def test_citation_to_forgotten_evidence_is_flagged_ungrounded(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: f"[{args.get('doc_id')}#p0] evidence")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc_a"}, tool_use_id="t1"),
        resp_tool_use("keep", {"pointer": "doc_a#p0", "note": "n"}, tool_use_id="t2"),
        resp_tool_use("kb__read_document", {"doc_id": "doc_b"}, tool_use_id="t3"),
        resp_tool_use("keep", {"pointer": "doc_b#p0", "note": "n2"}, tool_use_id="t4"),
        resp_tool_use("forget", {"pointer": "doc_a#p0"}, tool_use_id="t5"),
        # notebook is non-empty (doc_b#p0) but the citation is the forgotten pointer.
        resp_text('{"answer": "a", "citations": ["doc_a#p0"]}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    assert result["abstained"] is False
    assert result["error"] is not None


def test_valid_kept_evidence_with_matching_citation_is_grounded(cfg):
    fake_coord = FakeCoordinator(result=lambda name, args: f"[{args.get('doc_id')}#p0] evidence")
    fake = ScriptedBedrock([
        resp_tool_use("kb__read_document", {"doc_id": "doc"}, tool_use_id="t1"),
        resp_tool_use("keep", {"pointer": "doc#p0", "note": "n"}, tool_use_id="t2"),
        resp_text('{"answer": "a", "citations": ["doc#p0"]}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H3")

    result = agent.run("q", params, limits, llm, fake_coord, SKILLS_DIR, Ledger(cfg))

    assert result["abstained"] is False
    assert result["error"] is None
