from common.ledger import Ledger
from common.llm import LLM
from common.records import AnswerRecord
from agent_files import agent
from agent_files.agent import _load_skill_spec
from agent_files.system import SKILLS_DIR, _rung_params

from .conftest import ScriptedBedrock, resp_text, resp_tool_use


def test_coordinator_loop_one_tool_then_answer_yields_record(cfg, coordinator):
    fake = ScriptedBedrock([
        resp_tool_use("knowledge_base__search", {"pattern": "postgres"}),
        resp_text('{"answer": "PostgreSQL", "citations": ["kb_doc_a#p2"]}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H0")

    result = agent.run("What database does Zeleneon use?", params, limits, llm, coordinator,
                        SKILLS_DIR, Ledger(cfg))

    record = AnswerRecord(
        question_id="q1", system="holyfield", rung="H0", split="dev",
        answer=result["answer"], citations=result["citations"], abstained=result["abstained"],
        llm_calls=result["llm_calls"], tool_calls=result["tool_calls"],
        input_tokens=result["input_tokens"], output_tokens=result["output_tokens"],
        cost_usd=result["cost_usd"], latency_s=result["latency_s"], model="openai.gpt-oss-120b-1:0",
    )
    assert record.tool_calls == 1
    assert record.llm_calls == 2
    assert record.answer == "PostgreSQL"
    assert record.citations == ["kb_doc_a#p2"]


def test_limit_hit_forces_a_final_no_tools_answer(cfg, coordinator):
    fake = ScriptedBedrock([
        resp_tool_use("knowledge_base__search", {"pattern": "postgres"}),
        resp_text("forced-final-answer"),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H0")
    limits = dict(limits, max_tool_calls=1)

    result = agent.run("q", params, limits, llm, coordinator, SKILLS_DIR, Ledger(cfg))

    assert result["tool_calls"] == 1
    assert result["llm_calls"] == 2
    # Bedrock rejects a request with toolUse/toolResult blocks and no toolConfig, so tools
    # must still be offered on the forced-final call; the model is just told not to use them.
    assert "toolConfig" in fake.calls[1]
    last_user_content = fake.calls[1]["messages"][-1]["content"]
    assert any("budget exhausted" in b.get("text", "").lower() for b in last_user_content)
    assert result["answer"] == "forced-final-answer"


def test_limit_hit_and_model_still_calls_tool_abstains(cfg, coordinator):
    fake = ScriptedBedrock([
        resp_tool_use("knowledge_base__search", {"pattern": "postgres"}),
        resp_tool_use("knowledge_base__search", {"pattern": "more"}, tool_use_id="tu2"),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H0")
    limits = dict(limits, max_tool_calls=1)

    result = agent.run("q", params, limits, llm, coordinator, SKILLS_DIR, Ledger(cfg))

    assert result["tool_calls"] == 1
    assert result["llm_calls"] == 2
    assert result["abstained"] is True
    assert result["answer"] == "INSUFFICIENT_EVIDENCE"
    assert any(t.get("forced_stop") for t in result["trace"])


def test_answer_passes_through_unchanged_when_a_list(cfg, coordinator):
    fake = ScriptedBedrock([
        resp_text('{"answer": ["Ann", "Bo"], "citations": ["kb_doc_a#p2"]}'),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H0")

    result = agent.run("Who owns Zeleneon?", params, limits, llm, coordinator, SKILLS_DIR, Ledger(cfg))

    assert result["answer"] == ["Ann", "Bo"]


def test_load_skill_rejects_a_name_outside_the_listed_skills(cfg, coordinator):
    fake = ScriptedBedrock([
        resp_tool_use("load_skill", {"name": "../../etc/passwd"}),
        resp_text("INSUFFICIENT_EVIDENCE"),
    ])
    llm = LLM(cfg, client=fake)
    params, limits = _rung_params("H1")

    result = agent.run("q", params, limits, llm, coordinator, SKILLS_DIR, Ledger(cfg))

    tool_trace = next(t for t in result["trace"] if t.get("tool") == "load_skill")
    assert tool_trace["is_error"] is True


def test_h1_exposes_load_skill_and_h0_does_not(coordinator):
    base_tools = coordinator.tool_specs()
    h1_tools = base_tools + [_load_skill_spec()]

    h0_names = {t["toolSpec"]["name"] for t in base_tools}
    h1_names = {t["toolSpec"]["name"] for t in h1_tools}

    assert "load_skill" not in h0_names
    assert "load_skill" in h1_names
