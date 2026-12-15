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
    # the second call must have been made with no tools offered, forcing a plain answer
    assert "toolConfig" not in fake.calls[1]
    assert result["answer"] == "forced-final-answer"


def test_h1_exposes_load_skill_and_h0_does_not(coordinator):
    base_tools = coordinator.tool_specs()
    h1_tools = base_tools + [_load_skill_spec()]

    h0_names = {t["toolSpec"]["name"] for t in base_tools}
    h1_names = {t["toolSpec"]["name"] for t in h1_tools}

    assert "load_skill" not in h0_names
    assert "load_skill" in h1_names
