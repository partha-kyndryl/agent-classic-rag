"""One reasoning agent: Bedrock Converse via common.llm.LLM, driven by a tool-use loop
against the coordinator's MCP tools (plus load_skill when the rung enables skills).
"""
import time

from common.prompts import ANSWER_RULES, parse_answer

INVESTIGATION_METHOD = """Investigation method:
1. Interpret the question.
2. Call list_custodians() and identify which custodian(s) could hold relevant evidence.
3. Search the relevant custodian(s) for the question's key terms.
4. Read the matching documents and the paragraphs around each match.
5. Follow any document references you find, and investigate unresolved conditions.
6. Keep searching while the evidence you have is insufficient to answer confidently.
7. Produce an answer grounded only in paragraphs you read, with citations.
8. Abstain (reply exactly INSUFFICIENT_EVIDENCE) when the evidence is not sufficient.
"""

SKILLS_NOTE = ("You also have a load_skill(name) tool. Available skills: {names}. Load the skill "
               "for a custodian before investigating it for the first time in this conversation.")

VERIFY_NOTE = ("Before giving your final answer, re-check that every claim you are about to make is "
               "supported by a paragraph you actually read with read_document; drop or qualify any "
               "claim that is not, and cite only paragraphs you read.")

FORCED_FINAL_TEXT = ("Budget exhausted. Give the final answer now in the required JSON. "
                      "Do not call tools.")


def _load_skill_spec() -> dict:
    return {
        "toolSpec": {
            "name": "load_skill",
            "description": "Load an investigation skill's instructions by name.",
            "inputSchema": {"json": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            }},
        }
    }


def system_prompt(params: dict, skill_names: list) -> list:
    parts = [ANSWER_RULES, INVESTIGATION_METHOD]
    if params["skills"]:
        parts.append(SKILLS_NOTE.format(names=", ".join(skill_names)))
    if params["verify"]:
        parts.append(VERIFY_NOTE)
    return [{"text": "\n".join(parts)}]


def run(question_text, params, limits, llm, coordinator, skills_dir, ledger, system="holyfield"):
    skill_names = sorted(p.stem for p in skills_dir.glob("*.md")) if params["skills"] else []

    tools = coordinator.tool_specs()
    if params["skills"]:
        tools = tools + [_load_skill_spec()]

    messages = [{"role": "user", "content": [{"text": question_text}]}]

    llm_calls = tool_calls = read_chars = 0
    input_tokens = output_tokens = 0
    cost_usd = 0.0
    trace = []
    start = time.monotonic()

    def within_limits():
        return (llm_calls < limits["max_llm_calls"] and tool_calls < limits["max_tool_calls"]
                and read_chars < limits["max_read_chars"]
                and (time.monotonic() - start) < limits["max_wall_s"])

    sys_prompt = system_prompt(params, skill_names)
    final_text = None
    forced = False
    forced_stop = False

    while True:
        if not within_limits() and not forced:
            messages[-1]["content"].append({"text": FORCED_FINAL_TEXT})
            forced = True

        # Bedrock Converse rejects toolUse/toolResult blocks without toolConfig, so tools
        # stay on the request even once a limit is hit; FORCED_FINAL_TEXT asks it not to use them.
        result = llm.converse("answer", messages, system=sys_prompt, tools=tools,
                               purpose=f"{system}:answer")
        llm_calls += 1
        input_tokens += result.input_tokens
        output_tokens += result.output_tokens
        cost_usd += result.cost_usd
        ledger.log(system, "query", "answer", component="llm", trigger="per_question",
                   wall_s=result.latency_s, cost_usd=result.cost_usd)

        message = result.raw["output"]["message"]
        messages.append(message)
        stop_reason = result.raw.get("stopReason")
        tool_uses = [b["toolUse"] for b in message.get("content", []) if "toolUse" in b]
        trace.append({"stopReason": stop_reason, "content": message.get("content", [])})

        if stop_reason != "tool_use" or not tool_uses:
            final_text = result.text
            break

        if forced:
            trace.append({"forced_stop": True})
            forced_stop = True
            break

        result_blocks = []
        for tu in tool_uses:
            tool_use_id, name, args = tu["toolUseId"], tu["name"], tu.get("input") or {}
            if not within_limits():
                text, is_error = "limit reached; not executed", True
            else:
                tool_calls += 1
                try:
                    if name == "load_skill":
                        skill_name = args.get("name")
                        if skill_name not in skill_names:
                            raise ValueError(f"unknown skill: {skill_name!r}")
                        text = (skills_dir / f"{skill_name}.md").read_text()
                        ledger.log(system, "query", "load_skill", component="skills",
                                   trigger="per_question")
                    else:
                        text = coordinator.call_tool(name, args)
                    is_error = False
                except Exception as e:
                    text, is_error = str(e), True
            read_chars += len(text)
            trace.append({"tool": name, "args": args, "result_chars": len(text), "is_error": is_error})
            result_blocks.append({"toolResult": {"toolUseId": tool_use_id, "content": [{"text": text}],
                                                  "status": "error" if is_error else "success"}})
        messages.append({"role": "user", "content": result_blocks})

    if forced_stop:
        answer, citations, abstained = "INSUFFICIENT_EVIDENCE", [], True
    else:
        answer, citations, abstained = parse_answer(final_text)
    return {
        "answer": answer,
        "citations": citations,
        "abstained": abstained,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "latency_s": time.monotonic() - start,
        "trace": trace,
    }
