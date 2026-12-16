"""One reasoning agent: Bedrock Converse via common.llm.LLM, driven by a tool-use loop
against the coordinator's MCP tools (plus load_skill when the rung enables skills).

H0-H2 are append-only: every message ever exchanged stays in `messages` and is re-sent on
every call. H3 (``params["memory"] == "working"``) instead rebuilds the conversation from
scratch each call out of a bounded evidence notebook, a search history log, and only the
immediately preceding tool exchange - see `_run_working_memory`.
"""
import json
import re
import time
from collections import OrderedDict

from common.prompts import ANSWER_RULES, parse_answer
from common.guides import Guides, GlossaryEntry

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

H3_INVESTIGATION_METHOD = """Investigation method (investigate documents, don't just grep them):
1. Call list_custodians() and identify which custodian(s) could hold relevant evidence.
2. Use search() only to find candidate documents and paragraphs - snippets are never
   evidence, only pointers to documents worth opening. Prefer specific identifiers (names,
   ids, dates, component names) over broad terms; a narrow pattern finds the right
   paragraph faster than paging through a broad one. Search history lists the hits of
   earlier searches; open them with read_document rather than repeating a search.
3. Open promising documents with read_document() and inspect the paragraphs around each
   match.
4. Follow references you find (wikilinks, names, incident ids, other custodians) when the
   question needs them.
5. keep(pointer, note) every paragraph, once read_document has shown you it bears on the
   question; forget(pointer) anything that turns out not to matter. Anything not kept is
   discarded at the end of this turn.
6. Stop investigating and answer as soon as the notebook supports a complete answer; don't
   keep searching once it does.
7. Answer only from the notebook, citing its pointers.
8. Abstain (reply exactly INSUFFICIENT_EVIDENCE) when the notebook is not sufficient.
"""

H4_INVESTIGATION_METHOD = """Investigation method (investigate documents, don't just grep them):
1. Call list_custodians() and identify which custodian(s) could hold relevant evidence.
2. Use search() only to find candidate documents and paragraphs - snippets are never
   evidence, only pointers to documents worth opening. Prefer specific identifiers (names,
   ids, dates, component names) over broad terms; a narrow pattern finds the right
   paragraph faster than paging through a broad one. Search history lists the hits of
   earlier searches; open them with read_document rather than repeating a search.
3. Open promising documents with read_document() and inspect the paragraphs around each
   match.
4. Follow references you find (wikilinks, names, incident ids, other custodians) when the
   question needs them.
5. A reader keeps relevant paragraphs of each document you read; you may also keep(...) or
   forget(...) yourself.
6. Stop investigating and answer as soon as the notebook supports a complete answer; don't
   keep searching once it does.
7. Answer only from the notebook, citing its pointers.
8. Abstain (reply exactly INSUFFICIENT_EVIDENCE) when the notebook is not sufficient.
"""

H5_INVESTIGATION_METHOD = H4_INVESTIGATION_METHOD.replace(
    "1. Call list_custodians() and identify which custodian(s) could hold relevant evidence.",
    "1. Use the organisational briefing to decide which collections, sections and metadata fields hold the evidence.")

READER_INSTRUCTIONS = ('Decide which paragraphs from the read result directly bear on the question. '
                        'Reply with JSON only: {"keep": [{"pointer": "doc_id#pN", "note": "<why, '
                        '<=300 chars>"}], "leads": ["<reference to follow>"]}. Keep only paragraphs '
                        'that directly bear on the question; use an empty list if none.')

SKILLS_NOTE = ("You also have a load_skill(name) tool. Available skills: {names}. Load the skill "
               "for a custodian before investigating it for the first time in this conversation.")

VERIFY_NOTE = ("Before giving your final answer, re-check that every claim you are about to make is "
               "supported by a paragraph you actually read with read_document; drop or qualify any "
               "claim that is not, and cite only paragraphs you read.")

FORCED_FINAL_TEXT = ("Budget exhausted. Give the final answer now in the required JSON. "
                      "Do not call tools.")

H3_FORCED_FINAL_TEXT = ("Investigation budget exhausted. Answer now using only the notebook above; "
                         "do not call tools.")

NOTEBOOK_REMINDER = ("Reminder: only paragraphs you keep() survive to the next turn; any search or "
                      "read_document result you do not keep is discarded after this turn.")

READ_POINTER_RE = re.compile(r"^\[([A-Za-z0-9_.\-]+#p\d+)\] ?(.*)$")
MORE_MARKER_RE = re.compile(r"^\[more: ")
EVIDENCE_CAP_CHARS = 600
ORIENTATION_TOOLS = {"list_custodians", "load_skill", "forget", "lookup_glossary"}


def _lookup_glossary_spec():
    return {"toolSpec": {"name": "lookup_glossary",
                         "description": "Look up a domain term in the organisational glossary.",
                         "inputSchema": {"json": {"type": "object", "properties": {
                             "term": {"type": "string"}}, "required": ["term"]}}}}


def _glossary_line(entry):
    aliases = f" (aka {', '.join(entry.aliases)})" if entry.aliases else ""
    pointers = ", ".join(entry.sources)
    return (f"{entry.term}{aliases} — {entry.kind}. {entry.definition} [{entry.status}] "
            f"({entry.custodian}; src: {pointers})")


def _h5_system_prompt(guides):
    briefing = ["Organisational briefing", guides.corpus_guide]
    for custodian in sorted(guides.cards):
        briefing.extend([f"Custodian: {custodian}", guides.cards[custodian]])
    return [{"text": "\n\n".join([ANSWER_RULES, H5_INVESTIGATION_METHOD, VERIFY_NOTE,
                                     *briefing])}]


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


def _keep_spec() -> dict:
    return {
        "toolSpec": {
            "name": "keep",
            "description": "Keep a paragraph you have read as evidence, with a short note on why "
                            "it matters. pointer must be a doc_id#pN returned by read_document "
                            "earlier in this question.",
            "inputSchema": {"json": {
                "type": "object",
                "properties": {
                    "pointer": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["pointer", "note"],
            }},
        }
    }


def _forget_spec() -> dict:
    return {
        "toolSpec": {
            "name": "forget",
            "description": "Remove a paragraph pointer from the evidence notebook.",
            "inputSchema": {"json": {
                "type": "object",
                "properties": {"pointer": {"type": "string"}},
                "required": ["pointer"],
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


def _h3_system_prompt(params: dict, skill_names: list) -> list:
    method = H4_INVESTIGATION_METHOD if params.get("reader") else H3_INVESTIGATION_METHOD
    parts = [ANSWER_RULES, method]
    if params["skills"]:
        parts.append(SKILLS_NOTE.format(names=", ".join(skill_names)))
    if params["verify"]:
        parts.append(VERIFY_NOTE)
    return [{"text": "\n".join(parts)}]


def _normalize_args(args: dict) -> str:
    def norm(v):
        if isinstance(v, str):
            return v.casefold()
        if isinstance(v, dict):
            return {k.casefold(): norm(val) for k, val in v.items()}
        if isinstance(v, list):
            return [norm(x) for x in v]
        return v

    return json.dumps(norm(args or {}), sort_keys=True)


def _notebook_text(notebook: OrderedDict) -> str:
    if not notebook:
        return "(empty)"
    return "\n".join(f"{pointer}: {entry['note']} | evidence: {entry['evidence']}"
                      for pointer, entry in notebook.items())


def _history_text(history: list) -> str:
    return "\n".join(history) if history else "(empty)"


def _h3_context_text(question_text: str, notebook: OrderedDict, history: list, forced: bool,
                     glossary_lines=None) -> str:
    parts = [question_text, "", "Notebook:", _notebook_text(notebook), "", "Search history:",
             _history_text(history), "", NOTEBOOK_REMINDER]
    if glossary_lines:
        parts += ["", "Glossary looked up:", *glossary_lines]
    if forced:
        parts += ["", H3_FORCED_FINAL_TEXT]
    return "\n".join(parts)


def _record_read_paragraphs(text: str, read_paragraphs: dict) -> None:
    # The coordinator joins each list item read_document returned into plain text (not a
    # JSON array); a paragraph's own text may itself contain newlines, so each pointer's
    # text runs until the next "[doc_id#pN]"/"[more: ...]" line or the end of the result.
    pointer, buf = None, []

    def flush():
        if pointer is not None:
            read_paragraphs[pointer] = "\n".join(buf).strip()

    for line in text.split("\n"):
        if MORE_MARKER_RE.match(line):
            flush()
            pointer = None
            continue
        m = READ_POINTER_RE.match(line)
        if m:
            flush()
            pointer, buf = m.group(1), [m.group(2)]
        elif pointer is not None:
            buf.append(line)
    flush()


def _parse_reader_output(raw: str):
    # gpt-oss often writes reasoning before the JSON: take the last object with a "keep" key.
    decoder, data = json.JSONDecoder(), None
    for i, ch in enumerate(raw or ""):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(raw, i)
        except ValueError:
            continue
        if isinstance(obj, dict) and "keep" in obj:
            data = obj
    if data is None:
        return [], []
    keep, leads = data.get("keep") or [], data.get("leads") or []
    if not isinstance(keep, list) or not isinstance(leads, list):
        return [], []
    return keep, leads


def _run_reader(question_text, notebook, read_text, llm, ledger, system, trace):
    local_paragraphs = {}
    _record_read_paragraphs(read_text, local_paragraphs)
    prompt = f"{question_text}\n\nNotebook:\n{_notebook_text(notebook)}\n\nRead result:\n{read_text}"
    messages = [{"role": "user", "content": [{"text": prompt}]}]
    result = llm.converse("rerank", messages, system=[{"text": READER_INSTRUCTIONS}],
                           purpose="holyfield:reader")
    ledger.log(system, "query", "reader", component="reader", trigger="per_question",
               wall_s=result.latency_s, cost_usd=result.cost_usd)

    keep_items, leads = _parse_reader_output(result.text)
    kept = []
    for item in keep_items:
        if not isinstance(item, dict):
            continue
        pointer = item.get("pointer")
        if pointer not in local_paragraphs:
            continue
        is_new = pointer not in notebook
        notebook[pointer] = {
            "note": (item.get("note") or "")[:300],
            "evidence": local_paragraphs[pointer][:EVIDENCE_CAP_CHARS],
        }
        kept.append((pointer, is_new))

    trace.append({"reader": True, "input_tokens": result.input_tokens,
                  "output_tokens": result.output_tokens, "kept": [p for p, _ in kept],
                  "leads": leads, "raw_output": result.text})

    kept_line = ", ".join(p for p, _ in kept) if kept else "none"
    leads_line = ", ".join(leads) if leads else "none"
    reader_line = f"reader kept: {kept_line} | leads: {leads_line}"
    return reader_line, any(is_new for _, is_new in kept), result


def _call_outcome(name: str, text: str) -> str:
    if name.endswith("__search"):
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            return "ok"
        if isinstance(data, dict) and "total_hits" in data:
            pointers = ", ".join(f"{h['doc_id']}#p{h['paragraph']}" for h in data.get("hits", []))
            return f"{data['total_hits']} total_hits; hits: {pointers}"
    elif name.endswith("__read_document"):
        return f"{len(text.splitlines())} paragraphs returned"
    return "ok"


def run(question_text, params, limits, llm, coordinator, skills_dir, ledger, system="holyfield",
        guides=None):
    if params.get("memory") == "working":
        return _run_working_memory(question_text, params, limits, llm, coordinator, skills_dir,
                                    ledger, system, guides)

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
    outcome_reason = "answered"

    while True:
        if not within_limits() and not forced:
            messages[-1]["content"].append({"text": FORCED_FINAL_TEXT})
            forced = True

        # Bedrock Converse rejects toolUse/toolResult blocks without toolConfig, so tools
        # stay on the request even once a limit is hit; FORCED_FINAL_TEXT asks it not to use them.
        messages_json = json.dumps(messages)
        message_chars = len(messages_json)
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
        trace.append({
            "stopReason": stop_reason, "content": message.get("content", []),
            "iteration": llm_calls, "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens, "cumulative_input_tokens": input_tokens,
            "message_chars": message_chars, "notebook_size": 0,
            "tools_called": [tu["name"] for tu in tool_uses],
            "messages": json.loads(messages_json),
        })

        if stop_reason != "tool_use" or not tool_uses:
            final_text = result.text
            outcome_reason = "budget_limit" if forced else "answered"
            break

        if forced:
            trace.append({"forced_stop": True})
            forced_stop = True
            outcome_reason = "forced_stop"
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
            trace.append({"tool": name, "args": args, "result_chars": len(text),
                          "result_text": text, "is_error": is_error})
            result_blocks.append({"toolResult": {"toolUseId": tool_use_id, "content": [{"text": text}],
                                                  "status": "error" if is_error else "success"}})
        messages.append({"role": "user", "content": result_blocks})

    if forced_stop:
        answer, citations, abstained = "INSUFFICIENT_EVIDENCE", [], True
    else:
        answer, citations, abstained = parse_answer(final_text)
    trace.append({"stop_reason": outcome_reason})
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


def _run_working_memory(question_text, params, limits, llm, coordinator, skills_dir, ledger, system,
                        guides=None):
    skill_names = sorted(p.stem for p in skills_dir.glob("*.md")) if params["skills"] else []

    tools = coordinator.tool_specs() + [_keep_spec(), _forget_spec()]
    if guides is not None:
        tools = [spec for spec in tools if spec["toolSpec"]["name"] != "list_custodians"
                 and not spec["toolSpec"]["name"].endswith("__describe")]
        tools.append(_lookup_glossary_spec())
    if params["skills"]:
        tools = tools + [_load_skill_spec()]

    sys_prompt = _h5_system_prompt(guides) if guides is not None else _h3_system_prompt(params, skill_names)
    max_unproductive = params["max_unproductive_rounds"]

    notebook = OrderedDict()
    read_paragraphs = {}
    history = []
    glossary_lines = [_glossary_line(e) for e in guides.glossary_for(question_text)] if guides else []
    seen_signatures = {}
    unproductive_rounds = 0
    call_k = 0

    llm_calls = tool_calls = read_chars = 0
    input_tokens = output_tokens = 0
    cost_usd = 0.0
    trace = []
    if guides is not None:
        trace.append({"briefing_chars": len(_h5_system_prompt(guides)[0]["text"])})
    start = time.monotonic()

    def within_limits():
        return (llm_calls < limits["max_llm_calls"] and tool_calls < limits["max_tool_calls"]
                and read_chars < limits["max_read_chars"]
                and (time.monotonic() - start) < limits["max_wall_s"])

    prev_tool_use = None
    prev_tool_results = None
    forced = False
    limit_reason = None
    final_text = None
    outcome_reason = None

    while True:
        stop_investigating = unproductive_rounds >= max_unproductive or not within_limits()
        if stop_investigating and not forced:
            limit_reason = ("unproductive_limit" if unproductive_rounds >= max_unproductive
                             else "budget_limit")
            if not notebook:
                final_text = "INSUFFICIENT_EVIDENCE"
                outcome_reason = limit_reason
                break
            forced = True

        context_text = _h3_context_text(question_text, notebook, history, forced, glossary_lines)
        messages = [{"role": "user", "content": [{"text": context_text}]}]
        if prev_tool_use is not None:
            # Bedrock rejects replayed toolUse names outside [a-zA-Z0-9_-]+ (gpt-oss sometimes emits them).
            messages.append({"role": "assistant", "content": [
                {"toolUse": {**tu, "name": re.sub(r"[^a-zA-Z0-9_-]", "_", tu["name"])}} for tu in prev_tool_use]})
            messages.append({"role": "user", "content": prev_tool_results})
        messages_json = json.dumps(messages)
        message_chars = len(messages_json)

        result = llm.converse("answer", messages, system=sys_prompt, tools=tools,
                               purpose=f"{system}:answer")
        llm_calls += 1
        input_tokens += result.input_tokens
        output_tokens += result.output_tokens
        cost_usd += result.cost_usd
        ledger.log(system, "query", "answer", component="llm", trigger="per_question",
                   wall_s=result.latency_s, cost_usd=result.cost_usd)

        message = result.raw["output"]["message"]
        stop_reason = result.raw.get("stopReason")
        tool_uses = [b["toolUse"] for b in message.get("content", []) if "toolUse" in b]
        trace.append({
            "stopReason": stop_reason, "content": message.get("content", []),
            "iteration": llm_calls, "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens, "cumulative_input_tokens": input_tokens,
            "message_chars": message_chars, "notebook_size": len(notebook),
            "tools_called": [tu["name"] for tu in tool_uses],
            "messages": json.loads(messages_json),
        })

        if stop_reason != "tool_use" or not tool_uses:
            final_text = result.text
            outcome_reason = limit_reason if forced else "answered"
            break

        if forced:
            trace.append({"forced_stop": True})
            final_text = "INSUFFICIENT_EVIDENCE"
            outcome_reason = "forced_stop"
            break

        round_had_new_keep = False
        result_blocks = []
        for tu in tool_uses:
            tool_use_id, name, args = tu["toolUseId"], tu["name"], tu.get("input") or {}
            signature = (name, _normalize_args(args))
            call_k += 1
            k = call_k
            if signature in seen_signatures:
                text = (f"duplicate of #{seen_signatures[signature]}: its hits are in the "
                        "search history; open one with read_document")
                is_error = True
                outcome = text
            else:
                seen_signatures[signature] = k
                if not within_limits():
                    text, is_error = "limit reached; not executed", True
                    outcome = text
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
                        elif name == "keep":
                            pointer = args.get("pointer")
                            if pointer not in read_paragraphs:
                                raise ValueError("read the document first")
                            if pointer not in notebook:
                                round_had_new_keep = True
                            notebook[pointer] = {
                                "note": (args.get("note") or "")[:300],
                                "evidence": read_paragraphs[pointer][:EVIDENCE_CAP_CHARS],
                            }
                            text = "kept"
                            ledger.log(system, "query", "keep", component="memory",
                                       trigger="per_question")
                        elif name == "forget":
                            notebook.pop(args.get("pointer"), None)
                            text = "forgotten"
                            ledger.log(system, "query", "forget", component="memory",
                                       trigger="per_question")
                        elif name == "lookup_glossary" and guides is not None:
                            matches = guides.glossary_for(args.get("term", ""))
                            text = "\n".join(_glossary_line(e) for e in matches) or "No glossary entry found."
                            for line in text.splitlines():
                                if line not in glossary_lines:
                                    glossary_lines.append(line)
                        else:
                            text = coordinator.call_tool(name, args)
                            if name.endswith("__read_document"):
                                _record_read_paragraphs(text, read_paragraphs)
                        is_error = False
                    except Exception as e:
                        text, is_error = str(e), True
                    outcome = f"error: {text}" if is_error else _call_outcome(name, text)
                    if not is_error and name.endswith("__read_document") and params.get("reader"):
                        reader_line, reader_kept_new, reader_result = _run_reader(
                            question_text, notebook, text, llm, ledger, system, trace)
                        input_tokens += reader_result.input_tokens
                        output_tokens += reader_result.output_tokens
                        cost_usd += reader_result.cost_usd
                        if reader_kept_new:
                            round_had_new_keep = True
                        text = f"{text}\n{reader_line}"
            read_chars += len(text)
            history.append(f"#{k} {name} {json.dumps(args, sort_keys=True)} → {outcome}")
            trace.append({"tool": name, "args": args, "result_chars": len(text),
                          "result_text": text, "is_error": is_error})
            result_blocks.append({"toolResult": {"toolUseId": tool_use_id, "content": [{"text": text}],
                                                  "status": "error" if is_error else "success"}})

        round_tool_names = {tu["name"] for tu in tool_uses}
        if round_had_new_keep:
            unproductive_rounds = 0
        elif not round_tool_names <= ORIENTATION_TOOLS:
            unproductive_rounds += 1
        prev_tool_use, prev_tool_results = tool_uses, result_blocks

    answer, citations, abstained = parse_answer(final_text)
    trace.append({"stop_reason": outcome_reason})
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
