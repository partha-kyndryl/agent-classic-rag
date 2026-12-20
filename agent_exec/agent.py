"""The E-series tool loop: the model plans, writes bash/python, runs it in the sandbox, reads the
output and repeats until it answers. No retrieval pipeline: the corpus is plain files.

The model's own reasoning is sent back with each tool turn, so it remembers what it already tried.
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from common.llm import BudgetExceeded

RUN_BASH = {"toolSpec": {
    "name": "run_bash",
    "description": (
        "Execute a bash command in an isolated, network-free sandbox (python3 and standard "
        "GNU utilities like grep/awk/sed/find are available; use `python3 - <<'PY' ... PY` "
        "for Python scripts). Original documents are mounted read-only at /corpus; "
        "per-collection guides, glossaries, and catalogs are mounted read-only at /guides (if present); "
        "/work is an ephemeral writable scratch directory for the current question."
    ),
    "inputSchema": {"json": {
        "type": "object",
        "properties": {"command": {"type": "string",
                                   "description": "Bash command or inline python3 script to execute."}},
        "required": ["command"],
    }},
}}


def _dir_summary(root: Path, mount: str) -> str:
    lines = [f"/{mount}:"]
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_dir():
            files = sorted(p for p in entry.rglob("*") if p.is_file() and not p.name.startswith("."))
            if len(files) <= 10:
                names = ", ".join(f"{f.name} ({f.stat().st_size:,} B)" for f in files)
                lines.append(f"  /{mount}/{entry.name}/ -> {names}")
            else:
                lines.append(f"  /{mount}/{entry.name}/ -> {len(files)} files")
        else:
            lines.append(f"  /{mount}/{entry.name} ({entry.stat().st_size:,} B)")
    return "\n".join(lines)


def _domains_summary(domains: dict) -> str:
    lines = ["/corpus:"]
    for name, path in sorted(domains.items()):
        count = sum(1 for p in Path(path).rglob("*") if p.is_file() and not p.name.startswith("."))
        lines.append(f"  /corpus/{name}/ -> {count} files")
    return "\n".join(lines)


def build_system_prompt(skill_path: Path, corpus, guides_dir: Path | None) -> str:
    """Skill + a map of the mounted folders + the domain registry and corpus overview guide, if
    present. corpus is one folder, or {domain: folder} for a partitioned (Data Mesh) corpus."""
    env = ["# Sandbox Environment",
           "You have read-only access to `/corpus` and `/guides`, and ephemeral write access to `/work`."
           if guides_dir is not None else
           "You have read-only access to `/corpus` (no `/guides` mounted), and ephemeral write access to `/work`.",
           "Available runtimes: `python3` (standard library and PyYAML) and `bash` (`grep`, `awk`, `sed`, `find`, `sort`, `wc`).",
           "", _domains_summary(corpus) if isinstance(corpus, dict) else _dir_summary(Path(corpus), "corpus")]
    if guides_dir is not None:
        env += ["", _dir_summary(Path(guides_dir), "guides")]
    parts = [Path(skill_path).read_text().strip(), "\n".join(env)]
    for name, heading in (("registry.md", "# Sub-Domain Registry"), ("corpus_guide.md", "# Corpus Overview Guide"),
                          ("field_notes.md", "# Field Notes")):
        path = Path(guides_dir) / name if guides_dir is not None else None
        if path is not None and path.is_file():
            parts.append(f"{heading}\n\n" + path.read_text().strip())
    return "\n\n---\n\n".join(parts)


def _tool_input(raw) -> dict:
    """Echo exactly {"command": <string>}: Bedrock rejects echoed tool input it did not like."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {"command": raw}
    command = raw.get("command", "") if isinstance(raw, dict) else ""
    return {"command": command if isinstance(command, str) else json.dumps(command)}


def _as_text(messages) -> list:
    """The conversation with tool calls and results written out as text (no reasoning blocks)."""
    out = []
    for m in messages:
        parts = []
        for b in m["content"]:
            if "toolUse" in b:
                parts.append({"text": "run_bash command:\n" + b["toolUse"]["input"]["command"]})
            elif "toolResult" in b:
                parts.append({"text": "run_bash result:\n" + b["toolResult"]["content"][0]["text"]})
            elif "text" in b:
                parts.append(b)
        out.append({"role": m["role"], "content": parts or [{"text": "(no text)"}]})
    return out


@dataclass
class Run:
    final_text: str = ""
    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None
    steps: list = field(default_factory=list)


def run_agent(question, llm, model, sandbox, system_prompt, max_steps, max_tokens, purpose,
              check=None) -> Run:
    """check(final_text) returns a problem to send back once, or None to accept the answer."""
    run = Run()
    system = [{"text": system_prompt}]

    def call(messages, tools, step):
        fallback = None
        try:
            res = llm.converse(model, messages, system=system, tools=tools, max_tokens=max_tokens,
                               purpose=f"{purpose}:step{step}")
        except Exception as e:  # Bedrock now and then rejects an echoed tool call: resend once as text
            if "toolUse.input" not in str(e):
                raise
            fallback, messages[:] = f"{type(e).__name__}: {e}"[:300], _as_text(messages)
            res = llm.converse(model, messages, system=system, tools=tools, max_tokens=max_tokens,
                               purpose=f"{purpose}:step{step}")
        run.llm_calls += 1
        run.input_tokens += res.input_tokens
        run.output_tokens += res.output_tokens
        run.cache_read_tokens += res.cache_read_tokens
        run.cache_write_tokens += res.cache_write_tokens
        run.cost_usd += res.cost_usd
        content = res.raw["output"]["message"]["content"]
        reasoning = "\n".join(b["reasoningContent"].get("reasoningText", {}).get("text", "")
                              for b in content if "reasoningContent" in b)
        record = {"step": step, "stop_reason": res.raw.get("stopReason", ""),
                  "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                  "cache_read_tokens": res.cache_read_tokens, "cache_write_tokens": res.cache_write_tokens,
                  "cost_usd": res.cost_usd, "latency_s": round(res.latency_s, 3),
                  "reasoning": reasoning, "text": res.text, "executions": []}
        if fallback:
            record["tool_echo_fallback"] = fallback
        run.steps.append(record)
        return res, content, record

    messages = [{"role": "user", "content": [{"text": question}]}]
    stop_note, rechecked = "Step limit reached.", False
    try:
        for step in range(1, max_steps + 1):
            res, content, record = call(messages, [RUN_BASH], step)
            uses = [b["toolUse"] for b in content if "toolUse" in b]
            if not uses:
                if not res.text.strip():  # an empty reply: answer from what the commands printed
                    stop_note = "Your last reply was empty."
                    break
                problem = None if check is None or rechecked else check(res.text)
                if problem is None:
                    run.final_text = res.text
                    return run
                rechecked, record["check"] = True, problem  # one chance to fix it, tools still on
                messages += [{"role": "assistant", "content": content},
                             {"role": "user", "content": [{"text": problem}]}]
                continue
            kept = []
            for b in content:
                if "toolUse" in b:
                    b = {"toolUse": {**b["toolUse"], "input": _tool_input(b["toolUse"].get("input"))}}
                kept.append(b)
            messages.append({"role": "assistant", "content": kept})
            results = []
            for b in kept:
                if "toolUse" not in b:
                    continue
                use = b["toolUse"]
                run.tool_calls += 1
                ex = sandbox.run(str(use["input"].get("command", "")))
                record["executions"].append(asdict(ex))
                output = json.dumps({"exit_code": ex.exit_code, "elapsed_s": round(ex.elapsed_s, 3),
                                     "timed_out": ex.timed_out, "truncated": ex.truncated,
                                     "stdout": ex.stdout, "stderr": ex.stderr}, ensure_ascii=False)
                results.append({"toolResult": {"toolUseId": use["toolUseId"],
                                               "content": [{"text": output}],
                                               "status": "error" if ex.exit_code else "success"}})
            messages.append({"role": "user", "content": results})

        # Step limit or empty reply: one last call, without tools, over everything the commands printed.
        evidence = [f"Original question: {question}", "", "Gathered execution outputs:"]
        for s in run.steps:
            for ex in s["executions"]:
                evidence.append(f"--- Step {s['step']} (exit={ex['exit_code']}) ---\n"
                                f"Code:\n{ex['command']}\nStdout:\n{ex['stdout']}\n"
                                + (f"Stderr:\n{ex['stderr']}\n" if ex["stderr"] else ""))
        evidence.append(f"{stop_note} Provide your final JSON answer now using ONLY verified "
                        "evidence above, or reply INSUFFICIENT_EVIDENCE.")
        res, _, record = call([{"role": "user", "content": [{"text": "\n".join(evidence)}]}], None,
                              max_steps + 1)
        record["forced_final"] = True
        run.final_text = res.text
    except BudgetExceeded:
        raise
    except Exception as e:
        run.error = f"{type(e).__name__}: {e}"
    return run
