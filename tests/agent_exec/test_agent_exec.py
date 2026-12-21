import json
import shutil
import subprocess

import pytest

from common.ledger import Ledger
from common.llm import LLM
from common.questions import Question
from agent_exec import sandbox, system
from agent_exec.agent import build_system_prompt
from agent_exec.sandbox import DockerSandbox, ExecResult

Q = Question(id="q1", question="Which database does Zeleneon use?", tier="l1", bucket="l1",
             split="dev")


class ScriptedBedrock:
    """Bedrock stand-in that replies with a fixed list of assistant messages, in order."""

    def __init__(self, replies, usage=None):
        self.replies, self.calls = list(replies), []
        self.usage = usage or {"inputTokens": 100, "outputTokens": 10}

    def converse(self, **kw):
        self.calls.append(json.loads(json.dumps(kw)))
        content = self.replies.pop(0)
        stop = "tool_use" if any("toolUse" in b for b in content) else "end_turn"
        return {"output": {"message": {"role": "assistant", "content": content}},
                "usage": self.usage, "stopReason": stop}


def tool(command, tid="t1", reasoning="look for it"):
    return [{"reasoningContent": {"reasoningText": {"text": reasoning}}},
            {"toolUse": {"toolUseId": tid, "name": "run_bash", "input": command}}]


def final(text):
    return [{"text": text}]


class FakeSandbox:
    def __init__(self, *args, **kw):
        self.commands = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def run(self, command):
        self.commands.append(command)
        return ExecResult(command, 0, "PostgreSQL\n", "", 0.1, False, False)


@pytest.fixture
def setup(cfg, mini_corpus, tmp_path, monkeypatch):
    guides = tmp_path / "guides"
    guides.mkdir()
    (guides / "corpus_guide.md").write_text("# The corpus\nThree collections.")
    cfg["paths"]["work_corpus"] = str(mini_corpus)
    cfg["agent_exec"]["guides"] = str(guides)
    cfg["agent_exec"]["max_steps"] = 2
    sandboxes = []
    monkeypatch.setattr(system, "DockerSandbox",
                        lambda *a, **kw: sandboxes.append(FakeSandbox()) or sandboxes[-1])
    return cfg, sandboxes


def test_system_prompt_maps_mounts_and_inlines_the_corpus_guide(mini_corpus, tmp_path):
    guides = tmp_path / "g"
    (guides / "incidents").mkdir(parents=True)
    (guides / "incidents" / "glossary.jsonl").write_text("{}\n")
    (guides / "corpus_guide.md").write_text("# Overview\nGuide text.")
    skill = tmp_path / "skill.md"
    skill.write_text("# Skill\nBe precise.")
    prompt = build_system_prompt(skill, mini_corpus, guides)
    assert prompt.startswith("# Skill\nBe precise.")
    assert "/corpus/knowledge_base/ -> kb_doc_a.md" in prompt
    assert "/guides/incidents/ -> glossary.jsonl" in prompt
    assert prompt.endswith("# Corpus Overview Guide\n\n# Overview\nGuide text.")


def test_answers_by_running_commands_and_keeps_its_reasoning(setup):
    cfg, sandboxes = setup
    fake = ScriptedBedrock([
        tool('{"command": "grep -ri zeleneon /corpus"}'),  # input as a JSON string, not an object
        final('{"answer": "PostgreSQL", "citations": ["knowledge_base/kb_doc_a.md#p1"]}'),
    ])
    rec = system.answer(Q, "E5", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert (rec.system, rec.rung, rec.answer, rec.abstained) == ("holyfield", "E5", "PostgreSQL", False)
    assert rec.citations == ["kb_doc_a#p1"]
    assert (rec.llm_calls, rec.tool_calls, rec.input_tokens, rec.output_tokens) == (2, 1, 200, 20)
    assert sandboxes[0].commands == ["grep -ri zeleneon /corpus"]
    echoed = fake.calls[1]["messages"][1]["content"]
    assert echoed[0] == {"reasoningContent": {"reasoningText": {"text": "look for it"}}}
    assert echoed[1]["toolUse"]["input"] == {"command": "grep -ri zeleneon /corpus"}
    result = fake.calls[1]["messages"][2]["content"][0]["toolResult"]
    assert result["toolUseId"] == "t1" and json.loads(result["content"][0]["text"])["stdout"] == "PostgreSQL\n"
    assert fake.calls[0]["toolConfig"]["tools"][0]["toolSpec"]["name"] == "run_bash"
    trace = json.loads(open(rec.trace_path).read())
    assert trace["steps"][0]["executions"][0]["command"] == "grep -ri zeleneon /corpus"


def test_step_cap_forces_a_final_answer_without_tools(setup):
    cfg, _ = setup
    fake = ScriptedBedrock([tool('{"command": "ls"}', "a"), tool('{"command": "ls /corpus"}', "b"),
                            final("INSUFFICIENT_EVIDENCE")])
    rec = system.answer(Q, "E1", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert rec.abstained and rec.llm_calls == 3 and rec.tool_calls == 2
    last = fake.calls[-1]
    assert "toolConfig" not in last and len(last["messages"]) == 1
    assert "ls /corpus" in last["messages"][0]["content"][0]["text"]


def test_an_empty_reply_gets_a_final_answer_from_the_gathered_output(setup):
    cfg, _ = setup
    fake = ScriptedBedrock([tool('{"command": "grep -ri zeleneon /corpus"}'), final(""),
                            final('{"answer": "PostgreSQL", "citations": ["kb_doc_a#p1"]}')])
    rec = system.answer(Q, "E5", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert rec.answer == "PostgreSQL" and rec.llm_calls == 3
    last = fake.calls[-1]["messages"][0]["content"][0]["text"]
    assert "toolConfig" not in fake.calls[-1] and "Your last reply was empty." in last
    assert "grep -ri zeleneon /corpus" in last


def test_a_citation_outside_the_corpus_is_sent_back_once(setup):
    cfg, _ = setup
    fake = ScriptedBedrock([
        final('{"answer": "PostgreSQL", "citations": ["kb_doc_a#p7", "kb_doc_zz#p0", "kb_doc_a", "kb_doc_a#p1"]}'),
        final('{"answer": "PostgreSQL", "citations": ["kb_doc_a#p9"]}'),
    ])
    rec = system.answer(Q, "E5", cfg, LLM(cfg, client=fake), Ledger(cfg))
    problem = fake.calls[1]["messages"][-1]["content"][0]["text"]
    assert "kb_doc_a#p7 (kb_doc_a has paragraphs p0..p2" in problem
    assert "kb_doc_zz#p0 (no document 'kb_doc_zz'" in problem and "kb_doc_a#p1" not in problem
    assert "; kb_doc_a (kb_doc_a has paragraphs" in problem
    assert fake.calls[1]["toolConfig"]["tools"][0]["toolSpec"]["name"] == "run_bash"
    assert rec.citations == ["kb_doc_a#p9"] and rec.llm_calls == 2  # one retry, then accepted


def test_valid_citations_and_abstentions_are_accepted_without_a_retry(setup):
    cfg, _ = setup
    for reply in ('{"answer": "PostgreSQL", "citations": ["knowledge_base/kb_doc_a.md#p1"]}',
                  "INSUFFICIENT_EVIDENCE"):
        fake = ScriptedBedrock([final(reply)])
        assert system.answer(Q, "E5", cfg, LLM(cfg, client=fake), Ledger(cfg)).llm_calls == 1


def test_trace_records_the_skill_hash(setup):
    cfg, _ = setup
    rec = system.answer(Q, "E5", cfg, LLM(cfg, client=ScriptedBedrock([final("INSUFFICIENT_EVIDENCE")])),
                        Ledger(cfg))
    import hashlib
    expected = hashlib.sha256((system.SKILLS / "E5.md").read_bytes()).hexdigest()
    assert json.loads(open(rec.trace_path).read())["skill_sha256"] == expected


def test_unknown_rung_is_refused(setup):
    cfg, _ = setup
    with pytest.raises(ValueError):
        system.build(cfg, "E99", Ledger(cfg))


@pytest.mark.skipif(shutil.which("docker") is None
                    or subprocess.run(["docker", "info"], capture_output=True).returncode != 0,
                    reason="needs a running Docker engine")
def test_sandbox_isolates_the_corpus(tmp_path):
    corpus, guides = tmp_path / "corpus", tmp_path / "guides"
    corpus.mkdir()
    guides.mkdir()
    (corpus / "sample.md").write_text("Paragraph zero.\n\nParagraph one.")
    (guides / "guide.md").write_text("Guide content.")
    with DockerSandbox(corpus, guides, timeout_s=5, max_output_chars=1000) as sb:
        work = sb._work_dir
        res = sb.run("""python3 - <<'PY'
import os, pathlib, socket
assert os.getuid() == 65534
assert pathlib.Path('/corpus/sample.md').read_text().startswith('Paragraph zero')
for target in ('/corpus/x', '/guides/x', '/x'):
    try:
        pathlib.Path(target).write_text('x'); raise AssertionError(target)
    except OSError:
        pass
assert not any(k.startswith('AWS_') for k in os.environ)
try:
    socket.create_connection(('1.1.1.1', 80), timeout=1); print('NET_OPEN')
except OSError:
    print('NET_BLOCKED')
pathlib.Path('/work/state.txt').write_text('kept')
PY""")
        assert res.exit_code == 0, res.stderr
        assert "NET_BLOCKED" in res.stdout
        assert sb.run("cat /work/state.txt").stdout == "kept"
        assert sb.run("python3 -c \"print('A' * 5000)\"").truncated
        slow = sb.run("sleep 10")
        assert slow.timed_out and slow.exit_code == 124
    assert not work.exists()


@pytest.mark.skipif(shutil.which("docker") is None
                    or subprocess.run(["docker", "info"], capture_output=True).returncode != 0,
                    reason="needs a running Docker engine")
def test_output_that_is_not_valid_utf8_is_kept_not_fatal(tmp_path):
    # head -c can cut a multi-byte character in half; that must not crash the question
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    with DockerSandbox(corpus, None, timeout_s=5, max_output_chars=1000) as sb:
        res = sb.run(r"printf 'caf\xc3 ok'; printf 'err\xe2' >&2")
    assert res.exit_code == 0
    assert res.stdout == "caf\ufffd ok" and res.stderr == "err\ufffd"


def test_a_cleanup_that_hangs_after_a_timeout_does_not_lose_the_question(tmp_path, monkeypatch):
    # wix-e-059: the command timed out, then `docker rm -f` timed out too and crashed the question
    def hung(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
    monkeypatch.setattr(sandbox, "ensure_image", lambda image: "sha256:test")
    monkeypatch.setattr(sandbox.subprocess, "run", hung)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    with DockerSandbox(corpus, None, timeout_s=5) as sb:
        res = sb.run("sleep 10")
    assert res.timed_out and res.exit_code == 124 and "[TIMEOUT after 5s]" in res.stderr


def test_folder_map_counts_nested_domain_subdomain_files(tmp_path):
    from agent_exec.agent import _dir_summary
    for sub, n in (("wix_stores", 7), ("wix_payments", 6)):
        (tmp_path / "commerce" / sub).mkdir(parents=True)
        for i in range(n):
            (tmp_path / "commerce" / sub / f"d{i}.md").write_text("x")
    assert "/corpus/commerce/ -> 13 files" in _dir_summary(tmp_path, "corpus")


def test_records_carry_cached_input_tokens_separately(setup):
    cfg, _ = setup
    fake = ScriptedBedrock([tool('{"command": "ls /corpus"}'),
                            final('{"answer": "PostgreSQL", "citations": ["knowledge_base/kb_doc_a.md#p1"]}')],
                           usage={"inputTokens": 100, "cacheReadInputTokens": 900, "cacheWriteInputTokens": 50,
                                  "outputTokens": 10})
    rec = system.answer(Q, "E5", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert (rec.input_tokens, rec.cache_read_tokens, rec.cache_write_tokens) == (2100, 1800, 100)


def test_e6_is_e5_plus_reading_whole_articles(setup):
    cfg, _ = setup
    e5 = (system.SKILLS / "E5.md").read_text()
    e6 = (system.SKILLS / "E6.md").read_text()
    assert e6.startswith(e5.split("## Operating Principles")[0]) and "print each of them in full" in e6
    fake = ScriptedBedrock([final('{"answer": "PostgreSQL", "citations": ["knowledge_base/kb_doc_a.md#p1"]}')])
    rec = system.answer(Q, "E6", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert rec.rung == "E6" and "print each of them in full" in fake.calls[0]["system"][0]["text"]


def test_tool_input_is_echoed_as_exactly_one_command_string():
    from agent_exec.agent import _tool_input
    assert _tool_input({"command": "ls", "timeout": None, "extra": [1]}) == {"command": "ls"}
    assert _tool_input('{"command": "ls /corpus"}') == {"command": "ls /corpus"}
    assert _tool_input({"command": ["bash", "-lc", "ls"]}) == {"command": '["bash", "-lc", "ls"]'}
    assert _tool_input("ls -la") == {"command": "ls -la"}
    assert _tool_input(None) == {"command": ""}


class RejectsToolEcho(ScriptedBedrock):
    """Bedrock stand-in that rejects the first request echoing a tool call, as seen on WixQA."""

    def __init__(self, replies):
        super().__init__(replies)
        self.rejected = False

    def converse(self, **kw):
        echoes = any("toolUse" in b for m in kw["messages"] for b in m["content"])
        if echoes and not self.rejected:
            self.rejected = True
            self.calls.append(json.loads(json.dumps(kw)))
            raise type("ValidationException", (Exception,), {})(
                "The format of the value at messages.1.content.0.toolUse.input is invalid.")
        return super().converse(**kw)


def test_a_rejected_tool_echo_is_resent_as_plain_text_once(setup):
    cfg, _ = setup
    fake = RejectsToolEcho([
        tool('{"command": "grep -ri zeleneon /corpus"}'),
        final('{"answer": "PostgreSQL", "citations": ["knowledge_base/kb_doc_a.md#p1"]}'),
    ])
    rec = system.answer(Q, "E5", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert rec.error is None and rec.answer == "PostgreSQL"
    retried = fake.calls[-1]["messages"]
    assert not any("toolUse" in b or "toolResult" in b for m in retried for b in m["content"])
    assert any("grep -ri zeleneon /corpus" in b.get("text", "") for m in retried for b in m["content"])
    assert any("PostgreSQL" in b.get("text", "") for m in retried for b in m["content"])
    trace = json.load(open(rec.trace_path))
    assert "toolUse.input" in trace["steps"][-1]["tool_echo_fallback"]


def test_e8_is_e7_plus_the_true_output_cap(setup):
    cfg, _ = setup
    e7 = (system.SKILLS / "E7.md").read_text()
    e8 = (system.SKILLS / "E8.md").read_text()
    cap = cfg["agent_exec"]["sandbox"]["max_output_chars"]
    fact = (f"Each command's output is capped at {cap:,} characters; anything longer is cut from "
            "the middle and marked `[TRUNCATED]`.")
    assert fact in e8 and e8.replace(fact + " ", "") == e7  # one sentence added, nothing else
    fake = ScriptedBedrock([final('{"answer": "PostgreSQL", "citations": ["knowledge_base/kb_doc_a.md#p1"]}')])
    rec = system.answer(Q, "E8", cfg, LLM(cfg, client=fake), Ledger(cfg))
    prompt = fake.calls[0]["system"][0]["text"]
    assert rec.rung == "E8" and fact in prompt and "# Field Notes\n" not in prompt


def test_e9_is_e7_answering_as_the_expert_without_the_print_less_line(setup):
    cfg, _ = setup
    e7 = (system.SKILLS / "E7.md").read_text()
    e9 = (system.SKILLS / "E9.md").read_text()
    kept = "Every part of your answer must rest on text you have actually seen in `/corpus`."
    dropped = "Print what you need to read, and leave out what you will not use."
    expert = "You are the expert. Answer comprehensively enough to avoid follow ups."
    assert e9 == e7.replace(dropped, expert)  # one sentence swapped, nothing else
    assert kept in e9 and dropped not in e9
    fake = ScriptedBedrock([final('{"answer": "PostgreSQL", "citations": ["knowledge_base/kb_doc_a.md#p1"]}')])
    rec = system.answer(Q, "E9", cfg, LLM(cfg, client=fake), Ledger(cfg))
    prompt = fake.calls[0]["system"][0]["text"]
    assert rec.rung == "E9" and expert in prompt and "# Field Notes\n" not in prompt


def test_e9_is_frozen():
    # E9 is the final skill for the TysonvHolyfield comparison: results are reported against
    # exactly this text. A new idea gets a new rung, never an edit here.
    import hashlib
    e9 = (system.SKILLS / "E9.md").read_bytes()
    assert hashlib.sha256(e9).hexdigest() == "4eeaa893162d3fe64872b4608c5d9e2c86c8941a8207b26e9255366502db7d75"
