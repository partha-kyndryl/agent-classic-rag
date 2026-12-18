"""The operating model around the agent: domain partitions with role-based mounts, a verified FAQ
cache in front of it, and a normaliser that turns office files into markdown on arrival."""
import shutil
import subprocess
import zipfile

import pytest

from common.ledger import Ledger
from common.llm import LLM
from common.questions import Question
from agent_exec import system
from agent_exec.agent import build_system_prompt
from agent_exec.faq import FAQStore
from agent_exec.mesh import authorized_mounts
from agent_exec.normalize import normalize_folder
from agent_exec.sandbox import DockerSandbox

from .test_agent_exec import FakeSandbox, ScriptedBedrock, final

HAS_DOCKER = shutil.which("docker") is not None and \
    subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def test_faq_serves_only_exact_verified_answers_and_expires_on_edit(tmp_path):
    doc = tmp_path / "corpus" / "hr" / "pto_policy.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("Employees may roll over up to 10 PTO days per year.\n")
    store = FAQStore(tmp_path / "faq.jsonl", corpus_roots=[tmp_path / "corpus"])
    store.verify_and_save("What is the PTO rollover limit?", "10 days per year", ["pto_policy#p0"],
                          verified_by="hr_owner")
    assert store.lookup_exact("what is the PTO rollover limit")["answer"] == "10 days per year"
    assert store.lookup_exact("Who approves PTO rollover requests?") is None
    assert len(store.find_hints("How many PTO rollover days are allowed?")) == 1
    doc.write_text("Employees may roll over up to 15 PTO days per year (updated 2027).\n")
    assert store.lookup_exact("What is the PTO rollover limit?") is None
    assert store.find_hints("What is the PTO rollover limit?") == []


def test_faq_refuses_an_answer_without_a_citable_source(tmp_path):
    (tmp_path / "corpus").mkdir()
    store = FAQStore(tmp_path / "faq.jsonl", corpus_roots=[tmp_path / "corpus"])
    with pytest.raises(ValueError):
        store.verify_and_save("Q?", "A", [])
    with pytest.raises(FileNotFoundError):
        store.verify_and_save("Q?", "A", ["missing_doc#p0"])


def test_a_verified_faq_answer_skips_the_model(cfg, mini_corpus, tmp_path, monkeypatch):
    store = FAQStore(tmp_path / "faq.jsonl", corpus_roots=[mini_corpus])
    store.verify_and_save("Which database does Zeleneon use?", "PostgreSQL", ["kb_doc_a#p1"])
    monkeypatch.setattr(system, "DockerSandbox", FakeSandbox)
    out = system.investigate("Which database does Zeleneon use?", skill="E5", corpus=mini_corpus,
                             guides=None, llm=None, model="m", acfg=cfg["agent_exec"],
                             purpose="faq", faq=store)
    assert out.faq_hit and out.answer == "PostgreSQL" and out.citations == ["kb_doc_a#p1"]
    assert out.run.llm_calls == 0 and out.run.cost_usd == 0


def test_a_cached_answer_reaches_only_roles_that_can_read_its_sources(cfg, tmp_path, monkeypatch):
    domains = {}
    for name, doc, text in (("hr_comp", "salary_bands", "## Bands\n\nL5 tops out at 180k."),
                            ("it_ops", "vpn_guide", "## VPN\n\nUse the corp profile.")):
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{doc}.md").write_text(text)
        domains[name] = tmp_path / name
    store = FAQStore(tmp_path / "faq.jsonl", corpus_roots=list(domains.values()))
    store.verify_and_save("What is the L5 salary cap?", "180k", ["salary_bands#p1"], verified_by="hr")
    policy = {"hr_partner": ["hr_comp", "it_ops"], "it_engineer": ["it_ops"]}
    monkeypatch.setattr(system, "DockerSandbox", FakeSandbox)

    def ask(role):
        llm = LLM(cfg, client=ScriptedBedrock([final("INSUFFICIENT_EVIDENCE")]))
        return system.investigate("What is the L5 salary cap?", skill="E5",
                                  corpus=authorized_mounts(role, policy, domains), guides=None,
                                  llm=llm, model=cfg["models"]["answer"], acfg=cfg["agent_exec"],
                                  purpose="faq-role", faq=store)
    assert ask("hr_partner").faq_hit
    blocked = ask("it_engineer")
    assert not blocked.faq_hit and blocked.answer != "180k" and blocked.abstained
    assert store.find_hints("L5 salary cap?", visible=[domains["it_ops"]]) == []


def test_no_guides_rung_mounts_no_guides(cfg, mini_corpus, monkeypatch):
    seen = {}

    class Recording(FakeSandbox):
        def __init__(self, corpus, guides, **kw):
            super().__init__()
            seen["guides"] = guides

    cfg["paths"]["work_corpus"] = str(mini_corpus)
    monkeypatch.setattr(system, "DockerSandbox", Recording)
    fake = ScriptedBedrock([final("INSUFFICIENT_EVIDENCE")])
    q = Question(id="q1", question="Q?", tier="l1", bucket="l1", split="dev")
    rec = system.answer(q, "E5-noguides", cfg, LLM(cfg, client=fake), Ledger(cfg))
    assert rec.rung == "E5-noguides" and seen["guides"] is None
    assert "(no `/guides` mounted)" in fake.calls[0]["system"][0]["text"]


def test_prompt_for_partitioned_domains_lists_them_and_inlines_the_registry(tmp_path):
    domains = {}
    for name in ("payroll_ops", "security_iam"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.md").write_text("x")
        domains[name] = tmp_path / name
    guides = tmp_path / "guides"
    guides.mkdir()
    (guides / "registry.md").write_text("# Registry\n| payroll_ops | Payroll |")
    skill = tmp_path / "skill.md"
    skill.write_text("Skill.")
    prompt = build_system_prompt(skill, domains, guides)
    assert "/corpus/payroll_ops/ -> 1 files" in prompt and "/corpus/security_iam/ -> 1 files" in prompt
    assert prompt.endswith("# Sub-Domain Registry\n\n# Registry\n| payroll_ops | Payroll |")


def test_roles_see_only_their_domains(tmp_path):
    hr, it = tmp_path / "hr_comp", tmp_path / "it_ops"
    hr.mkdir()
    it.mkdir()
    policy = {"it_engineer": ["it_ops"], "hr_admin": ["hr_comp", "it_ops", "legal"]}
    domains = {"hr_comp": hr, "it_ops": it}
    assert authorized_mounts("it_engineer", policy, domains) == {"it_ops": it}
    assert authorized_mounts("hr_admin", policy, domains) == domains  # unknown domain dropped
    assert authorized_mounts("intern", policy, domains) == {}


@pytest.mark.skipif(not HAS_DOCKER, reason="needs a running Docker engine")
def test_docker_hides_domains_a_role_may_not_see(tmp_path):
    hr, it = tmp_path / "hr_comp", tmp_path / "it_ops"
    hr.mkdir()
    it.mkdir()
    (hr / "exec_pay.md").write_text("CEO bonus = $999,999\n")
    (it / "runbook.md").write_text("Restart nginx via systemctl.\n")
    mounts = authorized_mounts("it_engineer", {"it_engineer": ["it_ops"]}, {"hr_comp": hr, "it_ops": it})
    with DockerSandbox(mounts, None, timeout_s=15) as sb:
        res = sb.run("ls /corpus && test ! -e /corpus/hr_comp && cat /corpus/it_ops/runbook.md")
    assert res.exit_code == 0, res.stderr
    assert "hr_comp" not in res.stdout and "Restart nginx" in res.stdout


def test_office_files_become_markdown(tmp_path):
    src = tmp_path / "raw"
    src.mkdir()
    with zipfile.ZipFile(src / "memo.docx", "w") as zf:
        zf.writestr("word/document.xml",
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    "<w:body><w:p><w:r><w:t>Vendor Cobalt SLA penalty is 5% per hour.</w:t></w:r></w:p>"
                    "</w:body></w:document>")
    with zipfile.ZipFile(src / "rates.xlsx", "w") as zf:
        zf.writestr("xl/sharedStrings.xml",
                    '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    "<si><t>Vendor</t></si><si><t>Tier</t></si><si><t>Cobalt</t></si><si><t>Gold</t></si></sst>")
        zf.writestr("xl/worksheets/sheet1.xml",
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                    '<row><c t="s"><v>0</v></c><c t="s"><v>1</v></c></row>'
                    '<row><c t="s"><v>2</v></c><c t="s"><v>3</v></c></row></sheetData></worksheet>')
    with zipfile.ZipFile(src / "deck.pptx", "w") as zf:
        zf.writestr("ppt/slides/slide1.xml",
                    '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                    "<a:t>Q4 Offboarding Policy</a:t><a:t>Separation package = 4 weeks.</a:t></p:sld>")
    (src / "contacts.csv").write_text("Team,Owner\nPayroll,Nina Patel\n")
    (src / "notice.pdf").write_bytes(b"%PDF-1.4\n1 0 obj <<>> stream\nBT (Audit window closes June 30) Tj ET\nendstream\n")
    (src / "skip.bin").write_bytes(b"\x00")
    out = tmp_path / "md"
    assert len(normalize_folder(src, out)) == 5
    assert "Vendor Cobalt SLA penalty is 5% per hour." in (out / "memo.md").read_text()
    assert "| Cobalt | Gold |" in (out / "rates.md").read_text()
    assert "Separation package = 4 weeks." in (out / "deck.md").read_text()
    assert "| Payroll | Nina Patel |" in (out / "contacts.md").read_text()
    assert "Audit window closes June 30" in (out / "notice.md").read_text()


def test_registry_describes_entlore_collections_without_naming_answers(mini_corpus, tmp_path):
    from agent_exec.datamesh import build_datamesh_20
    build_datamesh_20(tmp_path / "mesh", mini_corpus, docs_per_synthetic_domain=1)
    registry = (tmp_path / "mesh" / "guides" / "registry.md").read_text()
    for answer in ("Aurfell", "DALIANTIS", "Cororia", "Antares", "Rigel", "KELH"):
        assert answer not in registry


def test_mesh_rung_answers_over_the_twenty_domain_corpus(cfg, mini_corpus, tmp_path, monkeypatch):
    seen = {}

    class Recording(FakeSandbox):
        def __init__(self, corpus, guides, **kw):
            super().__init__()
            seen["corpus"], seen["guides"] = corpus, guides

    mounts = {"knowledge_base": mini_corpus / "knowledge_base", "payroll_ops": tmp_path}
    monkeypatch.setattr(system, "mesh_corpus", lambda cfg: (mounts, tmp_path))
    monkeypatch.setattr(system, "DockerSandbox", Recording)
    cfg["paths"]["work_corpus"] = str(mini_corpus)
    q = Question(id="q1", question="Q?", tier="l1", bucket="l1", split="test")
    rec = system.answer(q, "E5-mesh", cfg, LLM(cfg, client=ScriptedBedrock([final("INSUFFICIENT_EVIDENCE")])),
                        Ledger(cfg))
    assert rec.rung == "E5-mesh" and seen == {"corpus": mounts, "guides": tmp_path}
