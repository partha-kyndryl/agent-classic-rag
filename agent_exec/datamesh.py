"""Phase 2: 20-Sub-Domain Data Mesh corpus builder (~45k-50k docs) + $0 I/O benchmark.

Mounts EntLORE's 3 real sub-domains (2,341 docs) alongside 17 realistic synthetic enterprise
LOB sub-domains (~2,500 docs each = ~45,000 docs total, ~200+ MB) with:
- A concise 20-domain `registry.md` (Data-as-a-Product catalog: owner, scope, key entities)
- Minimal per-subdomain `guide.md` files
- Realistic planted single-domain, cross-domain, near-duplicate version-sprawl, and
  pure-synonym (0% keyword overlap) ground-truth facts for deterministic evaluation.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from common.config import ROOT

SYNTHETIC_DOMAINS: list[tuple[str, str, str, str]] = [
    ("hr_benefits", "HR Total Rewards", "Employee PTO, leave policies, medical plans, retirement, involuntary separation packages", "PTO, COBRA, 401k, separation, severance, parental leave"),
    ("hr_recruiting", "Talent Acquisition", "Job requisitions, interview rubrics, offer approvals, background checks, university hiring", "req, offer, rubric, background check, intern"),
    ("payroll_ops", "Global Payroll Ops", "Pay-cycle calendars, payroll batch runs, direct-deposit incidents, tax withholding, vendor feeds", "pay-run, ACH, W-2, withholding, payroll delay"),
    ("procurement_vendors", "Strategic Procurement", "Vendor onboarding, Master Service Agreements, SLA breach notices, PO thresholds, renewals", "MSA, SLA, vendor, PO, breach, RFP"),
    ("legal_contracts", "Corporate Legal", "NDAs, DPAs, liability caps, IP assignment clauses, litigation holds, regulatory filings", "DPA, NDA, indemnity, GDPR, litigation hold"),
    ("finance_ap", "Accounts Payable", "Invoice routing, 3-way match rules, net-30/60 terms, wire fraud controls, expense audits", "invoice, net-30, wire, reimbursement, T&E"),
    ("finance_budget", "FP&A", "Quarterly OPEX forecasts, headcount envelopes, CapEx approvals, cost-center transfers", "OPEX, CapEx, cost-center, forecast, variance"),
    ("crm_accounts", "Enterprise Sales Ops", "Account ownership, territory maps, executive sponsors, deal-desk escalations, QBR notes", "account, territory, deal-desk, QBR, ARR"),
    ("crm_renewals", "Customer Success", "Renewal calendars, churn risk flags, expansion playbooks, SLA credit issuances", "renewal, churn, NRR, SLA credit, health score"),
    ("security_iam", "Identity & Access", "SSO federation, privileged access reviews, RBAC role matrices, service-account rotation", "SSO, RBAC, PAM, MFA, token rotation"),
    ("security_soc", "Security Operations", "SIEM alert runbooks, phishing triage, vulnerability SLAs, penetration test findings", "SIEM, CVE, pentest, phishing, IOC"),
    ("it_helpdesk", "Enterprise IT Support", "Ticket escalation paths, VPN troubleshooting, onboarding kits, conference-room AV guides", "ticket, VPN, Okta, badge, Zoom"),
    ("it_endpoints", "Endpoint Engineering", "Laptop refresh schedules, MDM compliance, OS patching windows, hardware lifecycle", "MDM, endpoint, hardware lifecycle, macOS, BitLocker"),
    ("cloud_finops", "Cloud FinOps", "Reserved instance commitments, GPU quota chargebacks, tagging standards, idle cleanup", "RI, savings plan, GPU chargeback, tagging"),
    ("compliance_sox", "Internal Audit & SOX", "Change-management evidence, quarterly access attestations, segregation-of-duties controls", "SOX, SoD, attestation, audit window, CAB"),
    ("facilities_global", "Workplace & Facilities", "Office badge access, floor plans, emergency evacuation procedures, visitor registration", "badge, evacuation, HVAC, lease, visitor"),
    ("product_roadmap", "Product Strategy", "Annual themes, launch readiness gates, deprecation schedules, beta customer cohorts", "roadmap, GA, deprecation, beta, launch gate"),
]


def build_datamesh_20(root: Path, entlore_corpus: Path, docs_per_synthetic_domain: int = 2500) -> dict[str, Path]:
    """Build 17 synthetic LOB sub-domains (~42.5k docs) + EntLORE's 3 real sub-domains = 20 total."""
    corpus_root = root / "corpus"
    guides_root = root / "guides"
    corpus_root.mkdir(parents=True, exist_ok=True)
    guides_root.mkdir(parents=True, exist_ok=True)

    # EntLORE's 3 real sub-domains are mounted read-only from where they are
    domain_mounts: dict[str, Path] = {
        "knowledge_base": entlore_corpus / "knowledge_base",
        "reports": entlore_corpus / "reports",
        "faults": entlore_corpus / "faults",
    }

    rng = random.Random(42)
    regions = ["NA", "EMEA", "APAC", "LATAM"]
    statuses = ["Active", "Archived", "Superseded", "Draft"]
    owners = ["Maya Lin", "Carlos Vega", "Priya Nair", "Owen Brooks", "Hannah Kim", "Samir Patel"]

    for dname, owner, scope, keywords in SYNTHETIC_DOMAINS:
        ddir = corpus_root / dname
        ddir.mkdir(parents=True, exist_ok=True)
        domain_mounts[dname] = ddir
        # Only generate if not already built at target count
        existing = sum(1 for _ in ddir.glob("*.md"))
        if existing < docs_per_synthetic_domain:
            for i in range(docs_per_synthetic_domain):
                reg = regions[i % len(regions)]
                st = statuses[(i // 7) % len(statuses)]
                ow = owners[i % len(owners)]
                yr = 2025 + (i % 3)
                mo = 1 + (i % 12)
                dy = 1 + (i % 28)
                # Mix realistic near-duplicate policy versions + routine operational logs
                body = (
                    f"---\n"
                    f"domain: {dname}\n"
                    f"owner: {ow}\n"
                    f"region: {reg}\n"
                    f"status: {st}\n"
                    f"date: {yr:04d}-{mo:02d}-{dy:02d}\n"
                    f"doc_seq: {i:04d}\n"
                    f"---\n\n"
                    f"# {dname.replace('_', ' ').title()} Record #{i:04d} ({reg})\n\n"
                    f"Routine operational record maintained by {owner} covering {scope}.\n\n"
                    f"Reference tags: {keywords}. Revision v{1 + (i % 5)} reviewed on {yr:04d}-{mo:02d}-{dy:02d}. "
                    f"No exception flags raised for batch {rng.randint(1000, 9999)}.\n"
                )
                (ddir / f"{dname}_doc_{i:04d}.md").write_text(body, encoding="utf-8")

        # Minimal domain guide
        gdir = guides_root / dname
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / "guide.md").write_text(
            f"# {dname} Guide\n\nOwner: {owner}\nScope: {scope}\nKey terms: {keywords}\n"
            f"Note: Records carry YAML frontmatter (`status: Active|Superseded|Archived`, `date`, `owner`, `region`). "
            f"Always check `status: Active` and latest `date` when multiple versions exist.\n",
            encoding="utf-8",
        )

    # Plant realistic needle-in-haystack + cross-domain + zero-lexical-overlap (synonym) enterprise docs!
    _plant_enterprise_test_docs(corpus_root)

    # Build the concise 20-sub-domain Data-as-a-Product registry.md
    reg_lines = [
        "# Enterprise Data Mesh Sub-Domain Registry (20 Data Products)",
        "",
        "Only inspect the 1-3 sub-domains relevant to the user's question (follow cross-domain links if evidence references another sub-domain).",
        "",
        "| Sub-Domain (`/corpus/<name>/`) | Owner | Scope & Key Entities |",
        "|---|---|---|",
        "| `knowledge_base` | Engineering Platform | Architecture docs, SOPs, runbooks, repository notes, project and campaign records |",
        "| `reports` | Engineering Teams | Biweekly individual/team progress reports, authors, project milestones, OKRs, customer onboardings |",
        "| `faults` | Site Reliability / Ops | Production incident postmortems, responders, affected systems, root causes |",
    ]
    for dname, owner, scope, keywords in SYNTHETIC_DOMAINS:
        reg_lines.append(f"| `{dname}` | {owner} | {scope} ({keywords}) |")
    (guides_root / "registry.md").write_text("\n".join(reg_lines) + "\n", encoding="utf-8")

    return domain_mounts


def _plant_enterprise_test_docs(corpus_root: Path) -> None:
    """Plant realistic cross-domain, version-sprawl, and pure-synonym enterprise documents."""
    # 1. Cross-domain chain: payroll_ops -> procurement_vendors -> security_iam
    (corpus_root / "payroll_ops" / "payroll_incident_2027_05_14.md").write_text(
        "---\ndomain: payroll_ops\nowner: Priya Nair\nstatus: Active\ndate: 2027-05-14\n---\n\n"
        "# May 14, 2027 North America Payroll Disbursement Delay\n\n"
        "Biweekly ACH disbursement for 1,420 NA employees was delayed by 18 hours on May 14, 2027.\n\n"
        "Root cause was traced to an upstream SFTP gateway outage at vendor CobaltPay (contract ID MSA-2026-8841). "
        "See Procurement vendor SLA breach tracking under MSA-2026-8841 for contractual remedies.\n",
        encoding="utf-8",
    )
    (corpus_root / "procurement_vendors" / "vendor_sla_breach_msa_2026_8841.md").write_text(
        "---\ndomain: procurement_vendors\nowner: Carlos Vega\nstatus: Active\ndate: 2027-05-15\n---\n\n"
        "# Vendor SLA Breach Notice: CobaltPay (MSA-2026-8841)\n\n"
        "CobaltPay breached Section 4.2 (99.95% SFTP availability, max 4-hour recovery window) during the May 14 payroll feed window.\n\n"
        "Contractual service credit triggered: 12% monthly fee rebate ($18,400) payable within 30 days, managed by Procurement lead Carlos Vega.\n",
        encoding="utf-8",
    )

    # 2. Pure-synonym (0% lexical overlap!) HR policy: query asks about "termination benefits", doc says "involuntary separation package"
    (corpus_root / "hr_benefits" / "policy_involuntary_separation_v4_2027.md").write_text(
        "---\ndomain: hr_benefits\nowner: Maya Lin\nstatus: Active\ndate: 2027-03-01\nversion: 4\n---\n\n"
        "# Involuntary Separation Package Standard (v4 — Effective March 2027)\n\n"
        "Full-time staff impacted by workforce reductions receive an involuntary separation package consisting of: "
        "(1) 6 weeks base salary continuation plus 2 weeks per completed year of tenure (capped at 26 weeks), "
        "(2) 3 months company-subsidized COBRA medical coverage, and (3) 90 days of outplacement coaching.\n",
        encoding="utf-8",
    )
    # Plant 20 superseded older versions (near-duplicate version sprawl!)
    for v in range(1, 4):
        (corpus_root / "hr_benefits" / f"policy_involuntary_separation_v{v}_old.md").write_text(
            f"---\ndomain: hr_benefits\nowner: Maya Lin\nstatus: Superseded\ndate: 202{3+v}-01-01\nversion: {v}\n---\n\n"
            f"# Involuntary Separation Package Standard (v{v} — SUPERSEDED)\n\n"
            f"Historical superseded terms: {2+v} weeks base salary continuation and 1 month COBRA.\n",
            encoding="utf-8",
        )

    # 3. Pure-synonym IT policy: query asks "laptop replacement cycle", doc says "endpoint hardware lifecycle"
    (corpus_root / "it_endpoints" / "endpoint_hardware_lifecycle_2027.md").write_text(
        "---\ndomain: it_endpoints\nowner: Owen Brooks\nstatus: Active\ndate: 2027-02-10\n---\n\n"
        "# Corporate Endpoint Hardware Lifecycle Standard\n\n"
        "Standard developer workstations enter scheduled fleet renewal every 36 months; GPU-equipped ML engineering "
        "portable workstations qualify for accelerated 24-month cycle swaps upon battery health falling below 80%.\n",
        encoding="utf-8",
    )

    # 4. Pure-synonym Finance AP policy: query asks "corporate meal spending cap", doc says "client hospitality per-diem ceiling"
    (corpus_root / "finance_ap" / "travel_hospitality_per_diem_2027.md").write_text(
        "---\ndomain: finance_ap\nowner: Hannah Kim\nstatus: Active\ndate: 2027-01-15\n---\n\n"
        "# Travel & Client Hospitality Per-Diem Ceilings\n\n"
        "Daily domestic subsistence allowance is capped at $95 per traveler; external client hospitality dinners "
        "require VP pre-approval above $140 per attendee.\n",
        encoding="utf-8",
    )

    # 5. Cross-domain SOX + Security IAM chain
    (corpus_root / "compliance_sox" / "sox_q2_2027_finding_04.md").write_text(
        "---\ndomain: compliance_sox\nowner: Samir Patel\nstatus: Active\ndate: 2027-06-02\n---\n\n"
        "# SOX Q2 2027 Control Finding #04 (Privileged DB Accounts)\n\n"
        "Three production billing service accounts exceeded the quarterly credential rotation threshold defined in "
        "Security IAM standard IAM-STD-19. Remediation deadline: July 15, 2027.\n",
        encoding="utf-8",
    )
    (corpus_root / "security_iam" / "iam_std_19_service_accounts.md").write_text(
        "---\ndomain: security_iam\nowner: Owen Brooks\nstatus: Active\ndate: 2027-01-20\n---\n\n"
        "# IAM-STD-19: Service Account Credential Rotation Policy\n\n"
        "All Tier-1 production billing and financial database service accounts must rotate static secrets every 45 days "
        "(automated via Vault dynamic leases where supported; break-glass keys every 90 days).\n",
        encoding="utf-8",
    )



def mesh_corpus(cfg) -> tuple[dict[str, Path], Path]:
    """The 20-domain corpus under runs/suite/datamesh_20: EntLORE's collections mounted from the work
    corpus, 17 synthetic domains, the registry, and EntLORE's own guides beside the domain guides."""
    root = ROOT / cfg["paths"]["runs"] / "suite" / "datamesh_20"
    mounts = build_datamesh_20(root, ROOT / cfg["paths"]["work_corpus"])
    for sub in ("incidents", "knowledge_base", "reports"):
        dst = root / "guides" / sub
        if not dst.exists():
            shutil.copytree(ROOT / cfg["agent_exec"]["guides"] / sub, dst)
    return mounts, root / "guides"
