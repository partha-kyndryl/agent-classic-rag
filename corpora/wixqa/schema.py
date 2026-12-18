"""The WixQA contract: corpus layout, document format, question and gold-packet records, and the
day-2 manifest. Ingest, taxonomy and facts produce these; the runner, scorer and day-2 runner read them.

Layout: data/wixqa/corpus/<domain>/<subdomain>/<slug>.md holds the day-1 corpus (stable +
day2_delete partitions); data/wixqa/day2/<same layout> holds the day2_add documents;
data/wixqa/day2_manifest.json lists day 2's changes, relative to the corpus root.
Doc id = file stem = the article's URL slug.
"""
import json
import re
from pathlib import Path

# Domain -> scope. The taxonomy maps every article to one domain and a product subdomain.
DOMAINS = {
    "site_building": "Editors and site design: Wix Editor, Studio Editor, Editor X, ADI, Wix Studio, "
                     "Blocks, accessibility, site performance, multilingual sites, media manager",
    "commerce": "Selling and payments: Wix Stores, Wix Payments, POS, invoices and price quotes, "
                "pricing plans, gift cards, donations, sales tax, loyalty and referral programs",
    "bookings_events": "Scheduling and hospitality: Wix Bookings, Restaurants, Hotels, Events, "
                       "Online Programs, Fit, Check-in, Dayful",
    "content_media": "Blog, video, audio and music, photo albums, galleries, portfolio, art store, podcasts",
    "members_community": "Site members, member apps, groups, forum, chat, inbox, contacts, roles and "
                         "permissions, branded and Spaces apps",
    "marketing_growth": "Email marketing, ads (Facebook, Google), social media, SEO and Search Console, "
                        "analytics, automations, SMS, logo maker",
    "cms_dev": "CMS collections, forms and data, Velo and HTTP functions, headless, CLI, developer tools",
    "account_domains": "Wix account, billing and premium plans, domains, business email and Google "
                       "Workspace, sign-in and SSO, enterprise, business phone, legal and privacy",
    "apps_integrations": "Third-party and Wix-made apps from the App Market, embeds and integrations",
}
ARTICLE_TYPES = ("article", "feature_request", "known_issue")
PARTITIONS = ("stable", "day2_add", "day2_delete")
PARTITION_SHARE = {"stable": 0.85, "day2_add": 0.10, "day2_delete": 0.05}
META_KEYS = ("title", "url", "article_type", "wix_id")
_SLUG = re.compile(r"[a-z0-9][a-z0-9_]*")


def doc_relpath(domain: str, subdomain: str, slug: str) -> str:
    return f"{domain}/{subdomain}/{slug}.md"


def render_doc(*, title, url, article_type, wix_id, body) -> str:
    meta = {"title": title, "url": url, "article_type": article_type, "wix_id": wix_id}
    front = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in meta.items())
    return f"---\n{front}\n---\n# {title}\n\n{body.strip()}\n"


def parse_doc(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        raise ValueError("missing front matter")
    front, body = text[4:].split("\n---\n", 1)
    meta = {k: json.loads(v) for k, _, v in (line.partition(": ") for line in front.splitlines())}
    return meta, body.strip()


def validate_layout(root: Path) -> list[str]:
    """Problems with the corpus under root; empty when every file is a well-formed document."""
    problems = []
    for path in sorted(Path(root).rglob("*.md")):
        rel = path.relative_to(root)
        if len(rel.parts) != 3 or rel.parts[0] not in DOMAINS or not _SLUG.fullmatch(rel.parts[1]):
            problems.append(f"{rel}: not <domain>/<subdomain>/<slug>.md with a known domain")
            continue
        try:
            meta, _ = parse_doc(path.read_text())
        except ValueError as e:
            problems.append(f"{rel}: {e}")
            continue
        if tuple(meta) != META_KEYS or meta["article_type"] not in ARTICLE_TYPES:
            problems.append(f"{rel}: front matter must be {META_KEYS} with a known article_type")
    return problems


def question_record(qid: str, question: str, *, n_articles: int, partition: str) -> dict:
    """A row of selected_questions.json. bucket = the partition holding the gold articles."""
    assert partition in PARTITIONS
    return {"id": qid, "question": question, "tier": f"{n_articles}doc", "bucket": partition,
            "split": "test"}


def packet(qid: str, question: str, answer: str, facts: list[str], evidence: list[str]) -> dict:
    """A gold packet for evaluation.score: every fact is backed by the question's gold articles."""
    return {"id": qid, "question_text": question, "answer_status": "answerable",
            "scoring_mode": "fact_match", "expected_answer_type": "text", "gold_answer": answer,
            "required_facts": [{"fact_id": f"{qid}:f{i}", "fact_preview": fact, "points": 1,
                                "required_evidence": list(evidence)} for i, fact in enumerate(facts)]}


def validate_packet(p: dict) -> list[str]:
    problems = []
    for key in ("id", "question_text", "answer_status", "scoring_mode", "required_facts"):
        if key not in p:
            problems.append(f"missing {key}")
    facts = p.get("required_facts") or []
    if not facts:
        problems.append("no facts")
    if any(not f.get("fact_preview", "").strip() or not f.get("required_evidence") for f in facts):
        problems.append("a fact without text or evidence")
    return problems


def validate_manifest(changes: list[dict]) -> list[str]:
    problems = []
    for c in changes:
        parts = Path(c.get("path", "")).parts
        if c.get("op") not in ("add", "delete"):
            problems.append(f"{c}: op must be add or delete")
        elif len(parts) != 3 or parts[0] not in DOMAINS or not parts[2].endswith(".md"):
            problems.append(f"{c}: path must be <domain>/<subdomain>/<slug>.md")
    return problems
