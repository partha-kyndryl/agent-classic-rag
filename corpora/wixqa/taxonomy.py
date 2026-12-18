"""Deterministic taxonomy (article -> domain/subdomain) and registry generator for WixQA."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from corpora.wixqa import schema

_STRIP_SUFFIXES = (
    " feature request",
    " request",
    " troubleshooting",
    " error message",
    " faqs",
    " webinar",
    " pos",
)

# Canonical prefix (lowercased, suffixes stripped) -> (domain, subdomain)
_PREFIX_MAP: dict[str, tuple[str, str]] = {
    # site_building
    "wix editor": ("site_building", "wix_editor"),
    "studio editor": ("site_building", "studio_editor"),
    "editor x": ("site_building", "editor_x"),
    "adi": ("site_building", "adi"),
    "wix studio": ("site_building", "wix_studio"),
    "wix studio app": ("site_building", "wix_studio"),
    "studio": ("site_building", "studio_editor"),
    "wix blocks": ("site_building", "wix_blocks"),
    "wix multilingual": ("site_building", "wix_multilingual"),
    "wix media": ("site_building", "wix_media"),
    "wix media manager": ("site_building", "wix_media"),
    "accessibility": ("site_building", "accessibility"),
    "site performance": ("site_building", "site_performance"),
    "editor performance": ("site_building", "site_performance"),
    "ai tools": ("site_building", "adi"),
    "test sites": ("site_building", "wix_editor"),
    "wix site search": ("site_building", "wix_editor"),
    "wix site inspection": ("site_building", "site_performance"),
    "live site error": ("site_building", "general"),
    "editor error": ("site_building", "wix_editor"),
    # commerce
    "wix stores": ("commerce", "wix_stores"),
    "product widget": ("commerce", "wix_stores"),
    "product page": ("commerce", "wix_stores"),
    "wix retail": ("commerce", "pos"),
    "wix mobile": ("commerce", "pos"),
    "desktop pos solutions": ("commerce", "pos"),
    "desktop": ("commerce", "pos"),
    "mobile": ("commerce", "pos"),
    "pricing plans": ("commerce", "pricing_plans"),
    "wix pricing plans": ("commerce", "pricing_plans"),
    "wix payments": ("commerce", "wix_payments"),
    "accepting payments": ("commerce", "wix_payments"),
    "wix pay links": ("commerce", "wix_payments"),
    "wix invoices": ("commerce", "wix_invoices"),
    "wix invoices & price quotes": ("commerce", "wix_invoices"),
    "wix price quotes": ("commerce", "wix_invoices"),
    "wix proposals": ("commerce", "wix_invoices"),
    "wix proposals by prospero": ("commerce", "wix_invoices"),
    "wix loyalty program": ("commerce", "wix_loyalty"),
    "loyalty program": ("commerce", "wix_loyalty"),
    "wix referral program": ("commerce", "wix_loyalty"),
    "sales tax": ("commerce", "sales_tax"),
    "tax collection": ("commerce", "sales_tax"),
    "wix gift cards": ("commerce", "wix_gift_cards"),
    "wix gift card": ("commerce", "wix_gift_cards"),
    "wix donations": ("commerce", "wix_donations"),
    # bookings_events
    "wix bookings": ("bookings_events", "wix_bookings"),
    "bookings": ("bookings_events", "wix_bookings"),
    "wix restaurants": ("bookings_events", "wix_restaurants"),
    "wix events": ("bookings_events", "wix_events"),
    "wix event": ("bookings_events", "wix_events"),
    "online programs": ("bookings_events", "online_programs"),
    "wix online programs": ("bookings_events", "online_programs"),
    "wix hotels by hotelrunner": ("bookings_events", "wix_hotels"),
    "wix hotels": ("bookings_events", "wix_hotels"),
    "fit by wix": ("bookings_events", "fit_by_wix"),
    "fit by wix app": ("bookings_events", "fit_by_wix"),
    "check-in by wix": ("bookings_events", "check_in"),
    "dayful by wix": ("bookings_events", "dayful"),
    # content_media
    "wix blog": ("content_media", "wix_blog"),
    "wix video": ("content_media", "wix_video"),
    "single video player": ("content_media", "wix_video"),
    "wix photo albums": ("content_media", "wix_photo_albums"),
    "wix photos albums": ("content_media", "wix_photo_albums"),
    "wix photo albums store": ("content_media", "wix_photo_albums"),
    "wix pro gallery": ("content_media", "wix_pro_gallery"),
    "pro gallery": ("content_media", "wix_pro_gallery"),
    "wix shared gallery": ("content_media", "wix_pro_gallery"),
    "the shared gallery app": ("content_media", "wix_pro_gallery"),
    "wix audio": ("content_media", "wix_music"),
    "wix audio player": ("content_media", "wix_music"),
    "wix music": ("content_media", "wix_music"),
    "music apps": ("content_media", "wix_music"),
    "wix art store": ("content_media", "wix_art_store"),
    "wix portfolio": ("content_media", "wix_portfolio"),
    "wix podcast player": ("content_media", "wix_music"),
    # members_community
    "site members": ("members_community", "site_members"),
    "wix forum": ("members_community", "wix_forum"),
    "wix comments": ("members_community", "wix_forum"),
    "branded app": ("members_community", "branded_app"),
    "wix groups": ("members_community", "wix_groups"),
    "wix member apps": ("members_community", "wix_member_apps"),
    "wix mobile apps": ("members_community", "wix_member_apps"),
    "wix mobile app": ("members_community", "wix_member_apps"),
    "wix contacts": ("members_community", "wix_contacts"),
    "wix chat": ("members_community", "wix_chat"),
    "wix inbox": ("members_community", "wix_inbox"),
    "spaces app": ("members_community", "spaces_app"),
    "roles & permissions": ("members_community", "roles_permissions"),
    # marketing_growth
    "email marketing": ("marketing_growth", "email_marketing"),
    "wix logo": ("marketing_growth", "wix_logo"),
    "wix logo maker": ("marketing_growth", "wix_logo"),
    "facebook ads": ("marketing_growth", "social_ads"),
    "facebook & instagram ads": ("marketing_growth", "social_ads"),
    "google ads with wix": ("marketing_growth", "google_ads"),
    "google ads": ("marketing_growth", "google_ads"),
    "meta pixel": ("marketing_growth", "social_ads"),
    "wix analytics": ("marketing_growth", "wix_analytics"),
    "advanced analytics tools": ("marketing_growth", "wix_analytics"),
    "wix automations": ("marketing_growth", "wix_automations"),
    "the new automation builder": ("marketing_growth", "wix_automations"),
    "workflows": ("marketing_growth", "wix_automations"),
    "google search console": ("marketing_growth", "seo"),
    "wix seo setup checklist": ("marketing_growth", "seo"),
    "getting your site found on google": ("marketing_growth", "seo"),
    "social media marketing": ("marketing_growth", "social_media"),
    "wix sms": ("marketing_growth", "wix_sms"),
    "ascend by wix": ("marketing_growth", "ascend"),
    "hopp by wix": ("marketing_growth", "hopp"),
    "wix channels": ("marketing_growth", "ascend"),
    "wix promos": ("marketing_growth", "ascend"),
    # cms_dev
    "cms": ("cms_dev", "cms"),
    "cms (content management system)": ("cms_dev", "cms"),
    "wix forms": ("cms_dev", "wix_forms"),
    "wix headless": ("cms_dev", "velo_dev"),
    "wix cli": ("cms_dev", "velo_dev"),
    "wix functions": ("cms_dev", "velo_dev"),
    "wix http functions": ("cms_dev", "velo_dev"),
    # account_domains
    "google workspace": ("account_domains", "google_workspace"),
    "gemini for google workspace": ("account_domains", "google_workspace"),
    "google security message": ("account_domains", "google_workspace"),
    "business email": ("account_domains", "google_workspace"),
    "enterprise solution": ("account_domains", "enterprise"),
    "business phone number": ("account_domains", "business_phone"),
    "account settings": ("account_domains", "account_billing"),
    "site management": ("account_domains", "account_billing"),
    "billing": ("account_domains", "account_billing"),
    "paying for wix services": ("account_domains", "account_billing"),
    "sso": ("account_domains", "sign_in_sso"),
    "unable to sign in to your wix account": ("account_domains", "sign_in_sso"),
    "unable to sign into your wix account": ("account_domains", "sign_in_sso"),
    "wix domains": ("account_domains", "domains"),
    "domain status": ("account_domains", "domains"),
    "error message when purchasing a wix domain": ("account_domains", "domains"),
    "icann": ("account_domains", "domains"),
    "avoiding copyright infringement": ("account_domains", "legal_privacy"),
    "privacy": ("account_domains", "legal_privacy"),
    "digital services act": ("account_domains", "legal_privacy"),
    "terms of use": ("account_domains", "legal_privacy"),
    # apps_integrations
    "third-party app": ("apps_integrations", "third_party_apps"),
    "third-party apps": ("apps_integrations", "third_party_apps"),
    "third party app": ("apps_integrations", "third_party_apps"),
    "wix apps": ("apps_integrations", "wix_apps"),
    "wix app": ("apps_integrations", "wix_apps"),
    "apps made by wix": ("apps_integrations", "wix_apps"),
    "wix faq app": ("apps_integrations", "wix_apps"),
    "the wix faq app": ("apps_integrations", "wix_apps"),
    "wix file share app": ("apps_integrations", "wix_apps"),
}

# Keyword rules over lowercased (title + url_slug) for bare "Request:" and unprefixed titles
_KEYWORD_RULES: list[tuple[re.Pattern[str], str, str]] = [
    # Specific products first
    (re.compile(r"\bwix services\b|\bsepa\b"), "account_domains", "account_billing"),
    (re.compile(r"\bwix stores?\b|\bcart icon\b|\bmini cart\b|\bcheckout\b|\bproduct page\b|\bshipping\b|\bfulfillment\b|\bdropshipping\b|\bprint on demand\b|\bprintful\b|\bmodalyst\b|\borders?\b|\bselling\b"), "commerce", "wix_stores"),
    (re.compile(r"\bwix payments?\b|\bpayment provider\b|\bpayment method\b|\bpayment laws?\b|\bpayments?\b|\bapple pay\b|\bgoogle pay\b|\bpaypal\b|\bstripe\b|\bpayu\b|\bwechat pay\b|\bklarna\b|\bafterpay\b|\bmercado pago\b|\bpagseguro\b|\bpaystack\b|\bpayout\b|\bchargeback\b|\b2checkout\b|\b3d secure\b|\bbnpl\b"), "commerce", "wix_payments"),
    (re.compile(r"\bpos\b|\bpoint of sale\b|\bcard reader\b|\bbarcode\b"), "commerce", "pos"),
    (re.compile(r"\bpricing plan|\bsubscription plan\b|\bmembership plan\b"), "commerce", "pricing_plans"),
    (re.compile(r"\binvoice|\bprice quote|\bpaystub|\bproposal"), "commerce", "wix_invoices"),
    (re.compile(r"\bsales tax\b|\bvat\b|\btax\b|\bavalara\b|\bdelivery fee\b"), "commerce", "sales_tax"),
    (re.compile(r"\bloyalty\b|\breferral\b|\bcoupon|\bdiscount\b"), "commerce", "wix_loyalty"),
    (re.compile(r"\bgift card"), "commerce", "wix_gift_cards"),
    (re.compile(r"\bdonation"), "commerce", "wix_donations"),
    (re.compile(r"\bwix bookings?\b|\bappointment|\bstaff member\b|\bbooking calendar\b|\bwaitlist\b"), "bookings_events", "wix_bookings"),
    (re.compile(r"\bwix restaurants?\b|\brestaurant|\bmenu\b|\btable reservation|\bfood order"), "bookings_events", "wix_restaurants"),
    (re.compile(r"\bwix events?\b|\bticket|\brsvp\b|\bguest list\b"), "bookings_events", "wix_events"),
    (re.compile(r"\bwix hotels?\b|\bhotel|\broom rate|\breservation calendar\b|\bcheck-in\b|\bcheck-out\b"), "bookings_events", "wix_hotels"),
    (re.compile(r"\bonline program"), "bookings_events", "online_programs"),
    (re.compile(r"\bfit by wix\b"), "bookings_events", "fit_by_wix"),
    (re.compile(r"\bstudio editor\b|\bwix studio\b|\bresponsive\b|\bbreakpoint"), "site_building", "studio_editor"),
    (re.compile(r"\beditor x\b"), "site_building", "editor_x"),
    (re.compile(r"\badi\b|\bartificial design intelligence\b"), "site_building", "adi"),
    (re.compile(r"\bwix blocks\b"), "site_building", "wix_blocks"),
    (re.compile(r"\bmultilingual\b|\btranslate\b|\blanguage"), "site_building", "wix_multilingual"),
    (re.compile(r"\baccessibility\b|\balt text\b|\bscreen reader\b|\bwcag\b"), "site_building", "accessibility"),
    (re.compile(r"\bperformance\b|\bspeed\b|\bloading\b|\bcore web vitals\b|\bcache\b"), "site_building", "site_performance"),
    (re.compile(r"\bmedia manager\b|\bupload.*\b(image|file|media)\b|\bfavicon\b|\bshutterstock\b"), "site_building", "wix_media"),
    (re.compile(r"\bwix editor\b|\bmobile editor\b"), "site_building", "wix_editor"),
    (re.compile(r"\bwix blog\b|\bblog post|\bblog\b"), "content_media", "wix_blog"),
    (re.compile(r"\bwix video\b|\bvideo player\b|\byoutube\b|\bvimeo\b"), "content_media", "wix_video"),
    (re.compile(r"\bpro gallery\b|\bshared gallery\b|\bgallery\b"), "content_media", "wix_pro_gallery"),
    (re.compile(r"\bphoto album"), "content_media", "wix_photo_albums"),
    (re.compile(r"\bwix music\b|\baudio\b|\bpodcast"), "content_media", "wix_music"),
    (re.compile(r"\bportfolio\b"), "content_media", "wix_portfolio"),
    (re.compile(r"\bart store\b"), "content_media", "wix_art_store"),
    (re.compile(r"\bsite member|\bmember.*login\b|\bmember.*area\b|\bmember.*profile\b"), "members_community", "site_members"),
    (re.compile(r"\bforum\b|\bcomments?\b"), "members_community", "wix_forum"),
    (re.compile(r"\bgroup\b"), "members_community", "wix_groups"),
    (re.compile(r"\bbranded app\b"), "members_community", "branded_app"),
    (re.compile(r"\bspaces app\b|\bmember app"), "members_community", "wix_member_apps"),
    (re.compile(r"\bcontact|\bcrm\b"), "members_community", "wix_contacts"),
    (re.compile(r"\bwix chat\b|\blive chat\b"), "members_community", "wix_chat"),
    (re.compile(r"\binbox\b"), "members_community", "wix_inbox"),
    (re.compile(r"\bcollaborator|\brole|\bpermission|\bcontributor"), "members_community", "roles_permissions"),
    (re.compile(r"\bseo\b|\b301 redirect\b|\burl redirects?\b|\bsearch console\b|\bsearch results?\b|\bsearch engines?\b|\bcanonical\b|\brobots\.txt\b|\bsitemap\b|\bstructured data\b|\bmeta tag|\bfound on google\b|\bgoogle indexing\b|\bindex(?:ing)?\b|\blink rel\b|\brich results?\b|\bbing webmaster\b|\bgoogle business profile\b"), "marketing_growth", "seo"),
    (re.compile(r"\bemail marketing\b|\bemail campaign|\bnewsletter|\bsubscribers?\b|\bcampaign\b|\bemail stats\b|\bspam prevention\b"), "marketing_growth", "email_marketing"),
    (re.compile(r"\bfacebook\b|\binstagram\b|\bmeta pixel\b|\bsocial\b|\bpinterest\b|\btiktok\b"), "marketing_growth", "social_ads"),
    (re.compile(r"\bgoogle ads\b|\bgoogle analytics\b|\bgoogle tag manager\b"), "marketing_growth", "google_ads"),
    (re.compile(r"\banalytics\b|\btraffic report\b|\bsales forecast\b"), "marketing_growth", "wix_analytics"),
    (re.compile(r"\bautomation|\btrigger\b|\bzapier\b|\bworkflow"), "marketing_growth", "wix_automations"),
    (re.compile(r"\blogo\b"), "marketing_growth", "wix_logo"),
    (re.compile(r"\bsms\b"), "marketing_growth", "wix_sms"),
    (re.compile(r"\bmarketing\b|\bascend\b|\bpromo"), "marketing_growth", "ascend"),
    (re.compile(r"\bcms\b|\bcollection|\bdataset|\bdynamic page|\bcontent manager\b"), "cms_dev", "cms"),
    (re.compile(r"\bform|\bsubmission"), "cms_dev", "wix_forms"),
    (re.compile(r"\bvelo\b|\bcorvid\b|\bjavascript\b|\bhttp function|\bapi\b|\bwebhook|\bcode\b|\bdeveloper\b|\bheadless\b|\bcli\b"), "cms_dev", "velo_dev"),
    (re.compile(r"\bdomains?\b|\bsubdomains?\b|\bdns\b|\bnameserver|\bmx record|\btxt record|\ba record|\bcname\b|\bssl\b|\bhttps\b|\bwhois\b|\btransferring.*\.\w+|\b\.[a-z]{2,}\b"), "account_domains", "domains"),
    (re.compile(r"\bgoogle workspace\b|\bbusiness email\b|\bmailbox\b|\bemail forwarding\b"), "account_domains", "google_workspace"),
    (re.compile(r"\bphone number\b"), "account_domains", "business_phone"),
    (re.compile(r"\bsign in\b|\blog in\b|\blogin\b|\bpassword\b|\b2fa\b|\btwo-step\b|\bsso\b|\bverification\b"), "account_domains", "sign_in_sso"),
    (re.compile(r"\bbilling\b|\bpremium plan|\bpremium apps?\b|\brefund\b|\bsubscription\b|\bupgrade\b|\bupgrading\b|\bcancel.*\bplan\b|\bvoucher\b|\bpromo code\b|\bcredit card\b|\brenewal\b|\bdashboard\b|\bfolder|\bwix account\b|\btransfer.*\bsite\b|\bsite history\b|\btrash\b|\bnotification|\bownership\b|\bregional settings\b|\brenaming your site\b|\bhosting\b"), "account_domains", "account_billing"),
    (re.compile(r"\bprivacy\b|\bgdpr\b|\bccpa\b|\blgpd\b|\bcookie\b|\bcopyright\b|\babusive\b|\bdmca\b|\blegal\b|\bterms\b|\baccessibility statement\b|\bphishing\b|\bsub-processors?\b|\btrademark\b|\bdo not sell\b|\bage requirement\b|\bsecurity issue\b"), "account_domains", "legal_privacy"),
    (re.compile(r"\benterprise\b"), "account_domains", "enterprise"),
    (re.compile(r"\bstrip\b|\bsection\b|\bheader\b|\bfooter\b|\bpage\b|\blayout\b|\bmenu\b|\bbutton\b|\btemplates?\b|\bbrowser tab\b"), "site_building", "wix_editor"),
    (re.compile(r"\bthird-party\b|\bapp market\b|\bembed|\bhtml\b|\biframe\b|\bpdf viewer\b|\bvkontakte\b|\bapp\b"), "apps_integrations", "third_party_apps"),
]

_DOMAIN_FALLBACK: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bpay|\bprice|\border|\bstore|\bshop|\bcart|\btax|\bsell"), "commerce"),
    (re.compile(r"\bbook|\bevent|\bhotel|\brestaurant|\bschedule|\bclass"), "bookings_events"),
    (re.compile(r"\bvideo|\bphoto|\bimage|\bmusic|\baudio|\bblog|\bgallery"), "content_media"),
    (re.compile(r"\bmember|\buser|\bcontact|\bchat|\bforum|\bgroup"), "members_community"),
    (re.compile(r"\bgoogle|\bseo|\bmarketing|\bad\b|\bads\b|\bemail|\btrack|\banalytic"), "marketing_growth"),
    (re.compile(r"\bdata|\bform|\bcode|\bapi|\bdev|\bsite search"), "cms_dev"),
    (re.compile(r"\baccount|\bbill|\bdomain|\bsign|\bsecurity|\bprivacy|\bplan|\bsite\b"), "account_domains"),
    (re.compile(r"\bapp|\bintegrat|\bplugin|\bwidget"), "apps_integrations"),
]


def _normalize_prefix(raw_prefix: str) -> str:
    p = raw_prefix.strip().lower()
    changed = True
    while changed:
        changed = False
        for suf in _STRIP_SUFFIXES:
            if p.endswith(suf):
                p = p[: -len(suf)].strip()
                changed = True
    return p


def classify(title: str, url: str, article_type: str) -> tuple[str, str]:
    """Deterministically map a WixQA article to (domain, subdomain)."""
    del article_type  # classification depends on title and url
    text = title.strip()

    if ":" in text and not text.lower().startswith(("http:", "https:")):
        raw_prefix, rest = text.split(":", 1)
        if raw_prefix.strip().lower() != "request":
            norm = _normalize_prefix(raw_prefix)
            if norm in _PREFIX_MAP:
                return _PREFIX_MAP[norm]
        text = rest.strip()

    url_slug = url.rstrip("/").rsplit("/", 1)[-1].replace("-", " ")
    haystack = f"{text} {url_slug}".lower()

    for pattern, domain, subdomain in _KEYWORD_RULES:
        if pattern.search(haystack):
            return domain, subdomain

    for pattern, domain in _DOMAIN_FALLBACK:
        if pattern.search(haystack):
            return domain, "general"

    return "site_building", "general"


def write_registries(corpus_root: Path, guides_root: Path) -> None:
    """Write guides_root/registry.md and guides_root/<domain>/registry.md from corpus_root."""
    guides_root.mkdir(parents=True, exist_ok=True)
    domain_subs: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))

    for path in sorted(Path(corpus_root).rglob("*.md")):
        rel = path.relative_to(corpus_root)
        if len(rel.parts) != 3 or rel.parts[0] not in schema.DOMAINS:
            continue
        domain, subdomain, _ = rel.parts
        meta, _ = schema.parse_doc(path.read_text(encoding="utf-8"))
        domain_subs[domain][subdomain][meta["article_type"]] += 1

    top_lines = [
        "Pick the 1-2 domains a question needs, then the subdomain, before searching.",
        "",
        "# WixQA Domain Registry",
        "",
        "| Domain | Scope | Subdomains (doc counts) |",
        "|---|---|---|",
    ]
    for domain, scope in schema.DOMAINS.items():
        subs = domain_subs.get(domain, {})
        sub_summary = ", ".join(f"`{s}` ({sum(c.values())})" for s, c in sorted(subs.items())) or "none"
        top_lines.append(f"| `/corpus/{domain}/` | {scope} | {sub_summary} |")

    (guides_root / "registry.md").write_text("\n".join(top_lines) + "\n", encoding="utf-8")

    for domain in schema.DOMAINS:
        subs = domain_subs.get(domain, {})
        dom_dir = guides_root / domain
        dom_dir.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# {domain} Subdomain Registry",
            "",
            "| Subdomain | Docs | Article Types |",
            "|---|---|---|",
        ]
        for sub, counts in sorted(subs.items()):
            total = sum(counts.values())
            types_str = ", ".join(f"{t}: {counts[t]}" for t in schema.ARTICLE_TYPES if counts[t])
            lines.append(f"| `{sub}` | {total} | {types_str} |")
        (dom_dir / "registry.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _report(jsonl_path: Path) -> None:
    dom_counts: Counter[str] = Counter()
    sub_counts: Counter[tuple[str, str]] = Counter()
    total = 0
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            domain, sub = classify(row["title"], row["url"], row["article_type"])
            dom_counts[domain] += 1
            sub_counts[(domain, sub)] += 1
            total += 1

    general_total = sum(c for (_, s), c in sub_counts.items() if s == "general")
    print(f"Total docs: {total}")
    print(f"Unique (domain, subdomain) pairs: {len(sub_counts)}")
    print(f"General share: {general_total}/{total} ({general_total / total:.2%})")
    print("\nDocs per domain:")
    for d, c in dom_counts.most_common():
        print(f"  {d:20s} {c:5d} ({c / total:.2%})")
    print("\nDocs per subdomain:")
    for (d, s), c in sub_counts.most_common():
        print(f"  {d:20s} {s:24s} {c:5d}")


def main() -> None:
    parser = argparse.ArgumentParser(description="WixQA taxonomy tools")
    parser.add_argument("--report", type=Path, required=True, help="Path to wix_kb_corpus.jsonl")
    args = parser.parse_args()
    _report(args.report)


if __name__ == "__main__":
    main()
