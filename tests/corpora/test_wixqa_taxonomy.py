"""Tests for WixQA taxonomy classification and registry generation."""
import re
from pathlib import Path

from corpora.wixqa import schema
from corpora.wixqa.taxonomy import classify, write_registries

_SUBDOMAIN_RE = re.compile(r"[a-z0-9][a-z0-9_]*")


def test_prefix_mapping_and_request_stripping():
    assert classify("Wix Stores: Adding Products", "https://support.wix.com/en/article/x", "article") == (
        "commerce",
        "wix_stores",
    )
    assert classify(
        "Wix Stores Request: Customizing Checkout", "https://support.wix.com/en/article/x", "feature_request"
    ) == ("commerce", "wix_stores")
    assert classify(
        "Wix Bookings Troubleshooting: Calendar Sync", "https://support.wix.com/en/article/x", "article"
    ) == ("bookings_events", "wix_bookings")
    assert classify(
        "Wix Stores POS Request: Barcode Scanner", "https://support.wix.com/en/article/x", "feature_request"
    ) == ("commerce", "wix_stores")


def test_spelling_variants_merge_to_canonical_subdomain():
    h1 = classify("Wix Hotels by HotelRunner: Room Rates", "https://support.wix.com/en/article/a", "article")
    h2 = classify("Wix Hotels: Setting Up Taxes", "https://support.wix.com/en/article/b", "article")
    assert h1 == h2 == ("bookings_events", "wix_hotels")

    g1 = classify("Pro Gallery Request: Watermarks", "https://support.wix.com/en/article/a", "feature_request")
    g2 = classify("Wix Pro Gallery: Layout Options", "https://support.wix.com/en/article/b", "article")
    assert g1 == g2 == ("content_media", "wix_pro_gallery")

    p1 = classify("Wix Photos Albums Request: Sharing", "https://support.wix.com/en/article/a", "feature_request")
    p2 = classify("Wix Photo Albums: Creating an Album", "https://support.wix.com/en/article/b", "article")
    assert p1 == p2 == ("content_media", "wix_photo_albums")

    t1 = classify("Third-Party App: Connecting Mailchimp", "https://support.wix.com/en/article/a", "article")
    t2 = classify("Third-Party Apps: Removing an App", "https://support.wix.com/en/article/b", "article")
    t3 = classify("Third Party App: Billing", "https://support.wix.com/en/article/c", "article")
    assert t1 == t2 == t3 == ("apps_integrations", "third_party_apps")


def test_bare_request_and_unprefixed_keyword_rules():
    d, s = classify(
        "Request: Transferring an Austrian (.at) Domain to Wix",
        "https://support.wix.com/en/article/request-transferring-an-austrian-at-domain-to-wix",
        "feature_request",
    )
    assert d == "account_domains" and s == "domains"

    d, s = classify(
        "Setting Up a 301 Redirect for a Page on Your Site",
        "https://support.wix.com/en/article/setting-up-a-301-redirect-for-a-page-on-your-site",
        "article",
    )
    assert d == "marketing_growth" and s == "seo"

    d, s = classify(
        "About Wix Payments",
        "https://support.wix.com/en/article/about-wix-payments",
        "article",
    )
    assert d == "commerce" and s == "wix_payments"


def test_fallback_to_general_and_valid_slug_format():
    d, s = classify(
        "Completely Unrelated Mysterious Topic",
        "https://support.wix.com/en/article/completely-unrelated-mysterious-topic",
        "article",
    )
    assert d in schema.DOMAINS
    assert s == "general"
    assert _SUBDOMAIN_RE.fullmatch(s)


def test_write_registries_lists_counts_without_title_text(tmp_path: Path):
    corpus_root = tmp_path / "corpus"
    guides_root = tmp_path / "guides"

    docs = [
        ("commerce", "wix_stores", "adding-products", "Wix Stores: Adding Products", "article"),
        ("commerce", "wix_stores", "req-checkout", "Wix Stores Request: Custom Checkout", "feature_request"),
        ("site_building", "wix_editor", "editor-crash", "Wix Editor: Fixing Crashes", "known_issue"),
    ]
    for domain, sub, slug, title, atype in docs:
        p = corpus_root / schema.doc_relpath(domain, sub, slug)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            schema.render_doc(title=title, url=f"https://support.wix.com/en/article/{slug}", article_type=atype, wix_id=f"id-{slug}", body="Body text."),
            encoding="utf-8",
        )

    write_registries(corpus_root, guides_root)

    top_reg = (guides_root / "registry.md").read_text(encoding="utf-8")
    first_line = top_reg.splitlines()[0]
    assert "domain" in first_line.lower() and "subdomain" in first_line.lower()
    assert "/corpus/commerce/" in top_reg
    assert "/corpus/site_building/" in top_reg
    assert "wix_stores" in top_reg and "2" in top_reg
    assert "wix_editor" in top_reg and "1" in top_reg
    assert schema.DOMAINS["commerce"] in top_reg

    comm_reg = (guides_root / "commerce" / "registry.md").read_text(encoding="utf-8")
    assert "wix_stores" in comm_reg
    assert "2" in comm_reg
    assert "article" in comm_reg and "feature_request" in comm_reg

    # Must not leak document titles
    for _, _, _, title, _ in docs:
        assert title not in top_reg
        assert title not in comm_reg
        assert title not in (guides_root / "site_building" / "registry.md").read_text(encoding="utf-8")
