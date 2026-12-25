"""Distractor filings from SEC EDGAR for the FinanceBench scale study (paper section 10).

The 150 questions and their 366 filings stay fixed; only the haystack grows.
  4x: + other 10-K and 10-Q filings (2014-2023) of the same 40 companies: same company, other period.
  10x: 4x + 10-Ks (2015-2023) of other companies with the same SIC codes: same sector, other company.
Each EDGAR filing is HTML, not FinanceBench's PDF; it is cut into pages at its own page breaks and written in
the FinanceBench layout (corpus/<sector>/<company>/<doc>/<doc>_p<first>-<last>.md, "## Page N").

    python -m corpora.edgar_distractors plan       # submissions -> data/financebench/edgar/plan.json
    python -m corpora.edgar_distractors download   # primary documents -> data/financebench/edgar/html/
    python -m corpora.edgar_distractors build      # runs/financebench/corpus_x4, corpus_x10
"""
import argparse
import html
import json
import re
import shutil
import sys
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from corpora import realworld
from corpora.financebench import page_parts, part_id

UA = "agent-classic-rag research client research-contact@example.com"  # generic on purpose: no personal data
EDGAR = Path("data/financebench/edgar")
SOURCE = Path("data/financebench/corpus")
FULL = 366
CIKS = {"3M": 66740, "AES Corporation": 874761, "AMD": 2488, "Activision Blizzard": 718877, "Adobe": 796343,
        "Amazon": 1018724, "Amcor": 1748790, "American Express": 4962, "American Water Works": 1410636,
        "Apple": 320193, "Best Buy": 764478, "Block": 1512673, "Boeing": 12927, "CVS Health": 64803,
        "Coca-Cola": 21344, "Corning": 24741, "Costco": 909832, "FedEx": 1048911, "Foot Locker": 850209,
        "General Mills": 40704, "Intel": 50863, "JPMorgan": 19617, "Johnson & Johnson": 200406,
        "Kraft Heinz": 1637459, "Lockheed Martin": 936468, "MGM Resorts": 789570, "McDonalds": 63908,
        "Microsoft": 789019, "Netflix": 1065280, "Nike": 320187, "Oracle": 1341439, "PG&E Corporation": 1004980,
        "Paypal": 1633917, "PepsiCo": 77476, "Pfizer": 78003, "Salesforce": 1108524, "Ulta Beauty": 1403568,
        "Verizon": 732712, "Walmart": 104169, "eBay": 1065088}

_BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "hr"}
_BREAK = re.compile(r"page-break-(?:before|after)\s*:\s*always|break-(?:before|after)\s*:\s*page", re.I)


class _Text(HTMLParser):
    """Visible text; block tags end a line, table cells are kept apart by three spaces (like pdftotext -layout)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.cell = [], 0, 0

    def handle_starttag(self, tag, attrs):
        style = (dict(attrs).get("style") or "").replace(" ", "").lower()
        if tag in ("script", "style", "ix:header") or (self.skip and tag not in ("br", "hr")) \
                or "display:none" in style:
            self.skip += tag not in ("br", "hr", "img", "meta", "input")
            return
        if tag in ("td", "th"):
            self.cell += 1
            self.out.append("\x00")
        elif tag in _BLOCK and tag != "tr":  # a row ends its line at </tr>
            self.out.append(" " if self.cell else "\n")

    def handle_endtag(self, tag):
        if self.skip:
            self.skip -= 1
            return
        if tag in ("td", "th"):
            self.cell = max(0, self.cell - 1)
        elif tag in _BLOCK:
            self.out.append(" " if self.cell and tag != "tr" else "\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(re.sub(r"\s+", " ", data))  # source line breaks are not text

    def text(self) -> str:
        lines = [re.sub(r"\s*\x00\s*", "   ", re.sub(r"[ \t\xa0]+", " ", line)).strip()
                 for line in "".join(self.out).splitlines()]
        # Filings put "$", "(188" and ")" in separate cells; join them as pdftotext would show them.
        lines = [re.sub(r"\$ {3,}(?=[(\d])", "$ ", re.sub(r"(\([\d,.]+) {3,}\)", r"\1)", line)) for line in lines]
        lines = [re.sub(r" {3,}", "   ", line) for line in lines]  # empty cells: one gap, as FinanceBench pages
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def text_of(fragment: str) -> str:
    parser = _Text()
    parser.feed(fragment)
    parser.close()
    return parser.text()


def html_pages(doc: str, fallback_chars: int = 3500) -> list[str]:
    """Split at the filing's own page breaks; with none, cut the text into ~fallback_chars pieces at blank lines."""
    cuts = [m.start() for m in _BREAK.finditer(doc)]
    starts = [0] + [doc.rfind("<", 0, c) for c in cuts]
    pieces = [doc[a:b] for a, b in zip(starts, starts[1:] + [len(doc)])]
    pages = [p for p in (text_of(piece) for piece in pieces) if p]
    if len(pages) > 1:
        return pages
    text, out, cur = "\n\n".join(pages), [], ""
    for para in text.split("\n\n"):
        if cur and len(cur) + len(para) > fallback_chars:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n\n{para}" if cur else para
    return out + [cur] if cur else out


_last = [0.0]


def get(url: str) -> bytes:
    """GET with the declared User-Agent, at most ~5 requests a second, retrying 429/5xx."""
    for attempt in range(6):
        wait = 0.2 - (time.monotonic() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            return urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 5:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError(url)


def filings_of(cik: int) -> tuple[dict, list[dict]]:
    """(company facts, every filing as a dict), the older 'files' pages included."""
    cache = EDGAR / "submissions" / f"{cik}.json"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        sub = json.loads(get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
        sub["_older"] = [json.loads(get(f"https://data.sec.gov/submissions/{f['name']}"))
                         for f in sub.get("filings", {}).get("files", [])]
        cache.write_text(json.dumps(sub))
    sub = json.loads(cache.read_text())
    rows = []
    for block in [sub["filings"]["recent"]] + sub.get("_older", []):
        keys = list(block)
        rows += [dict(zip(keys, vals)) for vals in zip(*block.values())]
    return {"cik": cik, "name": sub.get("name"), "sic": sub.get("sic"), "sicDescription": sub.get("sicDescription")}, rows


def known_accessions() -> set[str]:
    rows = [json.loads(l) for l in open("data/financebench/raw/data/financebench_document_information.jsonl")]
    return {m.group(0) for r in rows for m in [re.search(r"\d{10}-\d{2}-\d{6}", r.get("doc_link", ""))] if m}


def known_periods() -> set[tuple[str, str, str]]:
    """(company, form, period label) of the 366 FinanceBench filings, e.g. ('3M', '10-K', '2018'), ('JPMorgan', '10-Q', '2021Q1')."""
    rows = {json.loads(l)["doc_name"]: json.loads(l)
            for l in open("data/financebench/raw/data/financebench_document_information.jsonl")}
    out = set()
    for d in SOURCE.glob("*/*/*"):
        r = rows.get(d.name)
        m = re.search(r"_(\d{4}(?:Q\d)?)_(10K|10Q)", d.name)
        if r and m:
            out.add((r["company"], "10-K" if m.group(2) == "10K" else "10-Q", m.group(1)))
    return out


def period_label(f: dict) -> str:
    """Fiscal label from the period end: a 10-K for a year ending Jan-Mar is labelled with the prior year."""
    y, mth = int(f["reportDate"][:4]), int(f["reportDate"][5:7])
    if f["form"] == "10-K":
        return str(y - 1 if mth <= 3 else y)
    return f"{y}Q{(mth - 1) // 3 + 1}"


def is_finbench(company: str, f: dict, accessions: set, periods: set) -> bool:
    """A FinanceBench filing by accession number, or by company, form and fiscal period (with a quarter's slack)."""
    if f["accessionNumber"] in accessions:
        return True
    label = period_label(f)
    near = {label}
    if f["form"] == "10-K":
        near.add(str(int(label) + 1))
    return any((company, f["form"], p) in periods for p in near)


def sector_of_company() -> dict:
    rows = [json.loads(l) for l in open("data/financebench/raw/data/financebench_document_information.jsonl")]
    return {r["company"]: r["gics_sector"] for r in rows}


def plan(target_x4: int, target_x10: int) -> dict:
    accessions, periods, sectors = known_accessions(), known_periods(), sector_of_company()
    same_company, sics = [], {}
    for company, cik in sorted(CIKS.items()):
        facts, rows = filings_of(cik)
        sics.setdefault(facts["sic"], []).append(company)
        for f in rows:
            if f["form"] in ("10-K", "10-Q") and f.get("reportDate", "")[:4].isdigit() \
                    and 2014 <= int(f["reportDate"][:4]) <= 2023 and f.get("primaryDocument") \
                    and not is_finbench(company, f, accessions, periods):
                same_company.append({"company": company, "sector": sectors[company], "cik": cik, **_keep(f)})
    same_company.sort(key=lambda f: (f["form"] != "10-K", f["company"], f["reportDate"]))
    x4 = same_company[:target_x4]
    others = []
    for sic, members in sorted(sics.items()):
        for cik, name in peers_by_sic(sic):
            if cik in CIKS.values():
                continue
            others.append({"sic": sic, "cik": cik, "name": name, "sector": sectors[members[0]]})
    x10, seen = [], set()
    for peer in round_robin(others):
        if len(x10) >= target_x10:
            break
        try:
            facts, rows = filings_of(peer["cik"])
        except Exception as e:  # a peer we cannot read is skipped, not fatal
            print(f"[plan] skip {peer['name']}: {e}", file=sys.stderr)
            continue
        for f in rows:
            if f["form"] == "10-K" and f.get("reportDate", "")[:4].isdigit() and 2015 <= int(f["reportDate"][:4]) <= 2023 \
                    and f.get("primaryDocument") and f["accessionNumber"] not in seen and len(x10) < target_x10:
                seen.add(f["accessionNumber"])
                x10.append({"company": facts["name"], "sector": peer["sector"], "cik": peer["cik"], **_keep(f)})
    return {"x4": x4, "x10_extra": x10, "available_same_company": len(same_company),
            "sics": {str(k): v for k, v in sics.items()}}


def _keep(f: dict) -> dict:
    return {k: f[k] for k in ("form", "accessionNumber", "reportDate", "filingDate", "primaryDocument")}


def peers_by_sic(sic: str) -> list[tuple[int, str]]:
    """Companies EDGAR lists under one SIC code (first 200), from the company browse page."""
    cache = EDGAR / "sic" / f"{sic}.html"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        pages = [get(f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&SIC={sic}&type=10-K"
                     f"&owner=include&count=100&start={s}").decode("utf-8", "replace") for s in (0, 100)]
        cache.write_text("\n".join(pages))
    out = re.findall(r"CIK=(\d{10})[^>]*>\d+</a></td>\s*<td[^>]*>([^<]+)", cache.read_text())
    return [(int(c), html.unescape(n).strip()) for c, n in dict.fromkeys(out)]


def round_robin(peers: list[dict]) -> list[dict]:
    by_sic = {}
    for p in peers:
        by_sic.setdefault(p["sic"], []).append(p)
    out, queues = [], list(by_sic.values())
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


def doc_name(f: dict) -> str:
    company = re.sub(r"[^A-Z0-9]", "", f["company"].upper())
    return f"EDGAR_{company}_{period_label(f)}_{f['form'].replace('-', '')}_{f['accessionNumber']}"


def html_path(f: dict) -> Path:
    return EDGAR / "html" / f"{f['accessionNumber']}.html"


def download(filings: list[dict]) -> dict:
    done = failed = 0
    for i, f in enumerate(filings, 1):
        path = html_path(f)
        if path.exists():
            continue
        acc = f["accessionNumber"].replace("-", "")
        try:
            body = get(f"https://www.sec.gov/Archives/edgar/data/{f['cik']}/{acc}/{f['primaryDocument']}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            done += 1
        except Exception as e:
            failed += 1
            print(f"[download] {f['accessionNumber']} failed: {e}", file=sys.stderr)
        if i % 100 == 0:
            print(f"[download] {i}/{len(filings)}", flush=True)
    return {"downloaded": done, "failed": failed}


def write_filing(root: Path, f: dict) -> int:
    pages = html_pages(html_path(f).read_text(encoding="utf-8", errors="replace"))
    name = doc_name(f)
    folder = root / realworld.slug(f["sector"]) / realworld.slug(f["company"]) / name
    folder.mkdir(parents=True, exist_ok=True)
    parts = page_parts(pages)
    for first, last, body in parts:
        meta = {"title": f"{f['company']} {period_label(f)} {f['form']}, pages {first}-{last}", "filing": name,
                "company": f["company"], "doc_type": f["form"], "period": period_label(f),
                "pages": f"{first}-{last}",
                "source": f"https://www.sec.gov/Archives/edgar/data/{f['cik']}/{f['accessionNumber'].replace('-', '')}/{f['primaryDocument']}"}
        (folder / f"{part_id(name, first, last)}.md").write_text(realworld.render_doc(meta, body))
    return len(parts)


def build(plan_: dict) -> dict:
    out = {}
    for size, extra in (("x4", plan_["x4"]), ("x10", plan_["x4"] + plan_["x10_extra"])):
        root = Path(f"runs/financebench/corpus_{size}")
        if root.exists():
            shutil.rmtree(root)
        shutil.copytree(SOURCE, root, ignore=shutil.ignore_patterns(".DS_Store"))
        have = [f for f in extra if html_path(f).exists()]
        parts = sum(write_filing(root, f) for f in have)
        out[size] = {"filings": FULL + len(have), "added": len(have), "parts_added": parts}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["plan", "download", "build"])
    a = ap.parse_args()
    if a.step == "plan":
        p = plan(target_x4=4 * FULL - FULL, target_x10=10 * FULL - 4 * FULL)
        (EDGAR / "plan.json").write_text(json.dumps(p, indent=1))
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in p.items() if k != "sics"}))
    else:
        p = json.loads((EDGAR / "plan.json").read_text())
        print(json.dumps(download(p["x4"] + p["x10_extra"]) if a.step == "download" else build(p)))
