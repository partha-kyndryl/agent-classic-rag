"""FinanceBench open-source set (github.com/patronus-ai/financebench, CC BY-NC 4.0): 150 questions over
the SEC filings shipped with it. Each filing is a folder of parts of whole pages, up to ~4k tokens each:
R3G's contextual index sends the whole document with every chunk, and whole 10-Ks overflow gpt-oss-20b's
window and cost ~$800 to index. Both systems read the same parts.

    pdftotext -layout -enc UTF-8 <pdf> data/financebench/text/<doc_name>.txt   # once per PDF
    python -m corpora.financebench --raw data/financebench/raw --text data/financebench/text --out data/financebench

Layout: corpus/<gics_sector>/<company>/<doc_name>/<doc_name>_p<first>-<last>.md, pages marked "## Page N"
(1-based; FinanceBench's evidence_page_num is 0-based). Gold: the dataset's answer split by sentence;
evidence = the parts holding the gold pages.
"""
import argparse
import json
import re
from pathlib import Path

from corpora import realworld

PART_TOKENS = 4000


def pages_of(text: str) -> list[str]:
    """Pages (form feeds); runs of 3+ layout spaces become 3, so table columns stay apart without the padding."""
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    out = []
    for page in pages:
        lines = [re.sub(r" {3,}", "   ", line.rstrip()) for line in page.splitlines()]
        out.append(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip())
    return out


def _render(pages: list[str], first: int) -> str:
    return "\n\n".join(f"## Page {n}\n\n{body}" if body else f"## Page {n}"
                       for n, body in enumerate(pages, first))


def body_from_pages(text: str) -> str:
    return _render(pages_of(text), 1)


def page_parts(pages: list[str], cap_tokens: int = PART_TOKENS) -> list[tuple[int, int, str]]:
    """(first page, last page, body) of consecutive whole pages, ~4 chars per token; a page is never cut."""
    parts, start, size = [], 0, 0
    for i, page in enumerate(pages + [None]):
        if page is None or (i > start and size + len(page) > cap_tokens * 4):
            parts.append((start + 1, i, _render(pages[start:i], start + 1)))
            start, size = i, 0
        if page is not None:
            size += len(page)
    return parts


def part_id(doc_name: str, first: int, last: int) -> str:
    return f"{doc_name}_p{first:03d}-{last:03d}"


def part_for_page(doc_name: str, parts, evidence_page_num: int) -> str:
    page = evidence_page_num + 1
    first, last, _ = next(p for p in parts if p[0] <= page <= p[1])
    return part_id(doc_name, first, last)


def build(raw: Path, text_dir: Path, out: Path) -> dict:
    rows = [json.loads(line) for line in (raw / "data/financebench_document_information.jsonl").open()]
    info = {r["doc_name"]: r for r in rows}
    sector_of = {r["doc_name"].split("_")[0]: r["gics_sector"] for r in rows}
    sector_of.setdefault("BOSTONPROPERTIES", "Real Estate")  # its one filing is missing from the document list
    qs = [json.loads(line) for line in (raw / "data/financebench_open_source.jsonl").open()]
    docs, skipped, parts_of = {}, [], {}
    for txt in sorted(text_dir.glob("*.txt")):
        name = txt.stem
        meta = info.get(name, {})
        company = meta.get("company") or name.split("_")[0]
        sector = meta.get("gics_sector") or sector_of.get(name.split("_")[0], "Unknown")
        text = txt.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            skipped.append(name)
            continue
        title = " ".join(f"{company} {meta.get('doc_period', '')} {meta.get('doc_type', name.split('_', 2)[-1])}".split())
        parts_of[name] = page_parts(pages_of(text))
        for first, last, body in parts_of[name]:
            pid = part_id(name, first, last)
            docs[f"{realworld.slug(sector)}/{realworld.slug(company)}/{name}/{pid}.md"] = realworld.render_doc(
                {"title": f"{title}, pages {first}-{last}", "filing": name, "company": company,
                 "doc_type": meta.get("doc_type", ""), "period": meta.get("doc_period", ""), "pages": f"{first}-{last}",
                 "source": meta.get("doc_link", "")}, body)
    missing = sorted({q["doc_name"] for q in qs} - set(parts_of))
    assert not missing, f"questions point at filings with no text: {missing}"
    questions = [realworld.question(q["financebench_id"], q["question"], tier=q["question_type"], answerable=True)
                 for q in qs]
    packets = []
    for q in qs:
        gold = sorted({part_for_page(e["doc_name"], parts_of[e["doc_name"]], e["evidence_page_num"])
                       for e in q["evidence"]})
        packets.append(realworld.packet(q["financebench_id"], q["question"], [(q["answer"], gold)], gold))
    realworld.write_dataset(out, docs, questions, packets)
    return {"filings": len(parts_of), "parts": len(docs), "skipped_no_text": skipped}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/financebench/raw"))
    ap.add_argument("--text", type=Path, default=Path("data/financebench/text"))
    ap.add_argument("--out", type=Path, default=Path("data/financebench"))
    a = ap.parse_args()
    print(json.dumps(build(a.raw, a.text, a.out)))
