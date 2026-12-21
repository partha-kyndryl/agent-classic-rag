"""FinanceBench open-source set (github.com/patronus-ai/financebench, CC BY-NC 4.0): 150 questions over
the SEC filings shipped with it, one corpus document per filing.

    pdftotext -layout -enc UTF-8 <pdf> data/financebench/text/<doc_name>.txt   # once per PDF
    python -m corpora.financebench --raw data/financebench/raw --text data/financebench/text --out data/financebench

Layout: corpus/<gics_sector>/<company>/<doc_name>.md, pages marked "## Page N" (1-based; FinanceBench's
evidence_page_num is 0-based). Gold: the dataset's answer split by sentence; evidence = the filing.
"""
import argparse
import json
import re
from pathlib import Path

from corpora import realworld


def body_from_pages(text: str) -> str:
    """Pages (form feeds) as "## Page N" sections; runs of 3+ layout spaces become 3, so table columns
    stay apart without the padding."""
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    out = []
    for n, page in enumerate(pages, 1):
        lines = [re.sub(r" {3,}", "   ", line.rstrip()) for line in page.splitlines()]
        body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        out.append(f"## Page {n}\n\n{body}" if body else f"## Page {n}")
    return "\n\n".join(out)


def build(raw: Path, text_dir: Path, out: Path) -> dict:
    rows = [json.loads(line) for line in (raw / "data/financebench_document_information.jsonl").open()]
    info = {r["doc_name"]: r for r in rows}
    sector_of = {r["doc_name"].split("_")[0]: r["gics_sector"] for r in rows}
    sector_of.setdefault("BOSTONPROPERTIES", "Real Estate")  # its one filing is missing from the document list
    qs = [json.loads(line) for line in (raw / "data/financebench_open_source.jsonl").open()]
    docs, skipped = {}, []
    for txt in sorted(text_dir.glob("*.txt")):
        name = txt.stem
        meta = info.get(name, {})
        company = meta.get("company") or name.split("_")[0]
        sector = meta.get("gics_sector") or sector_of.get(name.split("_")[0], "Unknown")
        text = txt.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            skipped.append(name)
            continue
        title = f"{company} {meta.get('doc_period', '')} {meta.get('doc_type', name.split('_', 2)[-1])}".split()
        docs[f"{realworld.slug(sector)}/{realworld.slug(company)}/{name}.md"] = realworld.render_doc(
            {"title": " ".join(title), "company": company, "doc_type": meta.get("doc_type", ""),
             "period": meta.get("doc_period", ""), "source": meta.get("doc_link", "")}, body_from_pages(text))
    have = {Path(rel).stem for rel in docs}
    missing = sorted({q["doc_name"] for q in qs} - have)
    assert not missing, f"questions point at filings with no text: {missing}"
    questions = [realworld.question(q["financebench_id"], q["question"], tier=q["question_type"], answerable=True)
                 for q in qs]
    packets = [realworld.packet(q["financebench_id"], q["question"], [(q["answer"], [q["doc_name"]])],
                                [q["doc_name"]]) for q in qs]
    realworld.write_dataset(out, docs, questions, packets)
    return {"documents": len(docs), "skipped_no_text": skipped}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/financebench/raw"))
    ap.add_argument("--text", type=Path, default=Path("data/financebench/text"))
    ap.add_argument("--out", type=Path, default=Path("data/financebench"))
    a = ap.parse_args()
    print(json.dumps(build(a.raw, a.text, a.out)))
