"""Office, CSV and PDF files -> markdown, once, when they land on disk. Standard library only
(pypdf is used for PDFs if installed). The agent then reads them like any other document."""

from __future__ import annotations

import csv
import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


def docx_to_markdown(path: Path) -> str:
    """Extract paragraphs from a .docx archive using Python stdlib only."""
    with zipfile.ZipFile(path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras: list[str] = []
    for p in root.findall(".//w:p", ns):
        text = "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
        if text:
            paras.append(text)
    return "\n\n".join(paras)


def xlsx_to_markdown(path: Path) -> str:
    """Extract sheets from an .xlsx archive into Markdown tables using stdlib only."""
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot:
                shared.append("".join(el.text or "" for el in si.iter() if el.tag.endswith("}t")))
        sheets = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))
        out: list[str] = []
        for sname in sheets:
            root = ET.fromstring(zf.read(sname))
            rows: list[list[str]] = []
            for row in root.iter():
                if not row.tag.endswith("}row"):
                    continue
                vals: list[str] = []
                for c in row:
                    if not c.tag.endswith("}c"):
                        continue
                    ctype = c.attrib.get("t", "")
                    v = next((el.text or "" for el in c if el.tag.endswith("}v")), "")
                    if ctype == "s" and v.isdigit():
                        vals.append(shared[int(v)])
                    elif ctype == "inlineStr":
                        vals.append("".join(el.text or "" for el in c.iter() if el.tag.endswith("}t")))
                    else:
                        vals.append(v)
                if any(x.strip() for x in vals):
                    rows.append(vals)
            if rows:
                out.append(f"## {Path(sname).stem}")
                header = rows[0]
                out.append("| " + " | ".join(header) + " |")
                out.append("| " + " | ".join("---" for _ in header) + " |")
                for r in rows[1:]:
                    padded = r + [""] * max(0, len(header) - len(r))
                    out.append("| " + " | ".join(padded[: len(header)]) + " |")
                out.append("")
        return "\n".join(out).strip()


def pptx_to_markdown(path: Path) -> str:
    """Extract slide text from a .pptx archive using stdlib only."""
    with zipfile.ZipFile(path) as zf:
        slides = sorted(n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml"))
        out: list[str] = []
        for idx, sname in enumerate(slides, 1):
            root = ET.fromstring(zf.read(sname))
            texts = [el.text.strip() for el in root.iter() if el.tag.endswith("}t") and el.text and el.text.strip()]
            if texts:
                out.append(f"## Slide {idx}\n\n" + "\n".join(texts))
        return "\n\n".join(out)


def csv_to_markdown(path: Path) -> str:
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8", errors="replace"))))
    if not rows:
        return ""
    header = rows[0]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for r in rows[1:]:
        padded = r + [""] * max(0, len(header) - len(r))
        lines.append("| " + " | ".join(padded[: len(header)]) + " |")
    return "\n".join(lines)


def pdf_to_markdown(path: Path) -> str:
    """Extract PDF text using pypdf/pypdf2 if available, else minimal raw-stream fallback."""
    try:
        import pypdf

        reader = pypdf.PdfReader(str(path))
        return "\n\n".join((p.extract_text() or "").strip() for p in reader.pages if (p.extract_text() or "").strip())
    except ImportError:
        raw = path.read_bytes().decode("latin-1", errors="ignore")
        import re

        chunks = re.findall(r"\(([^()]{2,})\)\s*Tj", raw)
        return "\n\n".join(chunks)


def normalize_folder(src_dir: Path, out_dir: Path) -> list[Path]:
    """Deterministically normalize Office/CSV/PDF/MD files under `src_dir` into `.md` files in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    converters = {
        ".docx": docx_to_markdown,
        ".xlsx": xlsx_to_markdown,
        ".pptx": pptx_to_markdown,
        ".csv": csv_to_markdown,
        ".pdf": pdf_to_markdown,
    }
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        rel = p.relative_to(src_dir)
        ext = p.suffix.lower()
        target = (out_dir / rel).with_suffix(".md")
        target.parent.mkdir(parents=True, exist_ok=True)
        if ext in (".md", ".txt"):
            body = p.read_text(encoding="utf-8", errors="replace")
        elif ext in converters:
            body = f"---\nsource_file: {rel}\nformat: {ext.lstrip('.')}\n---\n\n" + converters[ext](p)
        else:
            continue
        target.write_text(body.strip() + "\n", encoding="utf-8")
        written.append(target)
    return written
