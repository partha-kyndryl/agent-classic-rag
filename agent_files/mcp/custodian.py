"""Shared MCP server implementation for a knowledge custodian.

One instance of this is parameterised per custodian (knowledge_base, reports, incidents)
and run as a stdio subprocess by the coordinator. The custodian's root is a single folder
under the work corpus; every path is resolved and checked against that root before use, so
one custodian can never read another's files and nothing outside the root is reachable.
"""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from common.corpus import paragraphs

FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n?", re.DOTALL)
HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


def resolve_doc_path(root: Path, doc_id: str) -> Path:
    root = Path(root).resolve()
    candidate = root / f"{doc_id}.md"
    try:
        resolved = candidate.resolve()
    except OSError:
        raise ValueError(f"unknown doc_id: {doc_id!r}")
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"doc_id outside root: {doc_id!r}")
    if not resolved.is_file():
        raise ValueError(f"unknown doc_id: {doc_id!r}")
    return resolved


def _iter_docs(root: Path):
    root = Path(root).resolve()
    return (p for p in sorted(root.rglob("*.md")) if p.is_file())


def describe(root: Path, custodian: str) -> dict:
    docs = list(_iter_docs(root))
    newest = max((p.stat().st_mtime for p in docs), default=None)
    return {
        "custodian": custodian,
        "doc_count": len(docs),
        "format_notes": "Markdown documents, paragraphs separated by blank lines; "
                         "some have YAML frontmatter between --- lines.",
        "newest_mtime": newest,
    }


def list_documents(root: Path, offset: int = 0, limit: int = 50, name_contains: str = None) -> list:
    docs = list(_iter_docs(root))
    if name_contains:
        needle = name_contains.lower()
        docs = [p for p in docs if needle in p.stem.lower()]
    page = docs[offset: offset + limit]
    return [{"doc_id": p.stem, "filename": p.name} for p in page]


def _centred_snippet(text: str, regex, limit: int = 160) -> str:
    m = regex.search(text)
    center = (m.start() + m.end()) // 2
    lo = max(0, center - limit // 2)
    hi = min(len(text), lo + limit)
    lo = max(0, hi - limit)
    return text[lo:hi]


def _load_catalog(path):
    if path is None:
        return {}
    entries = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            entries[entry["doc_id"]] = entry
    return entries


def _catalog_annotation(entry):
    if not entry:
        return ""
    fields = []
    for key, value in entry.get("fields", {}).items():
        value = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
        if len(value) <= 80:
            fields.append(f"{key}: {value}")
    suffix = f" [{'; '.join(fields)}]" if fields else ""
    return f" — {entry['description']}{suffix}"


def search(root: Path, pattern: str, max_results: int = 20, context_lines: int = 1,
           compact: bool = False, catalog_path=None) -> list | dict:
    root = Path(root).resolve()
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        raise ValueError(f"bad pattern: {e}")
    if compact:
        max_results = min(max_results, 10)

    catalog_entries = _load_catalog(catalog_path)
    matched_files = []
    seen = set()
    rg = subprocess.run(
        ["rg", "--json", "-i", "-e", pattern, "--glob", "*.md", str(root)],
        capture_output=True, text=True,
    )
    for line in rg.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "match":
            path = Path(event["data"]["path"]["text"])
            if path not in seen:
                seen.add(path)
                matched_files.append(path)

    for p in _iter_docs(root):  # filenames, independent of rg's content match
        if p not in seen and regex.search(p.stem):
            seen.add(p)
            matched_files.append(p)

    catalog_matches = {Path(root) / f"{doc_id}.md" for doc_id, entry in catalog_entries.items()
                       if regex.search(entry.get("description", "")) or any(
                           regex.search(", ".join(map(str, value)) if isinstance(value, list)
                                        else str(value))
                           for value in entry.get("fields", {}).values())}
    for path in sorted(catalog_matches):
        if path not in seen:
            seen.add(path)
            matched_files.append(path)
    if catalog_path is not None:
        matched_files.sort(key=lambda p: (p not in catalog_matches, str(p)))
    results = []
    total_hits = 0
    annotated_docs = set()
    for path in matched_files:
        doc_id = path.stem
        # Same paragraphs() used by read_document, so paragraph indices can never diverge.
        doc_catalog = catalog_entries.get(doc_id)
        catalog_match = path in catalog_matches
        emitted = False
        for idx, para in enumerate(paragraphs(path.read_text(errors="replace"))):
            if not regex.search(para):
                continue
            total_hits += 1
            if len(results) >= max_results:
                continue
            if compact:
                snippet = _centred_snippet(para, regex)
            else:
                lines = para.split("\n")
                match_line = next((i for i, ln in enumerate(lines) if regex.search(ln)), 0)
                lo = max(0, match_line - context_lines)
                hi = min(len(lines), match_line + context_lines + 1)
                snippet = "\n".join(lines[lo:hi])
            if doc_catalog and doc_id not in annotated_docs:
                snippet += _catalog_annotation(doc_catalog)
                annotated_docs.add(doc_id)
            results.append({"doc_id": doc_id, "paragraph": idx, "snippet": snippet})
            emitted = True
        if catalog_match and not emitted:
            total_hits += 1
            if len(results) < max_results:
                results.append({"doc_id": doc_id, "paragraph": 0,
                                "snippet": _catalog_annotation(doc_catalog).lstrip(" —")})

    if compact:
        response = {"total_hits": total_hits, "hits": results}
        if total_hits > len(results):
            response["hint"] = "narrow the pattern"
        return response
    return results


def read_document(root: Path, doc_id: str, start_paragraph: int = 0, end_paragraph: int = None,
                   compact: bool = False, read_cap_chars: int = 12000) -> list:
    path = resolve_doc_path(root, doc_id)
    paras = paragraphs(path.read_text(errors="replace"))
    sliced = paras[start_paragraph:end_paragraph]
    labeled = [f"[{doc_id}#p{start_paragraph + i}] {p}" for i, p in enumerate(sliced)]
    if not compact:
        return labeled

    capped, total = [], 0
    for i, line in enumerate(labeled):
        if capped and total + len(line) > read_cap_chars:
            capped.append(f"[more: start_paragraph={start_paragraph + i}]")
            return capped
        capped.append(line)
        total += len(line)
    return capped


def get_metadata(root: Path, doc_id: str, catalog_path=None) -> dict:
    path = resolve_doc_path(root, doc_id)
    data = path.read_bytes()
    text = data.decode("utf-8", errors="replace")
    frontmatter = {}
    m = FRONTMATTER_RE.match(text)
    if m:
        try:
            frontmatter = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError:
            frontmatter = {}
    heading = HEADING_RE.search(text)
    stat = path.stat()
    metadata = {
        "doc_id": doc_id,
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "sha256": hashlib.sha256(data).hexdigest(),
        "frontmatter": frontmatter,
        "first_heading": heading.group(1).strip() if heading else None,
    }
    catalog_entry = _load_catalog(catalog_path).get(doc_id)
    if catalog_entry is not None:
        metadata["catalog"] = catalog_entry
    return metadata


def build_server(custodian: str, root: Path, compact: bool = False, catalog_path=None) -> MCPServer:
    root = Path(root)
    server = MCPServer(custodian)

    @server.tool(name="describe")
    def tool_describe() -> dict:
        """Return this custodian's name, document count, format notes, and newest mtime."""
        return describe(root, custodian)

    @server.tool(name="list_documents")
    def tool_list_documents(offset: int = 0, limit: int = 50, name_contains: str = None) -> list:
        """List documents as {doc_id, filename}, sorted by filename.

        offset/limit page through the list; name_contains filters to doc_ids containing
        that substring, case-insensitive.
        """
        return list_documents(root, offset, limit, name_contains)

    @server.tool(name="search")
    def tool_search(pattern: str, max_results: int = (10 if compact else 20),
                     context_lines: int = 1) -> list | dict:
        """Search document contents and filenames with a case-insensitive regex.

        Returns up to max_results matches as {doc_id, paragraph, snippet}, where paragraph
        is the 0-based paragraph index and snippet includes context_lines lines of context
        around the matched line. In compact mode, returns {total_hits, hits: [...]} instead,
        with snippet capped to 160 chars centred on the match (context_lines is ignored) and
        max_results capped at 10 regardless of the requested value; if total_hits exceeds the
        hits returned, a "hint": "narrow the pattern" field is added instead of paging - narrow
        the pattern rather than raising max_results.
        Snippets are for discovery only, not evidence - read the document to confirm a match.
        """
        try:
            return search(root, pattern, max_results, context_lines, compact=compact,
                          catalog_path=catalog_path)
        except ValueError as e:
            raise ToolError(str(e))

    @server.tool(name="read_document")
    def tool_read_document(doc_id: str, start_paragraph: int = 0, end_paragraph: int = None) -> list:
        """Return a document's paragraphs, each labelled "[doc_id#pN]" with N 0-based.

        start_paragraph/end_paragraph (end exclusive) select a slice of paragraphs;
        by default the whole document is returned. In compact mode, a single call returns
        at most 12,000 chars of whole paragraphs; when truncated, the last line is
        "[more: start_paragraph=K]" - call again with that start_paragraph to continue.
        """
        try:
            return read_document(root, doc_id, start_paragraph, end_paragraph, compact=compact)
        except ValueError as e:
            raise ToolError(str(e))

    @server.tool(name="get_metadata")
    def tool_get_metadata(doc_id: str) -> dict:
        """Return a document's doc_id, size, mtime, sha256, YAML frontmatter, and first heading."""
        try:
            return get_metadata(root, doc_id, catalog_path=catalog_path)
        except ValueError as e:
            raise ToolError(str(e))

    return server


def main(custodian: str, argv: list) -> None:
    compact = "--compact" in argv
    catalog_path = None
    if "--catalog" in argv:
        i = argv.index("--catalog")
        catalog_path = argv[i + 1]
        del argv[i:i + 2]
    root = next(a for a in argv if a != "--compact")
    build_server(custodian, Path(root), compact=compact, catalog_path=catalog_path).run(transport="stdio")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
