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


def search(root: Path, pattern: str, max_results: int = 20, context_lines: int = 1) -> list:
    root = Path(root).resolve()
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        raise ValueError(f"bad pattern: {e}")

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

    results = []
    for path in matched_files:
        if len(results) >= max_results:
            break
        doc_id = path.stem
        # Same paragraphs() used by read_document, so paragraph indices can never diverge.
        for idx, para in enumerate(paragraphs(path.read_text(errors="replace"))):
            if len(results) >= max_results:
                break
            if not regex.search(para):
                continue
            lines = para.split("\n")
            match_line = next((i for i, ln in enumerate(lines) if regex.search(ln)), 0)
            lo = max(0, match_line - context_lines)
            hi = min(len(lines), match_line + context_lines + 1)
            results.append({"doc_id": doc_id, "paragraph": idx, "snippet": "\n".join(lines[lo:hi])})
    return results


def read_document(root: Path, doc_id: str, start_paragraph: int = 0, end_paragraph: int = None) -> list:
    path = resolve_doc_path(root, doc_id)
    paras = paragraphs(path.read_text(errors="replace"))
    sliced = paras[start_paragraph:end_paragraph]
    return [f"[{doc_id}#p{start_paragraph + i}] {p}" for i, p in enumerate(sliced)]


def get_metadata(root: Path, doc_id: str) -> dict:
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
    return {
        "doc_id": doc_id,
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "sha256": hashlib.sha256(data).hexdigest(),
        "frontmatter": frontmatter,
        "first_heading": heading.group(1).strip() if heading else None,
    }


def build_server(custodian: str, root: Path) -> MCPServer:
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
    def tool_search(pattern: str, max_results: int = 20, context_lines: int = 1) -> list:
        """Search document contents and filenames with a case-insensitive regex.

        Returns up to max_results matches as {doc_id, paragraph, snippet}, where paragraph
        is the 0-based paragraph index and snippet includes context_lines lines of context
        around the matched line.
        """
        try:
            return search(root, pattern, max_results, context_lines)
        except ValueError as e:
            raise ToolError(str(e))

    @server.tool(name="read_document")
    def tool_read_document(doc_id: str, start_paragraph: int = 0, end_paragraph: int = None) -> list:
        """Return a document's paragraphs, each labelled "[doc_id#pN]" with N 0-based.

        start_paragraph/end_paragraph (end exclusive) select a slice of paragraphs;
        by default the whole document is returned.
        """
        try:
            return read_document(root, doc_id, start_paragraph, end_paragraph)
        except ValueError as e:
            raise ToolError(str(e))

    @server.tool(name="get_metadata")
    def tool_get_metadata(doc_id: str) -> dict:
        """Return a document's doc_id, size, mtime, sha256, YAML frontmatter, and first heading."""
        try:
            return get_metadata(root, doc_id)
        except ValueError as e:
            raise ToolError(str(e))

    return server


def main(custodian: str, root: str) -> None:
    build_server(custodian, Path(root)).run(transport="stdio")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
