import json
import re

from common.records import CITATION_RE

ANSWER_RULES = """Answer using only the evidence you were given; do not use outside knowledge.
Reply with JSON exactly in this form: {"answer": <answer>, "citations": ["doc_id#pN", ...]}
Every citation must be a paragraph pointer in the form doc_id#pN.
If the evidence is insufficient to answer, reply with exactly: INSUFFICIENT_EVIDENCE
When the answer is a list of items, make "answer" a JSON array of the items only.
"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_answer(text: str):
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    if cleaned == "INSUFFICIENT_EVIDENCE":
        return "INSUFFICIENT_EVIDENCE", [], True
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return text, [], False
    if not isinstance(data, dict):
        return text, [], False
    answer = data.get("answer")
    abstained = answer == "INSUFFICIENT_EVIDENCE"
    if abstained:
        return answer, [], True
    raw_citations = data.get("citations")
    citations = [citation for citation in raw_citations
                 if isinstance(citation, str) and CITATION_RE.match(citation)] \
        if isinstance(raw_citations, list) else []
    return answer, citations, abstained
