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


def parse_answer(text: str, normalize=None):
    """normalize, if given, rewrites each raw citation before it is validated."""
    try:
        cleaned = _FENCE_RE.sub("", text.strip()).strip()
        if cleaned == "INSUFFICIENT_EVIDENCE":
            return "INSUFFICIENT_EVIDENCE", [], True

        def result(data):
            answer = data["answer"]
            if answer == "INSUFFICIENT_EVIDENCE":
                return answer, [], True
            raw_citations = data.get("citations")
            if isinstance(raw_citations, list) and normalize is not None:
                raw_citations = [normalize(c) if isinstance(c, str) else c for c in raw_citations]
            citations = [citation for citation in raw_citations
                         if isinstance(citation, str) and CITATION_RE.match(citation)] \
                if isinstance(raw_citations, list) else []
            return answer, citations, False

        try:
            data = json.loads(cleaned)
        except (ValueError, TypeError):
            data = None
        if isinstance(data, dict) and "answer" in data:
            return result(data)

        decoder = json.JSONDecoder()
        starts = list(re.finditer(r'\{\s*"answer"\s*:', cleaned))
        for candidate in reversed(starts):
            try:
                data, _ = decoder.raw_decode(cleaned, candidate.start())
            except (ValueError, TypeError):
                continue
            if isinstance(data, dict) and "answer" in data:
                return result(data)
        if cleaned.endswith("INSUFFICIENT_EVIDENCE"):
            return "INSUFFICIENT_EVIDENCE", [], True
    except Exception:
        pass
    return text, [], False
