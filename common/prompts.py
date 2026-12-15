import json
import re

ANSWER_RULES = """Answer using only the evidence you were given; do not use outside knowledge.
Reply with JSON exactly in this form: {"answer": <answer>, "citations": ["doc_id#pN", ...]}
Every citation must be a paragraph pointer in the form doc_id#pN.
If the evidence is insufficient to answer, reply with exactly: INSUFFICIENT_EVIDENCE
"""

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_answer(text: str):
    cleaned = _FENCE_RE.sub("", text.strip()).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return text, [], False
    answer = data.get("answer")
    citations = data.get("citations") or []
    abstained = answer == "INSUFFICIENT_EVIDENCE"
    return answer, citations, abstained
