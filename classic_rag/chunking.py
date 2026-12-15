from dataclasses import dataclass

from common.corpus import paragraphs


@dataclass
class Chunk:
    doc_id: str
    custodian: str
    p_start: int
    p_end: int
    parts: list[tuple[int, str]]
    context: str = ""

    @property
    def text(self):
        return "\n\n".join(text for _, text in self.parts)

    @property
    def search_text(self):
        return f"{self.context}\n\n{self.text}" if self.context else self.text


def chunk_document(doc_id, custodian, text, chunk_tokens, overlap):
    """Pack consecutive paragraphs with inclusive, zero-based citation ranges."""
    limit = chunk_tokens * 4
    target = limit * overlap
    parts = [
        (number, paragraph[offset:offset + limit])
        for number, paragraph in enumerate(paragraphs(text))
        for offset in range(0, len(paragraph), limit)
    ]
    chunks = []
    start = 0
    while start < len(parts):
        end = start
        length = 0
        while end < len(parts):
            size = len(parts[end][1]) + (2 if end > start else 0)
            if length + size > limit:
                break
            length += size
            end += 1

        selected = parts[start:end]
        chunks.append(Chunk(doc_id, custodian, selected[0][0], selected[-1][0], selected))
        if end == len(parts):
            break

        # Retain at least one paragraph when it fits, then approach the target.
        next_start = end
        suffix = 0
        for i in range(end - 1, start, -1):
            size = len(parts[i][1]) + 2
            if not target or suffix + size + len(parts[end][1]) > limit:
                break
            if suffix and abs(suffix + size - target) >= abs(suffix - target):
                break
            suffix += size
            next_start = i
        start = next_start
    return chunks
