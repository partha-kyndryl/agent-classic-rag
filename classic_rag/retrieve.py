import json
import re
from collections import defaultdict

from classic_rag.index import normalize, tokenize


def json_list(text):
    cleaned = re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", text.strip())
    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        return []
    return result if isinstance(result, list) else []


def rrf(rankings, k):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            scores[chunk_id] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def dense_search(index, vector, limit):
    if not index.dense.ntotal:
        return []
    scores, ids = index.dense.search(normalize([vector]), min(limit, index.dense.ntotal))
    return [(int(key), float(score)) for key, score in zip(ids[0], scores[0])]


def bm25_search(index, query, limit):
    if index.scorer is None:
        return []
    terms = tokenize(query)
    scores = index.scorer.get_scores(terms)
    matching = [
        (key, float(score)) for (key, counts), score in zip(index.terms.items(), scores)
        if any(term in counts for term in terms)
    ]
    return sorted(matching, key=lambda pair: (-pair[1], pair[0]))[:limit]


def parse_rerank(text, candidates):
    """Use valid unique IDs first and keep fused order for omitted candidates."""
    by_id = {str(key): key for key in candidates}
    ordered = dict.fromkeys(by_id[str(item)] for item in json_list(text)
                            if type(item) in (int, str) and str(item) in by_id)
    return list(dict.fromkeys([*ordered, *candidates]))


def rerank_prompt(query, candidates, index):
    excerpts = [
        {"chunk_id": str(key), "text": index.chunks[key].text} for key, _ in candidates
    ]
    return (
        "Rank the excerpts by relevance to the question. Return only a JSON array of "
        "chunk IDs (strings), most relevant first. Use only the IDs provided.\n\n"
        f"Question: {query}\n\nExcerpts:\n{json.dumps(excerpts, ensure_ascii=False)}"
    )


def merge_by_best_rank(rankings):
    best = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            best[key] = min(rank, best.get(key, rank))
    return sorted(best, key=best.__getitem__)
