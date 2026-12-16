import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import ZipFile

import faiss
import fcntl
import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from classic_rag.chunking import Chunk
from common.config import ROOT


@dataclass(frozen=True)
class Rung:
    index_name: str
    chunk_tokens: int
    overlap: float
    top_k: int
    rrf_k: int
    rerank_candidates: int
    evidence_tokens: int
    max_subqueries: int
    bm25: bool = False
    rerank: bool = False
    contextual: bool = False
    parents: bool = False
    decompose: bool = False
    guides: bool = False
    workers: int = 8


def rung_config(rung):
    settings = yaml.safe_load(Path(__file__).with_name("rungs.yaml").read_text())
    return Rung(**(settings["defaults"] | settings["rungs"][rung]))


def digest(text):
    return sha256(text.encode()).hexdigest()


def snapshot_path(cfg, settings):
    return ROOT / cfg["paths"]["runs"] / "tyson" / settings.index_name / "index.zip"


@contextmanager
def index_writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def embed(llm, cfg, texts, purpose, operation, workers=1):
    """Embed in input order and collect the exact usage rows for these batches."""
    if not texts:
        return [], 0
    size = len(texts)
    count = min(workers, size)
    batches = [texts[i * size // count:(i + 1) * size // count] for i in range(count)]
    tags = [f"tyson:{purpose}:{uuid4().hex}" for _ in batches]
    batch_tags = set(tags)
    path = ROOT / cfg["budget"]["spend_log"]
    offset = path.stat().st_size if path.exists() else 0
    tokens = 0

    def embed_batch(batch, tag):
        return llm.embed(batch, purpose=tag)

    try:
        if count == 1:
            vectors = embed_batch(batches[0], tags[0])
        else:
            with ThreadPoolExecutor(max_workers=count) as pool:
                vectors = [vector for batch in pool.map(embed_batch, batches, tags) for vector in batch]
    finally:
        if path.exists():
            with path.open("rb") as log:
                log.seek(offset)
                for line in log:
                    if line.endswith(b"\n"):
                        row = json.loads(line)
                        if row["purpose"] in batch_tags:
                            tokens += row["tokens"]
                            operation.cost_usd += row["cost"]
    return vectors, tokens


def normalize(vectors):
    matrix = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(matrix)
    return matrix


def empty_dense(dimension=1024):
    return faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))


def tokenize(text):
    return re.findall(r"\w+", text.casefold())


class LexicalIndex:
    """Maintain term counts by chunk and let BM25Okapi compute IDF and scores."""

    def __init__(self, terms=None, frequencies=None):
        self.terms = terms if terms is not None else {}
        self.frequencies = Counter(frequencies or {})
        self.scorer = None

    def update(self, removed, added):
        for chunk_id in removed:
            self.frequencies.subtract(self.terms.pop(chunk_id).keys())
        self.frequencies += Counter()  # Drop terms with no remaining documents.
        for chunk_id, chunk in added.items():
            self.terms[chunk_id] = Counter(tokenize(chunk.search_text))
            self.frequencies.update(self.terms[chunk_id].keys())

    def prepare(self):
        if not self.frequencies:
            self.scorer = None
            return
        # Reuse rank-bm25 scoring without tokenizing unchanged chunks again.
        lengths = [sum(counts.values()) for counts in self.terms.values()]
        self.restore(lengths, {})
        self.scorer._calc_idf(self.frequencies)

    def restore(self, lengths, idf):
        if not lengths:
            return
        # rank-bm25 has no constructor for precomputed state. Use its default
        # parameters and attach the persisted corpus statistics.
        scorer = BM25Okapi([[""]])
        scorer.doc_freqs = list(self.terms.values())
        scorer.doc_len = lengths
        scorer.corpus_size = len(lengths)
        scorer.avgdl = sum(lengths) / len(lengths)
        scorer.idf = idf
        self.scorer = scorer


@dataclass
class Index:
    manifest: dict
    chunks: dict[int, Chunk]
    dense: object
    lexical: LexicalIndex | None

    @classmethod
    def load(cls, path):
        with ZipFile(path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            chunks = {int(key): Chunk(**value)
                      for key, value in json.loads(archive.read("chunks.json")).items()}
            dense = faiss.deserialize_index(np.frombuffer(archive.read("index.faiss"), dtype=np.uint8))
            lexical = None
            if "bm25.json" in archive.namelist():
                data = json.loads(archive.read("bm25.json"))
                lexical = LexicalIndex({int(key): value for key, value in data["terms"].items()},
                                       data["frequencies"])
                lexical.restore(data["lengths"], data["idf"])
        return cls(manifest, chunks, dense, lexical)

    def save(self, path):
        # Publish the manifest and all retrieval artifacts as one snapshot.
        with atomic_file(path) as temporary, ZipFile(temporary, "w") as archive:
            archive.writestr("manifest.json", json.dumps(self.manifest))
            archive.writestr("chunks.json", json.dumps({k: asdict(c) for k, c in self.chunks.items()}))
            archive.writestr("index.faiss", faiss.serialize_index(self.dense).tobytes())
            if self.lexical is not None:
                scorer = self.lexical.scorer
                archive.writestr("bm25.json", json.dumps({
                    "terms": self.lexical.terms, "frequencies": self.lexical.frequencies,
                    "lengths": scorer.doc_len if scorer else [],
                    "idf": scorer.idf if scorer else {},
                }))


def read_manifest(path):
    if path.exists():
        with ZipFile(path) as archive:
            return json.loads(archive.read("manifest.json"))
    return None
