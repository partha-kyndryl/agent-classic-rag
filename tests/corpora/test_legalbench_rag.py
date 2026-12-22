import json
from pathlib import Path

import pytest

from corpora import legalbench_rag


def fixture(raw):
    (raw / 'benchmarks').mkdir(parents=True)
    (raw / 'corpus' / 'cuad').mkdir(parents=True)
    for name in ('a', 'b'):
        (raw / 'corpus' / 'cuad' / f'{name}.txt').write_text(f'{name} document')
    for subset in legalbench_rag.SUBSETS:
        tests = ([{'query': 'Question?', 'snippets': [
            {'file_path': 'cuad/a.txt', 'answer': 'First sentence.'},
            {'file_path': 'cuad/b.txt', 'answer': 'Second sentence.'}]}] if subset == 'cuad' else [])
        (raw / 'benchmarks' / f'{subset}.json').write_text(json.dumps({'tests': tests}))


def test_documents_and_evidence(tmp_path):
    raw, out = tmp_path / 'raw', tmp_path / 'out'
    fixture(raw)
    legalbench_rag.build(raw, out)
    files = list((out / 'corpus').rglob('*.md'))
    ids = {p.stem for p in files}
    assert len(ids) == len(files) == 2
    packet = json.loads((out / 'golden_packets.jsonl').read_text())
    assert [f['required_evidence'] for f in packet['required_facts']] == [['cuad-a'], ['cuad-b']]
    assert all(e in ids for f in packet['required_facts'] for e in f['required_evidence'])


def test_missing_document_fails(tmp_path):
    raw = tmp_path / 'raw'
    fixture(raw)
    (raw / 'corpus' / 'cuad' / 'a.txt').unlink()
    with pytest.raises(FileNotFoundError):
        legalbench_rag.build(raw, tmp_path / 'out')
