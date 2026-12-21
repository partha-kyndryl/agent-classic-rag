from types import SimpleNamespace
import pytest
from analysis.workbook import stage_split


def test_holyfield_stage_split():
    record = SimpleNamespace(system='holyfield', cost_usd=3, latency_s=10)
    trace = {'steps': [{'cost_usd': 2, 'latency_s': 4, 'executions': [{'elapsed_s': 1}]}, {'cost_usd': 1, 'latency_s': 3}]}
    assert stage_split(record, trace, {}) == (2, 7, 1, 3)


def test_tyson_stage_split():
    record = SimpleNamespace(system='tyson', model='m', cost_usd=1, latency_s=10)
    trace = {'raw_response': {'usage': {'inputTokens': 100, 'outputTokens': 50}, 'metrics': {'latencyMs': 2000}}}
    split = stage_split(record, trace, {'m': {'input': 2, 'output': 4}})
    assert split == pytest.approx((0.9996, 8, 0.0004, 2))
