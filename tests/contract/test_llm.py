import pytest

from common.llm import LLM, BudgetExceeded

from .conftest import FakeBedrock

MSG = [{"role": "user", "content": [{"text": "hi"}]}]


def test_cost_is_metered_and_persisted_across_instances(cfg, fake):
    r = LLM(cfg, client=fake).converse("answer", MSG, purpose="tyson:answer")
    # gpt-oss-120b: 1000 in * 0.15/1M + 100 out * 0.60/1M
    assert r.cost_usd == pytest.approx(0.00021)
    assert (r.text, r.input_tokens, r.output_tokens) == ("ok", 1000, 100)
    assert r.latency_s >= 0 and r.raw["stopReason"] == "end_turn"
    assert LLM(cfg, client=FakeBedrock()).spent_usd() == pytest.approx(0.00021)


def test_budget_stops_before_the_call(cfg, fake):
    cfg["budget"]["hard_stop_usd"] = 0.0001  # one max_tokens=2048 call projects > this
    with pytest.raises(BudgetExceeded):
        LLM(cfg, client=fake).converse("answer", MSG, purpose="x")
    assert fake.calls == []


def test_only_allowed_models_and_inference_settings(cfg, fake):
    llm = LLM(cfg, client=fake)
    with pytest.raises(ValueError):
        llm.converse("mistral.mistral-large-3-675b-instruct", MSG, purpose="x")
    assert fake.calls == []
    llm.converse("answer", MSG, purpose="x", tools=[{"toolSpec": {"name": "t"}}])
    kw = fake.calls[0]
    assert kw["modelId"] == "openai.gpt-oss-120b-1:0"
    assert kw["inferenceConfig"]["temperature"] == 0
    assert kw["toolConfig"] == {"tools": [{"toolSpec": {"name": "t"}}]}


def test_retries_are_capped(cfg):
    flaky = FakeBedrock(fail=10)
    with pytest.raises(Exception):
        LLM(cfg, client=flaky, retry_sleep_s=0).converse("answer", MSG, purpose="x")
    assert len(flaky.calls) == cfg["inference"]["max_retries"] + 1


def test_embed_meters_titan(cfg, fake):
    llm = LLM(cfg, client=fake)
    vecs = llm.embed(["a", "b"], purpose="tyson:index")
    assert vecs == [[0.1, 0.2], [0.1, 0.2]]
    assert llm.spent_usd() == pytest.approx(20 * 0.02 / 1e6)


def test_embed_retries_throttling_and_respects_budget(cfg):
    flaky = FakeBedrock(fail=1)
    assert LLM(cfg, client=flaky, retry_sleep_s=0).embed(["a"], purpose="x") == [[0.1, 0.2]]
    assert len(flaky.calls) == 2
    cfg["budget"]["hard_stop_usd"] = 0.0
    fresh = FakeBedrock()
    with pytest.raises(BudgetExceeded):
        LLM(cfg, client=fresh).embed(["a"], purpose="x")
    assert fresh.calls == []


def test_bedrock_client_waits_the_configured_read_timeout(cfg, monkeypatch):
    # gpt-oss writes its reasoning into the output; long answers outlast botocore's 60 s default.
    import boto3
    seen = {}

    class Session:
        def __init__(self, profile_name):
            pass

        def client(self, service, region_name, config):
            seen["read_timeout"] = config.read_timeout
            return object()

    monkeypatch.setattr(boto3, "Session", Session)
    cfg["aws"]["read_timeout_s"] = 321
    LLM(cfg).client
    assert seen["read_timeout"] == 321


def test_prompt_cache_tokens_are_counted_and_priced(cfg):
    cached = FakeBedrock(in_tok=100, out_tok=10)
    cached.converse = lambda **kw: (cached.calls.append(kw) or {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "usage": {"inputTokens": 100, "cacheReadInputTokens": 1000, "cacheWriteInputTokens": 200,
                  "outputTokens": 10},
        "stopReason": "end_turn"})
    r = LLM(cfg, client=cached).converse("us.openai.gpt-6.2-sol", MSG, purpose="x")
    # 100*2.20 + 1000*0.11 + 200*2.75 + 10*11.00, per 1M
    assert r.cost_usd == pytest.approx(0.00099)
    assert r.input_tokens == 1300
    assert (r.cache_read_tokens, r.cache_write_tokens) == (1000, 200)


def test_model_options_shape_the_request(cfg, fake):
    LLM(cfg, client=fake).converse("us.openai.gpt-6.2-sol", MSG, purpose="x")
    kw = fake.calls[0]
    assert "temperature" not in kw["inferenceConfig"]
    assert kw["additionalModelRequestFields"] == {"reasoning": {"effort": "medium"}}


def test_encrypted_reasoning_bytes_can_be_sent_back(cfg, fake):
    # gpt-6 models return part of their reasoning as opaque bytes; it must round-trip.
    turn = {"role": "assistant", "content": [{"reasoningContent": {"redactedContent": b"\x00\x01"}}]}
    LLM(cfg, client=fake).converse("answer", MSG + [turn] + MSG, purpose="x")
    assert fake.calls[0]["messages"][1] == turn


def test_model_default_output_limit_applies_only_when_the_call_sets_none(cfg, fake):
    llm = LLM(cfg, client=fake)
    llm.converse("us.openai.gpt-6.2-sol", MSG, purpose="x")
    llm.converse("us.openai.gpt-6.2-sol", MSG, max_tokens=100, purpose="x")
    llm.converse("answer", MSG, purpose="x")
    assert [c["inferenceConfig"]["maxTokens"] for c in fake.calls] == [8192, 100, 2048]


def test_a_transient_model_error_is_retried(cfg):
    class ModelError(FakeBedrock):
        def invoke_model(self, **kw):
            if not self.calls:
                self.calls.append(kw)
                raise type("ModelErrorException", (Exception,), {})("unexpected error, try again")
            return super().invoke_model(**kw)

    flaky = ModelError()
    assert LLM(cfg, client=flaky, retry_sleep_s=0).embed(["a"], purpose="x") == [[0.1, 0.2]]
    assert len(flaky.calls) == 2
