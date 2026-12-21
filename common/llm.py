import json
import time
from dataclasses import dataclass
from typing import Any, Optional

from common.config import ROOT

RETRYABLE = ("Throttling", "ServiceUnavailable", "InternalServer", "ModelTimeout", "ModelError")


class BudgetExceeded(Exception):
    pass


@dataclass
class LLMResult:
    text: str
    raw: Any
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    cache_read_tokens: int = 0   # part of input_tokens, priced at the cache-read rate
    cache_write_tokens: int = 0  # part of input_tokens, priced at the cache-write rate


def _is_retryable(exc: Exception) -> bool:
    name = type(exc).__name__
    code = ""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = response.get("Error", {}).get("Code", "")
    return any(k in name or k in code for k in RETRYABLE)


class LLM:
    def __init__(self, cfg: dict, client=None, retry_sleep_s: Optional[float] = None):
        self.cfg = cfg
        self._client = client
        self.retry_sleep_s = 2.0 if retry_sleep_s is None else retry_sleep_s

    @property
    def client(self):
        if self._client is None:
            import boto3
            from botocore.config import Config

            session = boto3.Session(profile_name=self.cfg["aws"]["profile"])
            self._client = session.client(
                "bedrock-runtime", region_name=self.cfg["aws"]["region"],
                config=Config(read_timeout=self.cfg["aws"]["read_timeout_s"]))
        return self._client

    def _resolve(self, model: str) -> str:
        resolved = self.cfg["models"].get(model, model)
        if resolved not in self.cfg["allowed_models"]:
            raise ValueError(f"model not allowed: {model!r}")
        return resolved

    def spent_usd(self) -> float:
        path = ROOT / self.cfg["budget"]["spend_log"]
        if not path.exists():
            return 0.0
        total = 0.0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    total += json.loads(line)["cost"]
        return total

    def _record_spend(self, model, purpose, tokens, cost):
        path = ROOT / self.cfg["budget"]["spend_log"]
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {"ts": time.time(), "model": model, "purpose": purpose, "tokens": tokens, "cost": cost}
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def _check_budget(self, in_chars, max_tokens, price):
        projected = (self.spent_usd() + (in_chars / 4) * price["input"] / 1e6
                     + max_tokens * price["output"] / 1e6)
        if projected > self.cfg["budget"]["hard_stop_usd"]:
            raise BudgetExceeded(f"projected spend {projected} exceeds hard stop "
                                  f"{self.cfg['budget']['hard_stop_usd']}")

    def _call_with_retry(self, fn):
        max_retries = self.cfg["inference"]["max_retries"]
        sleep_s = self.retry_sleep_s
        attempt = 0
        while True:
            try:
                return fn()
            except Exception as e:
                if attempt >= max_retries or not _is_retryable(e):
                    raise
                if sleep_s:
                    time.sleep(sleep_s)
                sleep_s *= 2
                attempt += 1

    def converse(self, model, messages, system=None, tools=None, max_tokens=None, purpose=None):
        resolved = self._resolve(model)
        price = self.cfg["pricing_per_mtok"][resolved]
        options = self.cfg.get("model_options", {}).get(resolved, {})
        max_tok = (max_tokens or options.get("max_output_tokens")
                   or self.cfg["inference"]["max_output_tokens"])

        in_chars = len(json.dumps({"messages": messages, "system": system, "tools": tools}, default=str))
        self._check_budget(in_chars, max_tok, price)

        inference = {"maxTokens": max_tok}
        if options.get("temperature", True) is not False:
            inference["temperature"] = self.cfg["inference"]["temperature"]
        kwargs = {"modelId": resolved, "messages": messages, "inferenceConfig": inference}
        if "additional_fields" in options:
            kwargs["additionalModelRequestFields"] = options["additional_fields"]
        if system is not None:
            kwargs["system"] = system
        if tools is not None:
            kwargs["toolConfig"] = {"tools": tools}

        start = time.monotonic()
        raw = self._call_with_retry(lambda: self.client.converse(**kwargs))
        latency_s = time.monotonic() - start

        message = raw["output"]["message"]
        text = "".join(b["text"] for b in message["content"] if "text" in b)
        usage = raw["usage"]
        cache_read = usage.get("cacheReadInputTokens", 0)
        cache_write = usage.get("cacheWriteInputTokens", 0)
        input_tokens = usage["inputTokens"] + cache_read + cache_write
        output_tokens = usage["outputTokens"]
        cost = (usage["inputTokens"] * price["input"]
                + cache_read * price.get("cache_read", price["input"])
                + cache_write * price.get("cache_write", price["input"])
                + output_tokens * price["output"]) / 1e6
        self._record_spend(resolved, purpose, input_tokens + output_tokens, cost)

        return LLMResult(text=text, raw=raw, input_tokens=input_tokens, output_tokens=output_tokens,
                          cost_usd=cost, latency_s=latency_s,
                          cache_read_tokens=cache_read, cache_write_tokens=cache_write)

    def embed(self, texts, purpose=None):
        model = self.cfg["models"]["embed"]
        if model not in self.cfg["allowed_models"]:
            raise ValueError(f"model not allowed: {model!r}")
        price = self.cfg["pricing_per_mtok"][model]
        vectors = []
        for text in texts:
            self._check_budget(len(json.dumps(text)), 0, price)
            raw = self._call_with_retry(
                lambda t=text: self.client.invoke_model(modelId=model, body=json.dumps({"inputText": t}))
            )
            payload = json.loads(raw["body"].read())
            vectors.append(payload["embedding"])
            tokens = payload["inputTextTokenCount"]
            cost = tokens * price["input"] / 1e6
            self._record_spend(model, purpose, tokens, cost)
        return vectors
