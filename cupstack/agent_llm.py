"""Model client for the agent-only baselines: one structured-output call, with usage accounting.

Uses the Responses API with a strict JSON schema,
through the same dependency-free HTTP helper. Every call returns the parsed JSON reply and a
`CallRecord` holding latency and token counts, so episodes can later be compared on latency
and on success per unit API cost. No prices are stored here: only tokens.
"""
from dataclasses import asdict, dataclass, field
import json
import os
import statistics
import time

from .decisions import DecisionError, post_json

EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")   # model-dependent support


def _output_text(response):
    """The text of a Responses API reply (raises DecisionError on a refusal or no text)."""
    if isinstance(response.get("output_text"), str):
        return response["output_text"]
    for item in response.get("output", []):
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    return part["text"]
                if part.get("type") == "refusal":
                    raise DecisionError("Model refused")
    raise DecisionError("Model returned no text output")


@dataclass
class CallRecord:
    model: str
    api_latency_s: float            # wall time of the call including any retries
    attempts: int = 1
    response_id: str | None = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0     # part of input_tokens; billed at the cache-write rate
    output_tokens: int = 0
    reasoning_tokens: int = 0       # part of output_tokens
    usage: dict = field(default_factory=dict)   # raw usage object as returned

    def to_dict(self):
        return asdict(self)


def token_counts(usage):
    usage = usage or {}
    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "cached_input_tokens": int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0),
        "cache_write_tokens": int((usage.get("input_tokens_details") or {}).get("cache_write_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "reasoning_tokens": int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0),
    }


def summarise(records):
    """Episode totals over a list of CallRecord."""
    lat = [r.api_latency_s for r in records]
    out = {"calls": len(records), "models": sorted({r.model for r in records})}
    for key in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens",
                "reasoning_tokens"):
        out[key] = sum(getattr(r, key) for r in records)
    out["latency_total_s"] = round(sum(lat), 4)
    out["latency_median_s"] = round(statistics.median(lat), 4) if lat else None
    out["latency_max_s"] = round(max(lat), 4) if lat else None
    return out


def _retryable(exc):
    text = str(exc)
    return "request failed" in text or any(f"HTTP {code}" in text for code in (429, 500, 502, 503, 504))


class ResponsesLLM:
    """`complete_json(prompt, schema_name, schema)` -> (reply dict, CallRecord)."""

    def __init__(self, model="gpt-6-luna", api_key=None, timeout=180.0, retries=2,
                 reasoning_effort=None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise DecisionError("Set OPENAI_API_KEY before running the agent baselines")
        if reasoning_effort is not None and reasoning_effort not in EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {EFFORTS}")
        self.model, self.timeout, self.retries = model, timeout, retries
        self.reasoning_effort = reasoning_effort

    def _payload(self, prompt, schema_name, schema):
        payload = {"model": self.model, "input": [{"role": "user", "content": prompt}],
                   "text": {"format": {"type": "json_schema", "name": schema_name,
                                       "strict": True, "schema": schema}}}
        if self.reasoning_effort is not None:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        return payload

    def complete_json(self, prompt, schema_name, schema):
        payload = self._payload(prompt, schema_name, schema)
        t0 = time.perf_counter()
        attempts = 0
        while True:
            attempts += 1
            try:
                response, _ = post_json("responses", payload, self.api_key, self.timeout)
                break
            except DecisionError as exc:
                if attempts > self.retries or not _retryable(exc):
                    raise
                time.sleep(2.0 * attempts)
        latency = time.perf_counter() - t0
        try:
            reply = json.loads(_output_text(response))
        except ValueError as exc:
            raise DecisionError(f"Agent reply is not valid JSON: {exc}") from exc
        if not isinstance(reply, dict):
            raise DecisionError("Agent reply is not a JSON object")
        usage = response.get("usage") or {}
        return reply, CallRecord(self.model, latency, attempts, response.get("id"),
                                 usage=usage, **token_counts(usage))


class ScriptedLLM:
    """Offline stand-in: returns prepared replies in order (dicts, or callables of the prompt).
    Used by the tests and by `agent_stack --replay`."""

    def __init__(self, replies, model="scripted"):
        self.replies, self.model, self.prompts = list(replies), model, []

    def complete_json(self, prompt, schema_name, schema):
        self.prompts.append(prompt)
        if not self.replies:
            raise DecisionError("Scripted replies exhausted")
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply(prompt)
        return json.loads(json.dumps(reply)), CallRecord(self.model, 0.0)
