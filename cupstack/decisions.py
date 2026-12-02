"""Small, synchronous Decisions API adapter; no SDK dependency."""
from dataclasses import dataclass
import json
import math
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class DecisionError(RuntimeError):
    """An API failure or an answer that must not be executed."""


@dataclass
class Decision:
    choice: str
    p_choice: float
    api_confidence: float
    probabilities: dict
    api_latency_s: float
    response_id: str | None = None
    usage: dict | None = None           # raw usage object, when the API returns one


def parse_answer(response, options, latency=0.0):
    """Validate the named answer and retain the two distinct confidence measures."""
    try:
        answers = [a for a in response["answers"] if a.get("name") == "next_action"]
        if len(answers) != 1 or answers[0]["type"] != "choice":
            raise ValueError("missing, duplicate, or refused next_action answer")
        answer = answers[0]
        choice = answer["choice"]
        if choice not in options:
            raise ValueError("choice is outside the offered options")
        rows = answer["probabilities"]
        probabilities = {r["value"]: r["probability"] for r in rows}
        if len(rows) != len(probabilities) or set(probabilities) != set(options):
            raise ValueError("probabilities must cover exactly the offered options")
        confidence = answer["confidence"]
        for value in [*probabilities.values(), confidence]:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("scores must be numeric")
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("scores must be finite and in [0, 1]")
        if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-3):
            raise ValueError("option probabilities do not sum to one")
        return Decision(choice, probabilities[choice], confidence, probabilities,
                        latency, response.get("id"), response.get("usage"))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DecisionError(f"Invalid Decisions response: {exc}") from exc


DEFAULT_TASK_TEXT = (
    "Build the three-cup pyramid using the offered motion primitives. "
    "World coordinates are metres, z up. Finish both base cups before the top. "
    "Arm assignment and cup order are fixed. Use measured cup and hand poses "
    "and previous outcomes to choose the next useful action. For EACH active cup, "
    "approach above it, lower to grasp height, grasp, lift, transport above its "
    "target, lower to release height, release, retreat, and park. History entries "
    "for other cups do not complete steps for the current cup. Rise before "
    "horizontal travel; align before lowering; release only at the target. "
    "After release, retreat then park. Reobserve if state is uncertain. "
    "Minimize unnecessary actions. Primitive ok reports execution status, "
    "not guaranteed physical task success.")


class DecisionsClient:
    accepts_task_text = True

    def __init__(self, api_key=None, model="gpt-6-luna", timeout=30.0):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise DecisionError("Set OPENAI_API_KEY before running the Decisions policy")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self.model, self.timeout = model, timeout

    def next_action(self, observation, options, task_text=None,
                    question="Which offered action should execute next?"):
        payload = {
            "model": self.model,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": task_text or DEFAULT_TASK_TEXT},
                {"type": "input_json", "data": observation},
            ]}],
            "questions": [{
                "type": "choice", "name": "next_action",
                "instructions": question,
                "choices": [{"value": key, "description": description}
                            for key, description in options.items()],
            }],
        }
        response, latency = post_json("decisions", payload, self.api_key, self.timeout)
        return parse_answer(response, options, latency)


def post_json(endpoint, payload, api_key, timeout):
    """POST to https://api.openai.com/v1/<endpoint>; returns (parsed JSON, latency s)."""
    request = Request(f"https://api.openai.com/v1/{endpoint}",
                      data=json.dumps(payload, allow_nan=False).encode(),
                      headers={"Authorization": f"Bearer {api_key}",
                               "Content-Type": "application/json"}, method="POST")
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as result:
            response = json.load(result)
    except HTTPError as exc:
        raise DecisionError(f"{endpoint.title()} API HTTP {exc.code}") from exc
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        raise DecisionError(f"{endpoint.title()} request failed ({type(exc).__name__})") from exc
    return response, time.perf_counter() - start
