"""Decision clients: pick the next manipulation primitive from a set of feasible options.

Two implementations share one interface (`DecisionClient.decide`):

* `HttpDecisionClient`  - POST /v1/decisions as described in the project proposal.
  NOTE: the request/response field names below follow the proposal's prose description
  (input / questions[next_action] -> choice, option probabilities, confidence). They have
  NOT been verified against the real API docs: `_build_request` and `_parse_response` are
  the only two places to adjust.
* `HeuristicDecisionClient` - deterministic rule-based stand-in (no network). It reads the
  same structured state and emits softmax "probabilities", so the closed loop, logging and
  analysis can be developed and tested offline. It is a baseline, not a language model.
"""
import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


class DecisionError(RuntimeError):
    pass


@dataclass
class Option:
    id: str
    description: str


@dataclass
class Decision:
    choice: str
    probs: dict                      # option id -> probability (sums to ~1)
    confidence: float | None         # API's separate confidence score (None if unavailable)
    latency_s: float
    raw: dict = field(default_factory=dict)

    @property
    def p_choice(self) -> float:
        """Action-selection confidence: probability assigned to the selected option."""
        return float(self.probs.get(self.choice, float("nan")))


class DecisionClient:
    name = "base"

    def decide(self, instructions: str, state: dict, options: list[Option],
               image_b64: str | None = None) -> Decision:
        raise NotImplementedError


# ------------------------------------------------------------------------------------
class HttpDecisionClient(DecisionClient):
    name = "http"

    def __init__(self, model="gpt-6-luna", base_url=None, api_key=None, timeout=30.0, retries=2):
        self.model = model
        self.base_url = (base_url or os.environ.get("DECISIONS_BASE_URL")
                         or "https://api.openai.com").rstrip("/")
        self.api_key = api_key or os.environ.get("DECISIONS_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise DecisionError("no API key: set DECISIONS_API_KEY or OPENAI_API_KEY")
        self.timeout, self.retries = timeout, retries

    def _build_request(self, instructions, state, options, image_b64):
        inp = {"instructions": instructions, "state": state}
        if image_b64:
            inp["image"] = {"type": "base64_png", "data": image_b64}
        return {
            "model": self.model,
            "input": inp,
            "questions": [{
                "name": "next_action",
                "type": "choice",
                "options": [{"id": o.id, "description": o.description} for o in options],
            }],
        }

    @staticmethod
    def _parse_response(body: dict, option_ids: list[str]):
        """Return (choice, probs, confidence). Accepts a few plausible shapes."""
        ans = body.get("answers", body)
        if isinstance(ans, list):
            ans = next((a for a in ans if a.get("name") == "next_action"), None)
        elif "next_action" in ans:
            ans = ans["next_action"]
        if not isinstance(ans, dict):
            raise DecisionError(f"cannot find next_action answer in response: {str(body)[:200]}")
        choice = ans.get("choice") or ans.get("selected")
        probs = ans.get("probabilities") or ans.get("probs") or {}
        if isinstance(probs, list):
            probs = {p.get("id"): p.get("probability") for p in probs}
        if choice not in option_ids:
            raise DecisionError(f"response choice {choice!r} is not an offered option")
        return choice, {k: float(v) for k, v in probs.items()}, ans.get("confidence")

    def decide(self, instructions, state, options, image_b64=None) -> Decision:
        payload = json.dumps(self._build_request(instructions, state, options, image_b64)).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/decisions", data=payload, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        last = None
        for attempt in range(self.retries + 1):
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    body = json.loads(r.read())
                dt = time.perf_counter() - t0
                choice, probs, conf = self._parse_response(body, [o.id for o in options])
                return Decision(choice, probs, conf, dt, body)
            except urllib.error.HTTPError as e:
                last = DecisionError(f"HTTP {e.code}: {e.read()[:200]!r}")
                if e.code not in (429, 500, 502, 503, 504):
                    break
            except (urllib.error.URLError, TimeoutError) as e:
                last = DecisionError(f"network error: {e}")
            time.sleep(0.5 * 2 ** attempt)
        raise last


# ------------------------------------------------------------------------------------
class HeuristicDecisionClient(DecisionClient):
    """Rule-based stand-in for the model. Looks only at the structured `state` dict."""
    name = "heuristic"
    LOGIT = 5.0

    def _rule(self, s: dict) -> str:
        g, hand, cup = s["gripper"]["state"], s["hand_xyz"], s["cup_xyz"]
        if s["cup_placed"]:
            return "retreat_and_park" if g == "open" else "release"
        if s["cup_held"]:
            dx, dy = s["cup_to_target_dxdy_mm"]
            if max(abs(dx), abs(dy)) > 12:
                return "transport_to_place"
            if max(abs(dx), abs(dy)) > 3.0 and s["cup_height_above_slot_mm"] > 6:
                ax, v = ("x", dx) if abs(dx) >= abs(dy) else ("y", dy)
                return f"align_{ax}_{'plus' if v > 0 else 'minus'}_5mm"
            if s["cup_height_above_slot_mm"] > 6:
                return "lower_to_place"
            return "release"
        if g == "closed_empty":                      # missed grasp: reopen via release
            return "release"
        if s["hand_to_cup_xy_mm"] > 12:
            return "approach_pick"
        if hand[2] > s["grasp_z"] + 0.006:
            return "lower_to_grasp"
        if cup[2] < 0.06:                            # cup still on the table, hand is low
            return "close_gripper"
        return "lift_12cm"

    def decide(self, instructions, state, options, image_b64=None) -> Decision:
        t0 = time.perf_counter()
        want = self._rule(state)
        ids = [o.id for o in options]
        logits = {i: (self.LOGIT if i == want else 0.0) for i in ids}
        if want not in ids:                          # rule's choice filtered out as infeasible
            logits["reobserve"] = self.LOGIT
        z = sum(math.exp(v) for v in logits.values())
        probs = {i: math.exp(v) / z for i, v in logits.items()}
        choice = max(probs, key=probs.get)
        return Decision(choice, probs, probs[choice], time.perf_counter() - t0, {"rule": want})
