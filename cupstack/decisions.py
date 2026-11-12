"""Decision clients: pick the next manipulation primitive from a set of feasible options.

Two implementations share one interface (`DecisionClient.decide`):

* `HttpDecisionClient`  - POST /v1/decisions. The request/response shapes below were
  determined by probing the live endpoint (Nov 2026): `input` is a message array; each
  question needs `name`, `instructions`, `type: "choice"` and `choices: [{value, description}]`;
  the reply has `answers[{name, choice, probabilities: [{value, probability}], confidence}]`.
  Image input: a user content list of `input_text` + `input_image` (`image_url` = data URL), probed live.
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


class BudgetExceeded(DecisionError):
    """Raised when the configured API call / token budget is used up (stops the whole run)."""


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
    usage: dict = field(default_factory=dict)   # API-reported token usage (empty for offline clients)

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

    # Compact view sent to the model: only what it needs to choose (keeps prompts small).
    STATE_KEYS = ("arm", "gripper", "hand_xyz", "hand_to_cup_xy_mm", "cup_held", "cup_placed",
                  "cup_to_target_dxdy_mm", "cup_height_above_slot_mm", "grasp_z", "safe_z")

    def __init__(self, model="gpt-6-luna", base_url=None, api_key=None, timeout=30.0, retries=1,
                 max_calls=None, max_total_tokens=None):
        self.model = model
        self.max_calls, self.max_total_tokens = max_calls, max_total_tokens
        self.n_calls = self.input_tokens = self.output_tokens = 0
        self.base_url = (base_url or os.environ.get("DECISIONS_BASE_URL")
                         or "https://api.openai.com").rstrip("/")
        self.api_key = api_key or os.environ.get("DECISIONS_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise DecisionError("no API key: set DECISIONS_API_KEY or OPENAI_API_KEY")
        self.timeout, self.retries = timeout, retries

    def _build_request(self, instructions, state, options, image_b64):
        if state.get("task") == "assign":            # assignment decisions use their own (small) state
            view = state
        else:
            view = {k: state[k] for k in self.STATE_KEYS if k in state}
            view["recent"] = [f"{a['id']}{'' if a['ok'] else ':FAILED'}" for a in state.get("recent_actions", [])[-3:]]
        user = f"{instructions}\nState: {json.dumps(view, separators=(',', ':'))}"
        content = user if not image_b64 else [
            {"type": "input_text", "text": user},
            {"type": "input_image", "image_url": f"data:image/png;base64,{image_b64}"}]
        return {
            "model": self.model,
            "input": [{"role": "user", "content": content}],
            "questions": [{
                "name": "next_action",
                "instructions": "Choose the single best next primitive for the robot arm.",
                "type": "choice",
                "choices": [{"value": o.id, "description": o.description} for o in options],
            }],
        }

    @staticmethod
    def _parse_response(body: dict, option_ids: list[str]):
        """Return (choice, probs, confidence) from answers[name == next_action]."""
        ans = next((a for a in body.get("answers", []) if a.get("name") == "next_action"), None)
        if ans is None:
            raise DecisionError(f"no next_action answer in response: {str(body)[:200]}")
        choice = ans.get("choice")
        if choice not in option_ids:
            raise DecisionError(f"response choice {choice!r} is not an offered option")
        probs = {p["value"]: float(p["probability"]) for p in ans.get("probabilities", [])}
        return choice, probs, ans.get("confidence")

    def _check_budget(self):
        if self.max_calls is not None and self.n_calls >= self.max_calls:
            raise BudgetExceeded(f"call budget exhausted ({self.max_calls})")
        if (self.max_total_tokens is not None
                and self.input_tokens + self.output_tokens >= self.max_total_tokens):
            raise BudgetExceeded(f"token budget exhausted ({self.max_total_tokens})")

    def decide(self, instructions, state, options, image_b64=None) -> Decision:
        self._check_budget()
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
                usage = body.get("usage", {})
                self.n_calls += 1
                self.input_tokens += usage.get("input_tokens", 0)
                self.output_tokens += usage.get("output_tokens", 0)
                return Decision(choice, probs, conf, dt, {}, usage)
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
        if s.get("task") == "assign":                # nearest arm to the first offered (dependency-ready) cup
            first_cup = s["candidates"][0]["id"].split(":")[1]
            same = [c for c in s["candidates"] if c["id"].split(":")[1] == first_cup]
            return min(same, key=lambda c: c["hand_home_to_cup_xy_mm"])["id"]
        g, hand, cup = s["gripper"]["state"], s["hand_xyz"], s["cup_xyz"]
        if s["cup_placed"]:
            return "retreat_and_park" if g == "open" else "release"
        if s["cup_held"]:
            dx, dy = s["cup_to_target_dxdy_mm"]
            if max(abs(dx), abs(dy)) > 12:
                return "transport_to_place"
            if max(abs(dx), abs(dy)) > 4.0 and s["cup_height_above_slot_mm"] > 6:
                ax, v = ("x", dx) if abs(dx) >= abs(dy) else ("y", dy)
                return f"align_{ax}_{'plus' if v > 0 else 'minus'}_5mm"
            if s["cup_height_above_slot_mm"] > 6:
                return "lower_to_place"
            return "release"
        if g == "closed_empty":                      # missed grasp: reopen via release
            return "release"
        hz, dxy = hand[2], s["hand_to_cup_xy_mm"]
        if hz >= s["safe_z"] - 0.03:                 # still at transit height
            if dxy > 12:
                return "approach_pick"
        elif dxy > 6:                                # low but off-centre: re-centre first
            return "center_over_cup"
        if hz > s["grasp_z"] + 0.006:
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
