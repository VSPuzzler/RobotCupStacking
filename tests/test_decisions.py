"""Decision-layer tests. The HTTP tests run against a local mock that speaks the request/response
shape observed from the live /v1/decisions endpoint (see decisions.py)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cupstack.decisions import (
    BudgetExceeded, Decision, DecisionError, HeuristicDecisionClient, HttpDecisionClient, Option,
)

OPTS = [Option("a", "first"), Option("b", "second"), Option("c", "third")]


class _Handler(BaseHTTPRequestHandler):
    seen = []
    reply = {"answers": [{"type": "choice", "name": "next_action", "choice": "b", "confidence": 0.55,
                          "probabilities": [{"value": "a", "probability": .1},
                                            {"value": "b", "probability": .7},
                                            {"value": "c", "probability": .2}]}]}
    status = 200

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append((self.path, self.headers.get("Authorization"), body))
        self.send_response(_Handler.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(_Handler.reply).encode())

    def log_message(self, *a):
        pass


@pytest.fixture
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Handler.seen.clear()
    _Handler.status = 200
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_http_request_and_response_mapping(server):
    c = HttpDecisionClient(model="m", base_url=server, api_key="k")
    d = c.decide("do it", {"hand_to_cup_xy_mm": 12.5, "sim_time_s": 9.9}, OPTS)
    path, auth, body = _Handler.seen[0]
    assert path == "/v1/decisions" and auth == "Bearer k" and body["model"] == "m"
    assert body["input"][0]["role"] == "user" and "do it" in body["input"][0]["content"]
    content = body["input"][0]["content"]
    assert '"hand_to_cup_xy_mm":12.5' in content and "sim_time_s" not in content   # compact view
    q = body["questions"][0]
    assert q["name"] == "next_action" and q["type"] == "choice" and q["instructions"]
    assert [c["value"] for c in q["choices"]] == ["a", "b", "c"]
    assert d.choice == "b" and d.p_choice == pytest.approx(0.7) and d.confidence == 0.55
    assert d.latency_s > 0


def test_http_rejects_choice_not_offered(server):
    good = _Handler.reply
    _Handler.reply = {"answers": [{"name": "next_action", "choice": "zzz", "probabilities": []}]}
    try:
        with pytest.raises(DecisionError):
            HttpDecisionClient(base_url=server, api_key="k", retries=0).decide("i", {}, OPTS)
    finally:
        _Handler.reply = good


def test_http_error_status_raises(server):
    _Handler.status = 401
    with pytest.raises(DecisionError):
        HttpDecisionClient(base_url=server, api_key="k", retries=0).decide("i", {}, OPTS)


def test_http_requires_key(monkeypatch):
    monkeypatch.delenv("DECISIONS_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(DecisionError):
        HttpDecisionClient()


def _state(**kw):
    s = dict(gripper={"state": "open"}, hand_xyz=[0.3, -0.2, 0.3], cup_xyz=[0.35, -0.3, 0.045],
             cup_held=False, cup_placed=False, hand_to_cup_xy_mm=120.0, grasp_z=0.047, safe_z=0.32,
             cup_to_target_dxdy_mm=[0.0, 0.0], cup_height_above_slot_mm=0.0)
    s.update(kw)
    return s


def test_heuristic_probabilities_and_choice():
    ids = ["approach_pick", "lower_to_grasp", "reobserve"]
    d = HeuristicDecisionClient().decide("i", _state(), [Option(i, "") for i in ids])
    assert d.choice == "approach_pick"
    assert sum(d.probs.values()) == pytest.approx(1.0) and 0.5 < d.p_choice < 1.0
    assert isinstance(d, Decision)


def test_heuristic_falls_back_to_reobserve_if_rule_choice_infeasible():
    d = HeuristicDecisionClient().decide("i", _state(), [Option("reobserve", ""), Option("lift_10mm", "")])
    assert d.choice == "reobserve"


def test_heuristic_nudges_toward_target_when_cup_offset():
    s = _state(cup_held=True, gripper={"state": "holding"}, cup_to_target_dxdy_mm=[0.0, 8.0],
               cup_height_above_slot_mm=40.0)
    d = HeuristicDecisionClient().decide("i", s, [Option("align_y_plus_5mm", ""), Option("reobserve", "")])
    assert d.choice == "align_y_plus_5mm"


def test_usage_is_tracked_and_call_budget_stops_the_run(server):
    _Handler.reply = dict(_Handler.reply, usage={"input_tokens": 120, "output_tokens": 0, "total_tokens": 120})
    c = HttpDecisionClient(base_url=server, api_key="k", max_calls=2)
    d = c.decide("i", {}, OPTS)
    c.decide("i", {}, OPTS)
    assert d.usage["input_tokens"] == 120 and c.input_tokens == 240 and c.n_calls == 2
    with pytest.raises(BudgetExceeded):
        c.decide("i", {}, OPTS)
    assert len(_Handler.seen) == 2           # the over-budget call never hit the network


def test_token_budget_stops_the_run(server):
    _Handler.reply = dict(_Handler.reply, usage={"input_tokens": 100, "output_tokens": 0})
    c = HttpDecisionClient(base_url=server, api_key="k", max_total_tokens=150)
    c.decide("i", {}, OPTS)
    c.decide("i", {}, OPTS)
    with pytest.raises(BudgetExceeded):
        c.decide("i", {}, OPTS)


def test_image_is_sent_as_input_image_content(server):
    c = HttpDecisionClient(base_url=server, api_key="k")
    c.decide("look", {"hand_to_cup_xy_mm": 5.0}, OPTS, image_b64="QUJD")
    content = _Handler.seen[-1][2]["input"][0]["content"]
    assert [p["type"] for p in content] == ["input_text", "input_image"]
    assert content[1]["image_url"] == "data:image/png;base64,QUJD"
    c.decide("no image", {}, OPTS)
    assert isinstance(_Handler.seen[-1][2]["input"][0]["content"], str)
