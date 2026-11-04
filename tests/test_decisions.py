"""Decision-layer tests. The HTTP test checks our client against a local mock that speaks the
request/response shape we ASSUME from the proposal; it does not validate the real API."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cupstack.decisions import (
    Decision, DecisionError, HeuristicDecisionClient, HttpDecisionClient, Option,
)

OPTS = [Option("a", "first"), Option("b", "second"), Option("c", "third")]


class _Handler(BaseHTTPRequestHandler):
    seen = []
    reply = {"answers": {"next_action": {"choice": "b", "probabilities": {"a": .1, "b": .7, "c": .2},
                                          "confidence": 0.55}}}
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
    d = c.decide("do it", {"x": 1}, OPTS)
    path, auth, body = _Handler.seen[0]
    assert path == "/v1/decisions" and auth == "Bearer k" and body["model"] == "m"
    assert body["input"] == {"instructions": "do it", "state": {"x": 1}}
    q = body["questions"][0]
    assert q["name"] == "next_action" and [o["id"] for o in q["options"]] == ["a", "b", "c"]
    assert d.choice == "b" and d.p_choice == pytest.approx(0.7) and d.confidence == 0.55
    assert d.latency_s > 0


def test_http_rejects_choice_not_offered(server):
    _Handler.reply = {"answers": {"next_action": {"choice": "zzz", "probabilities": {}}}}
    try:
        with pytest.raises(DecisionError):
            HttpDecisionClient(base_url=server, api_key="k", retries=0).decide("i", {}, OPTS)
    finally:
        _Handler.reply = {"answers": {"next_action": {"choice": "b", "probabilities": {"b": 1.0}}}}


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
             cup_held=False, cup_placed=False, hand_to_cup_xy_mm=120.0, grasp_z=0.055,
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
