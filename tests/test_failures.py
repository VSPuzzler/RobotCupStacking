"""Failure-mode classifier on synthetic episodes (Decisions-policy observations and agent prompts)."""
import json

from cupstack import failures

SLOTS = {"s0_0": {"xyz": [0.35, -0.05, 0.045], "occupant": "a"},
         "s0_1": {"xyz": [0.35, 0.05, 0.045], "occupant": "b"},
         "s1_0": {"xyz": [0.35, 0.0, 0.135], "occupant": None}}


def cup(xyz, upright=True, in_slot=None, held_by=None):
    return {"xyz": xyz, "upright": upright, "in_slot": in_slot, "held_by": held_by}


def obs(**cups):
    return {"cups": cups, "slots": SLOTS}


def run(snapshot, *, error="", stop=None, final=None, commands=(), noise=0.0, as_prompt=False):
    row = ({"prompt": "Task...\nCurrent state\n" + json.dumps(snapshot) + "\nHistory..."} if as_prompt
           else {"observation": snapshot})
    final = final or {"s0_0": {"cup": "a", "error_m": 0.001}, "s0_1": {"cup": "b", "error_m": 0.001},
                      "s1_0": {"cup": "c", "error_m": 0.1}}
    return {"comparison": {"task": "pyramid3", "condition": "decisions", "variant": "x", "model": "gpt-6-luna",
                           "seed": 0, "obs_noise": noise},
            "metrics": {"success": False, "error": error}, "stop_reason": stop, "slots": final,
            "decision_log": [row], "command_log": [{"ok": ok} for ok in commands], "_file": "f.json"}


BASE = dict(a=cup([0.35, -0.05, 0.045], in_slot="s0_0"), b=cup([0.35, 0.05, 0.045], in_slot="s0_1"))


def test_physical_modes_take_priority():
    tilted = run(obs(**BASE, c=cup([0.35, 0.0, 0.128], upright=False)), stop="max_turns", as_prompt=True)
    assert failures.classify(tilted)[0] == "tilted_on_stack"
    assert failures.snapshots(tilted)[0]["slots"] == SLOTS          # parsed out of the prompt
    knocked = run(obs(**BASE, c=cup([0.34, 0.33, 0.04], upright=False)), stop="max_turns")
    assert failures.classify(knocked)[0] == "knocked_over"
    off = run(obs(**BASE, c=cup([0.5, -0.2, 0.045])),
              final={"s0_0": {"cup": "a", "error_m": 0.03}, "s1_0": {"cup": "c", "error_m": 0.1}})
    assert failures.classify(off)[0] == "off_target"


def test_noise_misread_only_in_noisy_runs():
    seen = {**SLOTS, "s0_0": {**SLOTS["s0_0"], "occupant": None}}
    snap = {"cups": {**BASE, "a": cup([0.35, -0.072, 0.045]), "c": cup([0.5, -0.2, 0.045])}, "slots": seen}
    noisy = run(snap, error="Action failed: ... IK infeasible along path", noise=0.01)
    mode, evidence = failures.classify(noisy)
    assert mode == "noise_misread" and "truly 1 mm" in evidence
    assert failures.classify(run(snap, error="Action failed: ... IK infeasible along path"))[0] == "motion_infeasible"


def test_non_physical_modes_and_terminal_reasons():
    clean = obs(**BASE, c=cup([0.5, -0.2, 0.045]))
    held = obs(**BASE, c=cup([0.4, 0.2, 0.4], held_by="right"))
    m = run(held, stop="max_replans", commands=(True, False, False, False))
    assert failures.classify(m) == ("motion_infeasible", "3 refused commands; holding c when it stopped")
    assert failures.terminal(m) == "program budget (4)"
    assert failures.classify(run(clean, stop="agent_done"))[0] == "declared_done"
    assert failures.classify(run(clean, error="No feasible action: only wait offered"))[0] == "no_feasible_action"
    r = run(clean, error="Invalid Decisions response: missing, duplicate, or refused next_action answer")
    assert failures.classify(r)[0] == "model_refusal" and failures.terminal(r) == "model refusal"
    assert failures.classify(run(clean, stop="max_turns"))[0] == "budget_no_fault"


def test_counts_and_markdown():
    ok = run(obs(**BASE))
    ok["metrics"]["success"] = True
    bad = run(obs(**BASE, c=cup([0.35, 0.0, 0.128], upright=False)))
    rows, counts, totals = failures.analyse([ok, bad])
    assert totals == {"pyramid3 / decisions": 2} and counts == {"pyramid3 / decisions": {"tilted_on_stack": 1}}
    text = failures.markdown(rows, counts, totals)
    assert "| pyramid3 / decisions | 2 | 1 | 1 |" in text and "seed 0" in text
