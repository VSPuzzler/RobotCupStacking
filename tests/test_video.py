"""Video timeline: model calls hold the frame for their latency; the clock adds the waits."""
import pytest

from cupstack.video import timeline


def test_waits_are_inserted_at_call_times_and_counted_on_the_clock():
    frames = [(i / 30, None) for i in range(0, 91)]                 # 3 s of sim at 30 fps
    events = [{"t": 1.0, "latency": 0.5, "label": "a"}, {"t": 2.0, "latency": 1.0, "label": "b"}]
    tl = timeline(frames, events, speed=1.0, t0=1.0)
    waiting = [x for x in tl if x[3] == "wait"]
    assert len(waiting) == 15 + 30                                  # 0.5 s + 1.0 s at 30 fps
    assert {x[2] for x in waiting} == {0, 1}
    assert tl[0][3] == "wait" and tl[0][1] == pytest.approx(1 / 30)           # first call happens at t0
    assert tl[-1][1] == pytest.approx(2.0 + 1.5)                    # 2 s of motion + 1.5 s waiting
    assert all(b[1] >= a[1] - 1e-9 for a, b in zip(tl, tl[1:]))     # the clock never runs backwards
    assert all(f[0] >= 30 for f in tl)                              # nothing before t0 is shown


def test_speed_shortens_motion_and_waits_alike():
    frames = [(i / 30, None) for i in range(0, 181)]
    events = [{"t": 2.0, "latency": 2.0, "label": "x"}]
    one, two = timeline(frames, events, 1.0, 0.0), timeline(frames, events, 2.0, 0.0)
    assert len(two) == pytest.approx(len(one) / 2, abs=2)
    assert two[-1][1] == pytest.approx(one[-1][1], abs=0.1)        # same real elapsed time shown


def test_decision_pause_stops_the_clock_and_only_follows_scored_calls():
    from cupstack.video import pretty
    frames = [(i / 30, None) for i in range(0, 61)]
    events = [{"t": 0.5, "latency": 0.2, "label": "a", "choice": "c(left,x,s)", "probabilities": {"c(left,x,s)": 1.0}},
              {"t": 1.0, "latency": 0.2, "label": "b"}]
    tl = timeline(frames, events, 1.0, 0.0, show_hold=1.0)
    show = [x for x in tl if x[3] == "show"]
    assert len(show) == 30 and {x[2] for x in show} == {0}            # only the scored call
    assert len({x[1] for x in show}) == 1                             # clock frozen while shown
    assert tl[-1][1] == pytest.approx(2.0 + 0.4)                      # pause not counted
    assert pretty("place_free_cup(left,cup_top,s1_0)") == "left arm: cup_top \u2192 slot s1_0"
    assert pretty("wait") == "wait"


def test_clock_stops_at_the_end_of_the_timed_episode():
    frames = [(i / 30, None) for i in range(0, 121)]                 # 4 s of sim
    tl = timeline(frames, [{"t": 0.0, "latency": 0.5, "label": "a"}], 1.0, 0.0, t_end=3.0)
    settle = [x for x in tl if x[3] == "settle"]
    assert len(settle) == 30 and all(x[1] == pytest.approx(3.5) for x in settle)
    assert tl[-1][1] == pytest.approx(3.5)                           # 3 s motion + 0.5 s wait


def test_all_options_panel_lists_every_action_and_marks_unoffered():
    import numpy as np
    from cupstack.video import FIXED_PLAN_OPTIONS, H, W, decision_panel
    event = {"choice": "lower", "arm": "left", "probabilities": {"lower": 0.98, "reobserve": 0.02}}
    blank = np.zeros((H, W, 3), np.uint8)
    full = decision_panel(blank, event, "m", 1.0, True, universe=FIXED_PLAN_OPTIONS)
    short = decision_panel(blank, event, "m", 1.0, True)
    assert full.shape == (H, W, 3)
    # the full panel is taller: it draws all 11 rows, not just the 2 offered
    rows = lambda img: int(np.count_nonzero(img[:, 40:60].sum(axis=(1, 2))))
    assert rows(full) > rows(short)
