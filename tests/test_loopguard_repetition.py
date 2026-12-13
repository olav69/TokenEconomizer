"""Repetition is evidence even if a call returns no error (or no output at all)."""
import json

import pytest

from tokeneconomizer.loopguard import DEFAULT_THRESHOLDS, TurnGuard
from tokeneconomizer.plugin.config import LiveConfig


THR = dict(DEFAULT_THRESHOLDS, repeat_limit=5)
SEARCH = ("shell", {"command": "grep missing docs.md"}, "", 1)


def replay(calls, **settings):
    # Hooks do not share a Python process. Round-trip state after every observation.
    data = {}
    decisions = []
    for i, call in enumerate(calls, 1):
        guard = TurnGuard(data=data)
        decision = guard.fold(*call, thr=dict(THR, **settings), nudge_budget=2,
                              judge=lambda _: pytest.fail("unexpected judge call"))
        if decision:
            decisions.append((i, *decision))
            if decision[0] == "nudge":
                assert "identical results" in guard.nudge_body()
                guard.after_nudge()
        data = json.loads(json.dumps(guard.to_dict()))
    return decisions


def test_empty_grep_uses_the_existing_budget_and_only_one_final_notice():
    assert replay([SEARCH] * 40) == [(5, "nudge", "repetition:1x5"),
                                     (10, "nudge", "repetition:1x5"),
                                     (15, "abort", "repetition:1x5")]
    assert replay([SEARCH] * 40, repeat_limit=0) == []
    assert replay([SEARCH] * 10, repeat_limit=11) == []  # AAAAAA is not a two-call cycle
    assert replay([SEARCH] * 12, repeat_cooldown=7)[-1][0] == 12


@pytest.mark.parametrize("width", [2, 3, 4])
def test_only_complete_consecutive_cycles_count(width):
    block = [("read", {"path": str(i)}, "unchanged", 0) for i in range(width)]
    assert replay(block * 3) == [(width * 3, "nudge", f"repetition:{width}x3")]
    assert replay(block * 3, pattern_max_length=width - 1) == []
    assert replay(block * 3, repeat_window=width * 3 - 1) == []
    assert replay(block * 3, pattern_limit=4) == []
    assert replay(block * 2 + [SEARCH] + block * 2) == []


@pytest.mark.parametrize("different", [
    ("shell", {"command": "grep missing other.md"}, "", 1),
    ("shell", SEARCH[1], "new data", 1),
    ("shell", SEARCH[1], "", 0),
    ("other", SEARCH[1], "", 1),
])
def test_changed_observations_break_a_run(different):
    assert replay([SEARCH] * 4 + [different] + [SEARCH] * 4) == []


@pytest.mark.parametrize("pause", [
    ("shell", {"command": "sleep 5 && grep missing docs.md"}, "", 1),
    ("poll_job", {"id": 3}, "running", 0),
    ("Edit", {"file_path": "docs.md"}, "ok", 0),
    ("patch", {"patchText": "..."}, "ok", 0),
    ("shell", {"command": "echo next >> docs.md"}, "", 0),
])
def test_waits_and_writes_break_a_cycle(pause):
    assert replay([SEARCH, pause] * 6) == []


def test_spaced_retries_do_not_accumulate(monkeypatch):
    times = iter([1, 2, 3, 4, 64, 65, 66, 67])
    monkeypatch.setattr("tokeneconomizer.loopguard.turn.time.time", lambda: next(times))
    assert replay([SEARCH] * 8) == []


def test_window_keeps_only_bounded_hashes_and_uses_canonical_arguments():
    g = TurnGuard()
    for i in range(100):
        g.fold("read", {"path": "a", "offset": i}, "private text", thr=THR)
    data = g.to_dict()
    assert len(data["fingerprints"]) == THR["repeat_window"]
    assert "private text" not in json.dumps(data)
    a = ("read", {"path": "file", "offset": 1}, "same", 0)
    b = ("read", {"offset": 1, "path": "file"}, "same", 0)
    assert replay([a, b, a, b, a]) == [(5, "nudge", "repetition:1x5")]


def test_repetition_settings_are_bounded_and_opt_in():
    cfg = LiveConfig()
    assert DEFAULT_THRESHOLDS["repeat_limit"] == 0
    assert not cfg.set("loopguard.repeat_limit", 1)
    assert not cfg.set("loopguard.repeat_window", 100000)
    assert not cfg.set("loopguard.pattern_limit", 1)
    assert cfg.set("loopguard.repeat_limit", "5")
    assert cfg.set("loopguard.repeat_limit", "0")
