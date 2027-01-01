"""Unit, edge-case, and cross-language test-vector suite for smart-eta."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import get_type_hints

import pytest

from smart_eta import ETASnapshot, SmartETA

VECTORS_PATH = Path(__file__).resolve().parents[2] / "spec" / "test_vectors.json"


def test_runtime_type_hints_compatible_with_python_38_39() -> None:
    # Verifies Optional[float] works with typing.get_type_hints() on all Python 3.8+ versions
    hints_snap = get_type_hints(ETASnapshot)
    hints_upd = get_type_hints(SmartETA.update)
    assert "eta_seconds" in hints_snap
    assert "return" in hints_upd


def test_invalid_init_and_reset_rejected() -> None:
    with pytest.raises(ValueError):
        SmartETA(total=-1.0)
    with pytest.raises(ValueError):
        SmartETA(total=float("nan"))
    with pytest.raises(ValueError):
        SmartETA(total=float("inf"))
    with pytest.raises(ValueError):
        SmartETA(total=100.0, smoothness=float("nan"))
    with pytest.raises(ValueError):
        SmartETA(total=100.0, min_update_interval=-0.1)
    with pytest.raises(ValueError):
        SmartETA(total=100.0, start_time=float("inf"))


def test_zero_total_completion_and_reset_reuse() -> None:
    eta = SmartETA(total=0.0, start_time=0.0)
    assert eta.progress == 1.0
    assert eta.is_finished is True
    assert eta.remaining == 0.0
    assert eta.update(0.0, timestamp=1.0) == 0.0
    assert eta.format_eta() == "0s"

    eta2 = SmartETA(total=1000.0, start_time=0.0, smoothness=0.4, min_update_interval=0.2)
    assert eta2.update(1000.0, timestamp=5.0) == 0.0
    assert eta2.is_finished is True
    assert eta2.remaining == 0.0

    # reset() with total=None reuses previous total and preserves smoothness & interval
    eta2.reset(start_time=10.0)
    assert eta2.total == 1000.0
    assert eta2.completed == 0.0
    assert eta2.smoothness == 0.4
    assert eta2.min_update_interval == 0.2
    assert eta2.eta_seconds is None


def test_constant_speed_accuracy() -> None:
    total = 5000.0 * 1024 * 1024
    speed = 50.0 * 1024 * 1024
    eta = SmartETA(total=total, start_time=0.0)

    for t in range(1, 100):
        pred = eta.update(speed * t, timestamp=float(t))
        assert pred is not None
        true_rem = 100.0 - t
        assert abs(pred - true_rem) / true_rem < 0.01


def test_nan_inf_backward_timestamp_and_sleep_resume() -> None:
    eta = SmartETA(total=1000.0, start_time=0.0)
    e1 = eta.update(100.0, timestamp=1.0)
    assert e1 is not None and math.isfinite(e1)

    # Non-finite inputs must be safely ignored without poisoning state
    assert eta.update(float("nan"), timestamp=2.0) == e1
    assert eta.update(200.0, timestamp=float("inf")) == e1
    assert eta.advance(float("nan"), timestamp=2.0) == e1

    # Backward or duplicate timestamp must be ignored
    assert eta.update(150.0, timestamp=0.5) == e1
    assert eta.update(150.0, timestamp=1.0) == e1

    # Laptop sleep/resume (huge dt = 3600s) must stay finite and non-crashing
    e_wake = eta.update(250.0, timestamp=3601.0)
    assert e_wake is not None and math.isfinite(e_wake) and e_wake > 0.0
    assert eta.format_eta() != "--:--"


def test_min_update_interval_state_consistency() -> None:
    eta = SmartETA(total=1000.0, start_time=0.0, min_update_interval=1.0)
    e1 = eta.update(100.0, timestamp=1.0)
    assert e1 is not None

    # Multiple updates inside the 1.0s throttle window
    e_fast1 = eta.advance(20.0, timestamp=1.3)
    assert e_fast1 == eta.eta_seconds
    assert eta.snapshot().eta_seconds == e_fast1
    assert eta.elapsed == pytest.approx(1.3)
    assert eta.completed == pytest.approx(120.0)

    e_fast2 = eta.advance(30.0, timestamp=1.6)
    assert e_fast2 == eta.eta_seconds
    assert e_fast2 < e_fast1  # smoothly counts down, no double-subtraction bug
    assert eta.completed == pytest.approx(150.0)

    # Out-of-order lower completed inside throttle window must NOT regress completed
    eta.update(110.0, timestamp=1.8)
    assert eta.completed == pytest.approx(150.0)

    # Backward timestamp inside throttle window must be ignored
    prev_eta = eta.eta_seconds
    assert eta.update(160.0, timestamp=1.5) == prev_eta

    # Next full update after window expires (>= 2.0s)
    e_full = eta.update(200.0, timestamp=2.0)
    assert e_full is not None and e_full == eta.eta_seconds


def test_smoothness_no_steady_lag_and_no_negative_debt() -> None:
    # Steady speed: zero lag
    eta_steady = SmartETA(total=1000.0, start_time=0.0, smoothness=0.6)
    for t in range(1, 50):
        pred = eta_steady.update(10.0 * t, timestamp=float(t))
        assert pred is not None
        assert abs(pred - (100.0 - t)) < 1.0

    # High smoothness near-completion slowdown: must not accumulate negative lag
    eta_slow = SmartETA(total=100.0, start_time=0.0, smoothness=1.0)
    for t in range(1, 10):
        eta_slow.update(t * 10.0, timestamp=float(t))  # fast: 90/100 at t=9
    # Suddenly stalls at 95/100 for 20 seconds
    for t in range(10, 30):
        p = eta_slow.update(95.0, timestamp=float(t))
        assert p is not None and p >= 0.0
    assert eta_slow.eta_seconds is not None and eta_slow.eta_seconds > 0.0


def test_formatting_boundaries_and_repr() -> None:
    eta = SmartETA(total=100.0, start_time=0.0)
    assert eta.format_eta() == "--:--"
    assert "SmartETA(" in repr(eta)

    # Half-up rounding (matches JS Math.round)
    eta.eta_seconds = 44.5
    assert eta.format_eta() == "45s"
    eta.eta_seconds = 59.5
    assert eta.format_eta() == "1m 00s"
    eta.eta_seconds = 3599.9
    assert eta.format_eta() == "1h 00m"
    eta.eta_seconds = 90000.0  # 25 hours
    assert eta.format_eta() == "1d 01h"
    eta.eta_seconds = float("inf")
    assert eta.format_eta() == "--:--"

    eta.estimated_speed = 2.5 * (1024**4)
    assert eta.format_speed("B") == "2.5 TB/s"
    eta.estimated_speed = float("nan")
    assert eta.format_speed("B") == "-- B/s"


def test_cross_language_vectors_match() -> None:
    assert VECTORS_PATH.exists(), "Generate spec/test_vectors.json first"
    vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    for case in vectors["cases"]:
        eta = SmartETA(
            total=case["total"],
            start_time=case["start_time"],
            smoothness=case.get("smoothness", 0.0),
            min_update_interval=case.get("min_update_interval", 0.0),
        )
        for step in case["steps"]:
            out = eta.update(step["completed"], timestamp=step["timestamp"])
            exp = step["expected_eta"]
            if exp is None:
                assert out is None
                assert eta.eta_p10 is None and eta.eta_p90 is None and eta.eta_bounds() is None
            else:
                assert out is not None
                assert out == pytest.approx(exp, rel=1e-6, abs=1e-6)
                assert eta.eta_p10 == pytest.approx(step["expected_p10"], rel=1e-6, abs=1e-6)
                assert eta.eta_p90 == pytest.approx(step["expected_p90"], rel=1e-6, abs=1e-6)
                bounds = eta.eta_bounds()
                assert bounds is not None and bounds[0] <= bounds[1]
            assert eta.format_eta() == step["expected_formatted"]
            assert eta.format_eta_range() == step["expected_range"]


def test_v11_initial_resume_offset() -> None:
    # Resuming a 1000 MB download at 600 MB with 10 MB/s -> remaining 400 MB -> ~40s
    eta = SmartETA(total=1000.0, start_time=0.0, initial=600.0)
    assert eta.completed == 600.0
    assert eta.progress == pytest.approx(0.6)
    assert eta.remaining == pytest.approx(400.0)
    assert not eta.is_finished

    e1 = eta.update(610.0, timestamp=1.0)
    assert e1 is not None
    # Without initial offset, speed would look like 610 MB/s (ETA ~0.6s); with initial=600, ~39s!
    assert 35.0 <= e1 <= 43.0
    assert eta.estimated_speed is not None and 8.0 <= eta.estimated_speed <= 12.0


def test_v11_pause_resume_and_predict() -> None:
    eta = SmartETA(total=1000.0, start_time=0.0, smoothness=0.4)
    e1 = eta.update(100.0, timestamp=10.0)
    assert e1 is not None

    # Side-effect-free predict() counts down smoothly without altering state or triggering stall
    p1 = eta.predict(timestamp=13.0)
    assert p1 == pytest.approx(e1 - 3.0)
    assert not eta.is_stalled
    assert eta.elapsed == pytest.approx(10.0)

    # Pause for 500 seconds (e.g., laptop sleep or ML validation)
    eta.pause(timestamp=10.0)
    assert eta.is_paused
    # Updates while paused are ignored, and predict stays frozen
    assert eta.update(150.0, timestamp=200.0) == pytest.approx(e1)
    assert eta.predict(timestamp=300.0) == pytest.approx(e1)

    eta.resume(timestamp=510.0)
    assert not eta.is_paused
    # Next 10s of active work (100 MB) should see dt=10s, elapsed=20s, ETA ~80s!
    e2 = eta.update(200.0, timestamp=520.0)
    assert e2 is not None
    assert 75.0 <= e2 <= 85.0
    assert eta.elapsed == pytest.approx(20.0)


def test_v11_set_total_and_unknown_total() -> None:
    eta = SmartETA(total=None, start_time=0.0)
    assert eta.total is None and eta.progress is None and eta.remaining is None
    assert eta.update(100.0, timestamp=10.0) is None
    assert eta.estimated_speed is not None and eta.estimated_speed > 5.0

    # Discover total mid-run without losing learned speed
    e_disc = eta.set_total(500.0)
    assert e_disc is not None and 35.0 <= e_disc <= 45.0
    assert eta.progress == pytest.approx(0.2)
    assert eta.remaining == pytest.approx(400.0)

    # Shrink total below completed -> immediately finished
    assert eta.set_total(50.0) == 0.0
    assert eta.is_finished


def test_v11_false_stall_unstick_usb_cache() -> None:
    # 5s at 500 MB/s (RAM cache) -> steady 15 MB/s (USB flash, < 5% of 500 MB/s)
    eta = SmartETA(total=5000.0, start_time=0.0)
    c = 0.0
    for t in range(1, 6):
        c += 500.0
        eta.update(c, timestamp=float(t))
    # Now drop to steady 15 MB/s for 8 seconds
    for t in range(6, 14):
        c += 15.0
        eta.update(c, timestamp=float(t))
    # After >= 5s of steady positive flow, must NOT remain stuck in is_stalled=True!
    assert not eta.is_stalled


def test_v12_multifactor_vectors_and_lifecycle() -> None:
    from smart_eta import MultiFactorETA

    vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    assert len(vectors["multifactor_cases"]) == 3
    for case in vectors["multifactor_cases"]:
        eta = MultiFactorETA(
            case["totals"],
            smoothness=case["smoothness"],
            start_time=case["start_time"],
        )
        for step in case["steps"]:
            out = eta.update(step["completed"], timestamp=step["timestamp"])
            exp = step["expected_eta"]
            if exp is None:
                assert out is None
            else:
                assert out is not None
                assert out == pytest.approx(exp, rel=1e-6, abs=1e-6)
            assert eta.format_eta() == step["expected_formatted"]

    # Lifecycle: initial, advance, pause/resume, predict, set_totals, reset
    mf = MultiFactorETA([1000.0, 500.0], initial=[200.0, 100.0], start_time=0.0)
    assert mf.progress == pytest.approx(0.2)
    e1 = mf.advance([100.0, 50.0], timestamp=5.0)
    assert e1 is not None and e1 > 0.0
    assert mf.predict(timestamp=7.0) == pytest.approx(max(e1 - 2.0, 0.0))

    mf.pause(timestamp=5.0)
    assert mf.is_paused
    mf.resume(timestamp=105.0)
    assert not mf.is_paused
    e2 = mf.advance([100.0, 50.0], timestamp=110.0)
    assert e2 is not None and mf.elapsed == pytest.approx(10.0)

    mf.set_totals([2000.0, 1000.0])
    assert mf.progress == pytest.approx(0.2)
    assert len(mf.weights) == 2

    mf.reset(start_time=0.0)
    assert mf.eta_seconds is None and mf.progress == 0.0

    with pytest.raises(ValueError):
        MultiFactorETA([])
    with pytest.raises(ValueError):
        MultiFactorETA([100.0, -1.0])


def test_v12_stage_vectors_and_lifecycle() -> None:
    from smart_eta import StageETA

    vectors = json.loads(VECTORS_PATH.read_text(encoding="utf-8"))
    assert len(vectors["stage_cases"]) == 3
    for case in vectors["stage_cases"]:
        eta = StageETA(
            case["priors"],
            priors_are_seconds=case["priors_are_seconds"],
            smoothness=case["smoothness"],
        )
        for step in case["steps"]:
            act = step["action"]
            if act == "start":
                eta.start_stage(step["index"], step["total"], timestamp=step["timestamp"])
            elif act == "update":
                out = eta.update(step["completed"], timestamp=step["timestamp"])
                exp = step["expected_eta"]
                if exp is None:
                    assert out is None
                else:
                    assert out is not None
                    assert out == pytest.approx(exp, rel=1e-6, abs=1e-6)
                assert eta.format_eta() == step["expected_formatted"]
            elif act == "finish":
                eta.finish_stage(timestamp=step["timestamp"])
                assert eta.eta_seconds == pytest.approx(step["expected_eta"], rel=1e-6, abs=1e-6)
                assert eta.format_eta() == step["expected_formatted"]
        assert eta.is_done
        assert all(d is not None and d > 0.0 for d in eta.stage_durations)

    # Lifecycle: advance, predict, pause/resume, set_stage_total
    st = StageETA([10.0, 20.0], priors_are_seconds=True)
    st.start_stage(0, 100.0, timestamp=0.0)
    e1 = st.advance(50.0, timestamp=5.0)
    assert e1 is not None and e1 > 0.0
    p1 = st.predict(timestamp=6.0)
    assert p1 is not None and p1 < e1
    st.pause(timestamp=5.0)
    assert st.is_paused
    st.resume(timestamp=55.0)
    assert not st.is_paused
    st.set_stage_total(200.0)
    assert st.stage_count == 2 and st.stage_index == 0
    assert 0.0 < st.progress < 1.0


