"""Comprehensive unit, edge-case, and cross-language test-vector suite for smart-eta."""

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
            else:
                assert out is not None
                assert out == pytest.approx(exp, rel=1e-6, abs=1e-6)
            assert eta.format_eta() == step["expected_formatted"]
