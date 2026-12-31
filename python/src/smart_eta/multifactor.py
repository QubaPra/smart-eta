"""Multi-factor O(K) online ETA estimator for multi-dimensional progress.

Designed for transfers and workloads driven by K simultaneous cost factors,
such as [bytes, files] (file copies, backups, archives) or [text_bytes,
binary_bytes, media_bytes] (compression), where 1D byte-only estimators fail
when the workload mix changes mid-flight.

Algorithm: Streak-CUSUM Adaptive Exponentiated Gradient in O(K) time and memory
with zero matrices, zero linear solvers, and built-in stall/regime-shift handling.
"""

from __future__ import annotations

import math
import time
from typing import Sequence

from smart_eta.estimator import format_eta as _format_eta

# Core tuned constants (shared across all 8 language ports)
_BASE_LR = 0.35
_MAX_LR = 0.85
_FRESH_BOOST = 2.2
_FRESH_DECAY = 25.0
_STREAK_DECAY = 0.45
_CUSUM_THRESH = 0.20
_CUSUM_DRIFT = 0.18
_CUSUM_SCALE = 1.4
_CUSUM_CAP = 4.0
_RAW_LR_CLIP = 1.2
_BASE_ERR_CLIP = 0.45
_SHIFT_ERR_CLIP = 0.95
_STEP_CLIP = 1.2
_PRED_SHARE_W = 0.65
_DU_SHARE_W = 0.35
_MIN_ALPHA = 1e-6
_MAX_ALPHA = 1e8
_STALL_THRESHOLD = 2.0
_MIN_DUTY = 0.25


def _validate_finite_pos(val: float, name: str) -> float:
    v = float(val)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return v


def _validate_finite_nonneg(val: float, name: str) -> float:
    v = float(val)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return v


class MultiFactorETA:
    """Zero-dependency O(K) online ETA estimator for K simultaneous cost factors.

    Example:
        eta = MultiFactorETA(totals=[total_bytes, total_files])
        eta.update([bytes_done, files_done])
        print(eta.format_eta())
    """

    __slots__ = (
        "_totals",
        "_k",
        "_smoothness",
        "_start_time",
        "_last_t",
        "_completed",
        "_prev_u",
        "_alpha",
        "_dim_obs",
        "_initialized",
        "_active_time",
        "_stall_time",
        "_cusum_pos",
        "_cusum_neg",
        "_disp_eta",
        "_raw_eta",
        "_is_done",
        "_is_stalled",
        "_paused_at",
        "_paused_total",
    )

    def __init__(
        self,
        totals: Sequence[float],
        *,
        smoothness: float = 0.0,
        initial: Sequence[float] | None = None,
        start_time: float | None = None,
    ) -> None:
        if not totals:
            raise ValueError("totals must contain at least one dimension")
        self._totals = [_validate_finite_pos(t, "total") for t in totals]
        self._k = len(self._totals)

        sm = float(smoothness)
        if not math.isfinite(sm) or sm < 0.0 or sm > 1.0:
            raise ValueError(f"smoothness must be in [0.0, 1.0], got {smoothness!r}")
        self._smoothness = sm

        if initial is not None:
            if len(initial) != self._k:
                raise ValueError(f"initial length ({len(initial)}) must match totals length ({self._k})")
            init_vals = [_validate_finite_nonneg(v, "initial") for v in initial]
        else:
            init_vals = [0.0] * self._k

        now = time.monotonic() if start_time is None else float(start_time)
        if not math.isfinite(now):
            raise ValueError(f"start_time must be finite, got {start_time!r}")

        self._init_state(init_vals, now)

    def _init_state(self, init_vals: list[float], now: float) -> None:
        self._start_time = now
        self._last_t = now
        self._completed = [min(init_vals[j], self._totals[j]) for j in range(self._k)]
        self._prev_u = [self._completed[j] / self._totals[j] for j in range(self._k)]
        self._alpha = [10.0] * self._k
        self._dim_obs = [0.0] * self._k
        self._initialized = False
        self._active_time = 0.0
        self._stall_time = 0.0
        self._cusum_pos = 0.0
        self._cusum_neg = 0.0
        self._disp_eta: float | None = None
        self._raw_eta: float | None = None
        self._is_done = all(self._completed[j] >= self._totals[j] for j in range(self._k))
        if self._is_done:
            self._disp_eta = 0.0
            self._raw_eta = 0.0
        self._is_stalled = False
        self._paused_at: float | None = None
        self._paused_total = 0.0

    def _effective_time(self, timestamp: float | None) -> float:
        raw_t = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(raw_t):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        if self._paused_at is not None:
            return self._paused_at - self._paused_total
        return raw_t - self._paused_total

    def pause(self, timestamp: float | None = None) -> None:
        """Pause the estimator clock without inflating ETA."""
        if self._paused_at is not None:
            return
        raw_t = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(raw_t):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        self._paused_at = raw_t

    def resume(self, timestamp: float | None = None) -> None:
        """Resume the estimator clock after pause()."""
        if self._paused_at is None:
            return
        raw_t = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(raw_t):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        if raw_t > self._paused_at:
            self._paused_total += raw_t - self._paused_at
        self._paused_at = None

    def set_totals(self, totals: Sequence[float]) -> None:
        """Update per-dimension totals dynamically mid-flight."""
        if len(totals) != self._k:
            raise ValueError(f"totals length ({len(totals)}) must match dimension count ({self._k})")
        new_totals = [_validate_finite_pos(t, "total") for t in totals]
        for j in range(self._k):
            scale_ratio = new_totals[j] / self._totals[j]
            self._alpha[j] = min(max(self._alpha[j] * scale_ratio, _MIN_ALPHA), _MAX_ALPHA)
            self._totals[j] = new_totals[j]
            self._prev_u[j] = min(self._completed[j] / self._totals[j], 1.0)
        self._is_done = all(self._completed[j] >= self._totals[j] for j in range(self._k))
        if self._is_done:
            self._raw_eta = 0.0
            self._disp_eta = 0.0

    def reset(
        self,
        totals: Sequence[float] | None = None,
        *,
        initial: Sequence[float] | None = None,
        start_time: float | None = None,
    ) -> None:
        """Reset estimator state for a fresh run."""
        if totals is not None:
            if not totals:
                raise ValueError("totals must contain at least one dimension")
            self._totals = [_validate_finite_pos(t, "total") for t in totals]
            self._k = len(self._totals)
        if initial is not None:
            if len(initial) != self._k:
                raise ValueError(f"initial length ({len(initial)}) must match totals length ({self._k})")
            init_vals = [_validate_finite_nonneg(v, "initial") for v in initial]
        else:
            init_vals = [0.0] * self._k
        now = time.monotonic() if start_time is None else float(start_time)
        if not math.isfinite(now):
            raise ValueError(f"start_time must be finite, got {start_time!r}")
        self._init_state(init_vals, now)

    def update(self, completed: Sequence[float], timestamp: float | None = None) -> float | None:
        """Update with cumulative completed amounts for each dimension and return ETA in seconds."""
        if len(completed) != self._k:
            raise ValueError(f"completed length ({len(completed)}) must match dimension count ({self._k})")
        vals = [_validate_finite_nonneg(v, "completed") for v in completed]
        t = self._effective_time(timestamp)

        for j in range(self._k):
            if vals[j] > self._completed[j]:
                self._completed[j] = min(vals[j], self._totals[j])

        u = [min(self._completed[j] / self._totals[j], 1.0) for j in range(self._k)]
        if all(self._completed[j] >= self._totals[j] for j in range(self._k)):
            self._prev_u = u
            self._last_t = max(self._last_t, t)
            self._is_done = True
            self._is_stalled = False
            self._raw_eta = 0.0
            self._disp_eta = 0.0
            return 0.0

        dt = t - self._last_t
        if dt <= 0.0:
            self._prev_u = u
            return self._disp_eta

        du = [max(u[j] - self._prev_u[j], 0.0) for j in range(self._k)]
        self._last_t = t
        self._prev_u = u

        du_sum = sum(du)
        if du_sum <= 1e-12:
            self._stall_time += dt
            self._is_stalled = self._stall_time >= _STALL_THRESHOLD
        else:
            self._active_time += dt
            self._stall_time = 0.0
            self._is_stalled = False
            if not self._initialized:
                init_a = min(max(dt / du_sum, _MIN_ALPHA), _MAX_ALPHA)
                self._alpha = [init_a] * self._k
                self._initialized = True

            pred_dt = max(sum(self._alpha[j] * du[j] for j in range(self._k)), 1e-9)
            raw_log_err = math.log(dt / pred_dt)

            clipped_lr = max(-_RAW_LR_CLIP, min(_RAW_LR_CLIP, raw_log_err))
            if clipped_lr > _CUSUM_THRESH:
                self._cusum_pos = min(_CUSUM_CAP, self._cusum_pos + clipped_lr - _CUSUM_DRIFT)
                self._cusum_neg *= _STREAK_DECAY
            elif clipped_lr < -_CUSUM_THRESH:
                self._cusum_neg = min(_CUSUM_CAP, self._cusum_neg - clipped_lr - _CUSUM_DRIFT)
                self._cusum_pos *= _STREAK_DECAY
            else:
                self._cusum_pos *= _STREAK_DECAY
                self._cusum_neg *= _STREAK_DECAY

            shift = min(1.0, max(self._cusum_pos, self._cusum_neg) / _CUSUM_SCALE)
            clip_val = _BASE_ERR_CLIP + _SHIFT_ERR_CLIP * shift
            log_err = max(-clip_val, min(clip_val, raw_log_err))
            lr = _BASE_LR + (_MAX_LR - _BASE_LR) * shift

            for j in range(self._k):
                pred_share = (self._alpha[j] * du[j]) / pred_dt
                du_share = du[j] / du_sum
                share = _PRED_SHARE_W * pred_share + _DU_SHARE_W * du_share
                fresh_mult = 1.0 + (_FRESH_BOOST - 1.0) / (1.0 + self._dim_obs[j] * _FRESH_DECAY)
                step = max(-_STEP_CLIP, min(_STEP_CLIP, lr * log_err * share * fresh_mult))
                self._alpha[j] = min(max(self._alpha[j] * math.exp(step), _MIN_ALPHA), _MAX_ALPHA)
                self._dim_obs[j] += du[j]

        if not self._initialized:
            return None

        raw_eta = sum(self._alpha[j] * max(1.0 - u[j], 0.0) for j in range(self._k))
        elapsed = t - self._start_time
        if self._stall_time > 0.0 and self._active_time > 0.5 and elapsed > 0.0:
            duty = max(self._active_time / elapsed, _MIN_DUTY)
            raw_eta = raw_eta / duty

        self._raw_eta = raw_eta
        if self._smoothness > 0.0 and self._disp_eta is not None:
            expected = max(self._disp_eta - dt, 0.0)
            tau_disp = 1.5 + 8.0 * self._smoothness
            a_disp = 1.0 - math.exp(-dt / tau_disp)
            self._disp_eta = expected + a_disp * (raw_eta - expected)
        else:
            self._disp_eta = raw_eta

        return self._disp_eta

    def advance(self, deltas: Sequence[float], timestamp: float | None = None) -> float | None:
        """Advance each dimension by delta amounts and return ETA in seconds."""
        if len(deltas) != self._k:
            raise ValueError(f"deltas length ({len(deltas)}) must match dimension count ({self._k})")
        new_completed = [
            self._completed[j] + _validate_finite_nonneg(deltas[j], "delta")
            for j in range(self._k)
        ]
        return self.update(new_completed, timestamp=timestamp)

    def predict(self, timestamp: float | None = None) -> float | None:
        """Side-effect-free ETA query for high-frequency UI render loops."""
        if self._is_done:
            return 0.0
        if not self._initialized or self._disp_eta is None:
            return None
        t = self._effective_time(timestamp)
        dt = max(t - self._last_t, 0.0)
        return max(self._disp_eta - dt, 0.0)

    def format_eta(self) -> str:
        """Format current ETA using the standard smart-eta formatter."""
        return _format_eta(self._disp_eta)

    @property
    def eta_seconds(self) -> float | None:
        return self._disp_eta

    @property
    def progress(self) -> float:
        return sum(self._completed[j] / self._totals[j] for j in range(self._k)) / self._k

    @property
    def is_done(self) -> bool:
        return self._is_done

    @property
    def is_paused(self) -> bool:
        return self._paused_at is not None

    @property
    def is_stalled(self) -> bool:
        return self._is_stalled

    @property
    def elapsed(self) -> float:
        return max(self._last_t - self._start_time, 0.0)

    @property
    def weights(self) -> tuple[float, ...]:
        """Current estimated total seconds per full dimension (alpha vector)."""
        return tuple(self._alpha)
