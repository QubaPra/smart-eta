"""Multi-factor O(K) online ETA estimator for multi-dimensional progress.

Designed for transfers and workloads driven by K simultaneous cost factors,
such as [bytes, files] (file copies, backups, archives) or [text_bytes,
binary_bytes, media_bytes] (compression), where 1D byte-only estimators fail
when the workload mix changes mid-flight.

Algorithm (v1.3.0): 2-Streak Student-t Log-Space EKF (Diagonal O(K), zero
matrices, zero linear solvers). Parameterizes factor costs as alpha_j = exp(theta_j)
so costs stay strictly positive without NNLS, uses exact Student-t redescending
weights to suppress single-tick outliers (e.g. antivirus locks), and opens
process noise via a 2-streak CUSUM gate on sustained speed shifts (e.g. USB
RAM-cache cliffs or thermal throttling).
"""

from __future__ import annotations

import math
import time
from typing import Sequence

from smart_eta.estimator import format_eta as _format_eta

# Core tuned constants (shared across all 8 language ports)
_R0 = 0.04
_NU = 3.0
_Q_BASE = 0.0012
_Q_SHIFT = 0.30
_V_INIT = 1.8
_V_MIN = 0.008
_V_MAX = 4.0
_EPS_MIX = 0.06
_CUSUM_CLIP = 0.70
_CUSUM_THRESH = 0.20
_CUSUM_DRIFT = 0.18
_CUSUM_DECAY = 0.35
_CUSUM_DEADZONE = 0.72
_CUSUM_SCALE = 1.15
_CUSUM_CAP = 4.0
_STEP_CLIP = 1.2
_MIN_ALPHA = 1e-6
_MAX_ALPHA = 1e8
_LO_THETA = math.log(_MIN_ALPHA)
_HI_THETA = math.log(_MAX_ALPHA)
_DUTY_TAU = 40.0
_MIN_DUTY = 0.25
_STALL_THRESHOLD = 2.0
_LOMAX_ALPHA = 2.5
_LOMAX_DENOM = 2.5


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
        "_theta",
        "_v_diag",
        "_initialized",
        "_active_time",
        "_stall_time",
        "_duty_ema",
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
        self._theta = [math.log(10.0)] * self._k
        self._v_diag = [_V_INIT] * self._k
        self._initialized = False
        self._active_time = 0.0
        self._stall_time = 0.0
        self._duty_ema = 1.0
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
            self._theta[j] = min(max(self._theta[j] + math.log(scale_ratio), _LO_THETA), _HI_THETA)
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
        a_duty = 1.0 - math.exp(-dt / _DUTY_TAU)
        if du_sum <= 1e-12:
            self._stall_time += dt
            self._duty_ema = (1.0 - a_duty) * self._duty_ema
            self._is_stalled = self._stall_time >= _STALL_THRESHOLD
        else:
            self._active_time += dt
            self._stall_time = 0.0
            self._duty_ema = (1.0 - a_duty) * self._duty_ema + a_duty
            self._is_stalled = False

            if not self._initialized:
                init_a = min(max(dt / du_sum, _MIN_ALPHA), _MAX_ALPHA)
                init_th = math.log(init_a)
                self._theta = [init_th] * self._k
                self._initialized = True

            alphas = [math.exp(self._theta[j]) for j in range(self._k)]
            pred_dt = max(sum(alphas[j] * du[j] for j in range(self._k)), 1e-9)
            e_t = math.log(dt / pred_dt)

            # 2-Streak CUSUM gate: single outlier stays below deadzone -> shift = 0.0
            c_lr = max(-_CUSUM_CLIP, min(_CUSUM_CLIP, e_t))
            if c_lr > _CUSUM_THRESH:
                self._cusum_pos = min(_CUSUM_CAP, self._cusum_pos + c_lr - _CUSUM_DRIFT)
                self._cusum_neg *= _CUSUM_DECAY
            elif c_lr < -_CUSUM_THRESH:
                self._cusum_neg = min(_CUSUM_CAP, self._cusum_neg - c_lr - _CUSUM_DRIFT)
                self._cusum_pos *= _CUSUM_DECAY
            else:
                self._cusum_pos *= _CUSUM_DECAY
                self._cusum_neg *= _CUSUM_DECAY

            peak_c = max(self._cusum_pos, self._cusum_neg)
            shift = min(1.0, max(0.0, (peak_c - _CUSUM_DEADZONE) / _CUSUM_SCALE))

            h = [
                (1.0 - _EPS_MIX) * ((alphas[j] * du[j]) / pred_dt) + _EPS_MIX * (du[j] / du_sum)
                for j in range(self._k)
            ]

            q_vec = [0.0] * self._k
            hq = 0.0
            for j in range(self._k):
                vj = min(_V_MAX, self._v_diag[j] + _Q_BASE * h[j] + _Q_SHIFT * shift)
                self._v_diag[j] = vj
                qj = vj * h[j]
                q_vec[j] = qj
                hq += h[j] * qj

            s0 = hq + _R0
            w_rob = ((_NU + 1.0) / (_NU + (e_t * e_t) / max(s0, 1e-9))) ** (1.0 - shift)
            r_eff = _R0 / max(w_rob, 0.015)

            s_tot = hq + r_eff
            if s_tot > 1e-12:
                for j in range(self._k):
                    k_gain = q_vec[j] / s_tot
                    step = max(-_STEP_CLIP, min(_STEP_CLIP, k_gain * e_t))
                    self._theta[j] = min(max(self._theta[j] + step, _LO_THETA), _HI_THETA)
                    self._v_diag[j] = min(_V_MAX, max(_V_MIN, self._v_diag[j] - (q_vec[j] * q_vec[j]) / s_tot))

        if not self._initialized:
            return None

        raw_eta = sum(math.exp(self._theta[j]) * max(1.0 - u[j], 0.0) for j in range(self._k))
        raw_eta = raw_eta / max(self._duty_ema, _MIN_DUTY)
        if self._stall_time >= _STALL_THRESHOLD:
            raw_eta += (_LOMAX_ALPHA + self._stall_time) / _LOMAX_DENOM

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
        """Current estimated total seconds per full dimension (alpha = exp(theta) vector)."""
        return tuple(math.exp(th) for th in self._theta)
