"""Multi-stage pipeline and ML-epoch ETA estimator (Consistency-Gated Empirical Bayes).

Combines per-stage SmartETA (handling stalls, bursts, and speed drops inside
the active stage) with consistency-gated Empirical Bayes scaling for future stages:
- When priors are estimated seconds (`priors_are_seconds=True`), scales future
  stages by the observed hardware speed factor when completed stages agree, and
  automatically shrinks back toward stage priors when stages have uncorrelated
  bottlenecks (e.g. fast network + slow disk).
- When priors are relative weights (`priors_are_seconds=False`, e.g. ML epochs),
  detects slow stage-0 JIT/cache warmup (>1.5x slower than stage 1) and adapts
  via recency-weighted EMA.
"""

from __future__ import annotations

import math
import time
from typing import Sequence

from smart_eta.estimator import SmartETA, format_eta as _format_eta

# Core tuned constants (shared across all 8 language ports)
_MIN_RATIO = 1e-4
_CUR_STAGE_FRAC_SEC = 0.12
_CUR_STAGE_WEIGHT_MULT = 1.15
_MULTI_KAPPA_BASE = 0.12
_MULTI_KAPPA_VAR_MULT = 3.5
_SINGLE_KAPPA_BASE = 0.45
_SINGLE_KAPPA_LOG_MULT = 0.35
_WARMUP_RATIO = 1.5
_EMA_ALPHA = 0.45
_WARMUP_LIVE_FRAC = 0.25
_WARMUP_LIVE_MULT = 1.2
_WARMUP_LIVE_CAP = 0.85
_WEIGHT_CUR_FRAC = 0.20
_WEIGHT_CUR_MULT = 0.30


class StageETA:
    """Zero-dependency ETA estimator for multi-stage pipelines and ML epochs.

    Example (pipeline with approximate stage seconds):
        eta = StageETA([20.0, 35.0, 15.0], priors_are_seconds=True)
        eta.start_stage(0, total=download_bytes)
        eta.update(bytes_done)

    Example (10 ML training epochs):
        eta = StageETA([1.0] * 10)
        for epoch in range(10):
            eta.start_stage(epoch, total=num_batches)
            for b in range(num_batches):
                eta.update(b + 1)
    """

    __slots__ = (
        "_priors",
        "_m",
        "_priors_are_seconds",
        "_smoothness",
        "_active_idx",
        "_active_eta",
        "_active_start_t",
        "_stage_completed",
        "_stage_durations",
        "_completed_ratios",
        "_disp_eta",
        "_last_t",
        "_paused_at",
        "_paused_total",
    )

    def __init__(
        self,
        priors: Sequence[float],
        *,
        priors_are_seconds: bool = False,
        smoothness: float = 0.0,
        start_time: float | None = None,
    ) -> None:
        if not priors:
            raise ValueError("priors must contain at least one stage")
        parsed: list[float] = []
        for p in priors:
            v = float(p)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"each prior must be finite and > 0, got {p!r}")
            parsed.append(v)

        sm = float(smoothness)
        if not math.isfinite(sm) or sm < 0.0 or sm > 1.0:
            raise ValueError(f"smoothness must be in [0.0, 1.0], got {smoothness!r}")

        self._priors = parsed
        self._m = len(parsed)
        self._priors_are_seconds = bool(priors_are_seconds)
        self._smoothness = sm
        self._active_idx: int = -1
        self._active_eta: SmartETA | None = None
        self._active_start_t: float = 0.0
        self._stage_completed: list[bool] = [False] * self._m
        self._stage_durations: list[float | None] = [None] * self._m
        self._completed_ratios: list[float] = []
        self._disp_eta: float | None = None
        self._last_t: float | None = float(start_time) if start_time is not None else None
        if self._last_t is not None and not math.isfinite(self._last_t):
            raise ValueError(f"start_time must be finite, got {start_time!r}")
        self._paused_at: float | None = None
        self._paused_total: float = 0.0

    def _effective_time(self, timestamp: float | None) -> float:
        raw_t = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(raw_t):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        if self._paused_at is not None:
            return self._paused_at - self._paused_total
        return raw_t - self._paused_total

    def pause(self, timestamp: float | None = None) -> None:
        """Pause the pipeline clock without inflating ETA."""
        if self._paused_at is not None:
            return
        raw_t = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(raw_t):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        self._paused_at = raw_t

    def resume(self, timestamp: float | None = None) -> None:
        """Resume the pipeline clock after pause()."""
        if self._paused_at is None:
            return
        raw_t = time.monotonic() if timestamp is None else float(timestamp)
        if not math.isfinite(raw_t):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        if raw_t > self._paused_at:
            self._paused_total += raw_t - self._paused_at
        self._paused_at = None

    def finish_stage(self, timestamp: float | None = None) -> None:
        """Mark the currently active stage as complete and record its duration."""
        if self._active_idx < 0 or self._active_eta is None:
            return
        t = self._effective_time(timestamp)
        dur = max(t - self._active_start_t, 0.0)
        idx = self._active_idx
        if not self._stage_completed[idx]:
            self._stage_completed[idx] = True
            self._stage_durations[idx] = dur
            if dur > 0.0:
                self._completed_ratios.append(dur / self._priors[idx])
        self._active_eta = None
        self._active_idx = -1
        self._last_t = t
        if all(self._stage_completed):
            self._disp_eta = 0.0

    def start_stage(
        self,
        index: int,
        total: float,
        *,
        initial: float = 0.0,
        timestamp: float | None = None,
    ) -> None:
        """Start stage `index` with its work `total` (auto-finishes previous active stage)."""
        if not isinstance(index, int) or index < 0 or index >= self._m:
            raise ValueError(f"stage index must be in [0, {self._m - 1}], got {index!r}")
        t = self._effective_time(timestamp)
        if self._active_idx >= 0 and self._active_eta is not None:
            self.finish_stage(timestamp=t + self._paused_total)
        self._active_idx = index
        self._active_start_t = t
        self._active_eta = SmartETA(
            total=total,
            smoothness=0.0,
            initial=initial,
            start_time=t,
        )
        self._last_t = t

    def set_stage_total(self, total: float) -> None:
        """Dynamically update total work of the currently active stage."""
        if self._active_eta is None:
            raise RuntimeError("no active stage; call start_stage() first")
        self._active_eta.set_total(total)

    def _compute_future_eta(self, cur_el: float, cur_frac: float, cur_rem: float) -> float:
        rem_priors = sum(
            self._priors[j]
            for j in range(self._m)
            if j != self._active_idx and not self._stage_completed[j]
        )
        if rem_priors <= 0.0:
            return 0.0

        cur_p = self._priors[self._active_idx]
        cur_ratio = (cur_el + cur_rem) / cur_p

        if self._priors_are_seconds:
            log_vals = [math.log(max(r, _MIN_RATIO)) for r in self._completed_ratios]
            weights = [1.0] * len(self._completed_ratios)
            if cur_frac > _CUR_STAGE_FRAC_SEC:
                log_vals.append(math.log(max(cur_ratio, _MIN_RATIO)))
                weights.append(min(1.0, cur_frac * _CUR_STAGE_WEIGHT_MULT))

            if not log_vals:
                scale = 1.0
            else:
                w_tot = sum(weights)
                log_mean = sum(w * lv for w, lv in zip(weights, log_vals)) / w_tot
                if len(log_vals) >= 2:
                    var = sum(w * (lv - log_mean) ** 2 for w, lv in zip(weights, log_vals)) / w_tot
                    eff_kappa = _MULTI_KAPPA_BASE + _MULTI_KAPPA_VAR_MULT * var
                else:
                    eff_kappa = _SINGLE_KAPPA_BASE + _SINGLE_KAPPA_LOG_MULT * abs(log_mean)
                scale = math.exp((w_tot * log_mean) / (w_tot + eff_kappa))
            return rem_priors * scale

        # Relative weights mode (no prior seconds, e.g. ML epochs)
        if not self._completed_ratios:
            scale = cur_ratio
        else:
            ema_r = self._completed_ratios[0]
            for j in range(1, len(self._completed_ratios)):
                r = self._completed_ratios[j]
                if j == 1 and self._completed_ratios[0] > _WARMUP_RATIO * r:
                    ema_r = r
                else:
                    ema_r = (1.0 - _EMA_ALPHA) * ema_r + _EMA_ALPHA * r

            if (
                len(self._completed_ratios) == 1
                and cur_frac > _WARMUP_LIVE_FRAC
                and self._completed_ratios[0] > _WARMUP_RATIO * cur_ratio
            ):
                w_cur = min(_WARMUP_LIVE_CAP, cur_frac * _WARMUP_LIVE_MULT)
                scale = (1.0 - w_cur) * ema_r + w_cur * cur_ratio
            elif cur_frac > _WEIGHT_CUR_FRAC:
                w_cur = _WEIGHT_CUR_MULT * cur_frac
                scale = (1.0 - w_cur) * ema_r + w_cur * cur_ratio
            else:
                scale = ema_r
        return rem_priors * scale

    def update(self, completed: float, timestamp: float | None = None) -> float | None:
        """Update active stage progress and return total pipeline ETA in seconds."""
        if self._active_eta is None or self._active_idx < 0:
            raise RuntimeError("no active stage; call start_stage() first")
        t = self._effective_time(timestamp)
        dt = (t - self._last_t) if self._last_t is not None else 0.0
        self._last_t = t

        cur_rem = self._active_eta.update(completed, timestamp=t)
        if cur_rem is None:
            return self._disp_eta

        cur_el = max(t - self._active_start_t, 0.0)
        cur_frac = self._active_eta.progress
        future_eta = self._compute_future_eta(cur_el, cur_frac, cur_rem)
        raw_eta = cur_rem + future_eta

        if self._smoothness > 0.0 and self._disp_eta is not None and dt > 0.0:
            expected = max(self._disp_eta - dt, 0.0)
            tau_disp = 1.0 + 6.0 * self._smoothness
            a_disp = 1.0 - math.exp(-dt / tau_disp)
            self._disp_eta = expected + a_disp * (raw_eta - expected)
        else:
            self._disp_eta = raw_eta

        return self._disp_eta

    def advance(self, delta: float, timestamp: float | None = None) -> float | None:
        """Advance active stage progress by delta and return total pipeline ETA."""
        if self._active_eta is None:
            raise RuntimeError("no active stage; call start_stage() first")
        return self.update(self._active_eta.completed + delta, timestamp=timestamp)

    def predict(self, timestamp: float | None = None) -> float | None:
        """Side-effect-free pipeline ETA query for high-frequency UI render loops."""
        if all(self._stage_completed):
            return 0.0
        if self._active_eta is None or self._active_idx < 0:
            return self._disp_eta
        t = self._effective_time(timestamp)
        cur_rem = self._active_eta.predict(timestamp=t)
        if cur_rem is None:
            return self._disp_eta
        cur_el = max(t - self._active_start_t, 0.0)
        cur_frac = self._active_eta.progress
        return cur_rem + self._compute_future_eta(cur_el, cur_frac, cur_rem)

    def format_eta(self) -> str:
        """Format current total pipeline ETA using the standard smart-eta formatter."""
        return _format_eta(self._disp_eta)

    @property
    def eta_seconds(self) -> float | None:
        return self._disp_eta

    @property
    def stage_eta_seconds(self) -> float | None:
        return self._active_eta.eta_seconds if self._active_eta is not None else None

    @property
    def stage_index(self) -> int:
        return self._active_idx

    @property
    def stage_count(self) -> int:
        return self._m

    @property
    def progress(self) -> float:
        total_w = sum(self._priors)
        done_w = 0.0
        for j in range(self._m):
            if self._stage_completed[j]:
                done_w += self._priors[j]
            elif j == self._active_idx and self._active_eta is not None:
                done_w += self._priors[j] * self._active_eta.progress
        return min(max(done_w / total_w, 0.0), 1.0)

    @property
    def is_done(self) -> bool:
        return all(self._stage_completed)

    @property
    def is_paused(self) -> bool:
        return self._paused_at is not None

    @property
    def stage_durations(self) -> tuple[float | None, ...]:
        """Recorded actual duration (seconds) of each completed stage, or None if unfinished."""
        return tuple(self._stage_durations)
