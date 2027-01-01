"""Multi-stage pipeline and ML-epoch ETA estimator (Pure James-Stein + Fenton-Wilkinson).

Combines per-stage SmartETA (handling stalls, bursts, and speed drops inside
the active stage) with:
- When priors are estimated seconds (`priors_are_seconds=True`): Pure James-Stein
  SNR Empirical Bayes shrinkage + Fenton-Wilkinson multi-stage sum correction +
  stall-discounted stage reliability weights + smooth cold-start boundary prior.
- When priors are relative weights (`priors_are_seconds=False`, e.g. ML epochs):
  stage-0 JIT/cache warmup detection (>1.5x slower than stage 1), recency-weighted
  EMA, and shrunken linear drift tracking for thermal throttling.
"""

from __future__ import annotations

import math
import time
from typing import Sequence

from smart_eta.estimator import SmartETA, format_eta as _format_eta

# Core tuned constants (shared across all 8 language ports)
_MIN_RATIO = 1e-4
_COLD_PRIOR_FRAC = 0.20
_COLD_PRIOR_TAU = 0.05
_CUR_WEIGHT_HALF = 0.08
_MIN_STALL_WEIGHT = 0.25
_SEC_CUR_FRAC = 0.06
_SEC_WARMUP_RATIO = 1.6
_SEC_WARMUP_WEIGHT = 0.20
_SINGLE_SIGMA_BASE = 0.50
_SINGLE_SIGMA_LOG_MULT = 0.40
_FW_SCALE = 0.40
_FW_SIG_CAP = 0.60
_WARMUP_RATIO = 1.5
_EMA_ALPHA = 0.45
_WARMUP_LIVE_FRAC = 0.25
_WARMUP_LIVE_MULT = 1.2
_WARMUP_LIVE_CAP = 0.85
_WEIGHT_CUR_FRAC = 0.20
_WEIGHT_CUR_MULT = 0.30
_DRIFT_SHRINK_C = 2.5
_DRIFT_MIN = -0.04
_DRIFT_MAX = 0.05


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
        "_active_stalled_ticks",
        "_active_total_ticks",
        "_stage_completed",
        "_stage_durations",
        "_completed_ratios",
        "_completed_log_ratios",
        "_completed_weights",
        "_completed_indices",
        "_last_scale",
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
        self._active_stalled_ticks: int = 0
        self._active_total_ticks: int = 0
        self._stage_completed: list[bool] = [False] * self._m
        self._stage_durations: list[float | None] = [None] * self._m
        self._completed_ratios: list[float] = []
        self._completed_log_ratios: list[float] = []
        self._completed_weights: list[float] = []
        self._completed_indices: list[int] = []
        self._last_scale: float = 1.0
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
                r_done = dur / self._priors[idx]
                rho = 1.0 - (self._active_stalled_ticks / max(self._active_total_ticks, 1))
                self._completed_ratios.append(r_done)
                self._completed_log_ratios.append(math.log(max(r_done, _MIN_RATIO)))
                self._completed_weights.append(max(_MIN_STALL_WEIGHT, rho * rho))
                self._completed_indices.append(idx)
        self._active_eta = None
        self._active_idx = -1
        self._active_stalled_ticks = 0
        self._active_total_ticks = 0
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
        self._active_stalled_ticks = 0
        self._active_total_ticks = 0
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

    def _compute_stage_and_future(
        self, cur_el: float, cur_frac: float, cur_rem: float, mutate_scale: bool
    ) -> tuple[float, float]:
        cur_p = self._priors[self._active_idx]

        # Cold-start prior ONLY when priors_are_seconds=True
        if self._priors_are_seconds and cur_frac < _COLD_PRIOR_FRAC:
            prior_cur_rem = max(cur_p * self._last_scale - cur_el, 0.0)
            lam_cold = math.exp(-cur_frac / _COLD_PRIOR_TAU)
            cur_rem_eff = (1.0 - lam_cold) * cur_rem + lam_cold * prior_cur_rem
        else:
            cur_rem_eff = cur_rem

        rem_list = [
            self._priors[j]
            for j in range(self._m)
            if j != self._active_idx and not self._stage_completed[j]
        ]
        p_rem = sum(rem_list)
        if p_rem <= 0.0:
            return cur_rem_eff, 0.0

        cur_ratio = max((cur_el + cur_rem_eff) / cur_p, _MIN_RATIO)
        cur_rho = 1.0 - (self._active_stalled_ticks / max(self._active_total_ticks, 1))
        w_cur_base = (cur_frac * cur_frac) / (cur_frac * cur_frac + _CUR_WEIGHT_HALF)
        w_cur = w_cur_base * max(_MIN_STALL_WEIGHT, cur_rho * cur_rho)

        if self._priors_are_seconds:
            ys = list(self._completed_log_ratios)
            ws = list(self._completed_weights)
            if len(self._completed_ratios) >= 2 and self._completed_ratios[0] > _SEC_WARMUP_RATIO * self._completed_ratios[1]:
                ws[0] = min(ws[0], _SEC_WARMUP_WEIGHT)
            if cur_frac > _SEC_CUR_FRAC:
                ys.append(math.log(cur_ratio))
                ws.append(w_cur)

            w_sum = sum(ws)
            if w_sum <= 1e-6:
                scale = 1.0
            else:
                y_bar = sum(w * y for w, y in zip(ws, ys)) / w_sum
                w_sq = sum(w * w for w in ws)
                n_eff = (w_sum * w_sum) / max(w_sq, 1e-9)
                if n_eff >= 1.5 and len(ys) >= 2:
                    denom = max(w_sum - w_sq / w_sum, 0.5)
                    s_y2 = sum(w * (y - y_bar) ** 2 for w, y in zip(ws, ys)) / denom
                    sigma_bar2 = s_y2 / w_sum
                else:
                    s_y2 = 0.15
                    sigma_bar2 = _SINGLE_SIGMA_BASE + _SINGLE_SIGMA_LOG_MULT * abs(y_bar)

                tau2 = max(0.0, y_bar * y_bar - sigma_bar2)
                mu_eb = (tau2 / (tau2 + sigma_bar2)) * y_bar if (tau2 + sigma_bar2) > 1e-9 else 0.0

                delta_fw = 0.0
                if len(rem_list) >= 2 and s_y2 > 1e-4 and n_eff >= 1.5:
                    h_rem = sum(p * p for p in rem_list) / (p_rem * p_rem)
                    sig_cap = min(s_y2, _FW_SIG_CAP)
                    delta_fw = _FW_SCALE * (
                        0.5 * sig_cap - 0.5 * math.log(1.0 + h_rem * (math.exp(sig_cap) - 1.0))
                    )
                scale = math.exp(mu_eb + delta_fw)

            if mutate_scale:
                self._last_scale = scale
            return cur_rem_eff, p_rem * scale

        # Relative weights mode (ML epochs / equal weights)
        if not self._completed_ratios:
            scale = cur_ratio
            if mutate_scale:
                self._last_scale = scale
            return cur_rem_eff, p_rem * scale

        start_k = (
            1
            if (len(self._completed_ratios) >= 2 and self._completed_ratios[0] > _WARMUP_RATIO * self._completed_ratios[1])
            else 0
        )
        eff_r = self._completed_ratios[start_k:]
        eff_y = self._completed_log_ratios[start_k:]
        eff_idx = self._completed_indices[start_k:]

        ema_r = eff_r[0]
        for r in eff_r[1:]:
            ema_r = (1.0 - _EMA_ALPHA) * ema_r + _EMA_ALPHA * r

        if (
            len(self._completed_ratios) == 1
            and cur_frac > _WARMUP_LIVE_FRAC
            and self._completed_ratios[0] > _WARMUP_RATIO * cur_ratio
        ):
            w_b = min(_WARMUP_LIVE_CAP, cur_frac * _WARMUP_LIVE_MULT)
            base_r = (1.0 - w_b) * ema_r + w_b * cur_ratio
        elif cur_frac > _WEIGHT_CUR_FRAC:
            w_b = _WEIGHT_CUR_MULT * cur_frac
            base_r = (1.0 - w_b) * ema_r + w_b * cur_ratio
        else:
            base_r = ema_r

        # Shrunken linear drift for thermal throttling in ML epochs
        b_eff = 0.0
        n_eff_y = len(eff_y)
        if n_eff_y >= 3:
            xm = sum(eff_idx) / n_eff_y
            ym = sum(eff_y) / n_eff_y
            sxx = sum((x - xm) ** 2 for x in eff_idx)
            if sxx > 0.5:
                sxy = sum((x - xm) * (y - ym) for x, y in zip(eff_idx, eff_y))
                b_hat = sxy / sxx
                sse = sum((y - (ym + b_hat * (x - xm))) ** 2 for x, y in zip(eff_idx, eff_y))
                s2 = sse / max(n_eff_y - 2, 1)
                se_b = math.sqrt(max(s2 / sxx, 1e-8))
                t_stat = abs(b_hat) / max(se_b, 1e-3)
                shrink = max(0.0, 1.0 - _DRIFT_SHRINK_C / max(t_stat * t_stat, 1e-6))
                b_eff = max(_DRIFT_MIN, min(_DRIFT_MAX, b_hat * shrink))

        if mutate_scale:
            self._last_scale = base_r

        if abs(b_eff) > 1e-4:
            future_eta = sum(
                pr * base_r * math.exp(b_eff * min(step_i, 10))
                for step_i, pr in enumerate(rem_list, start=1)
            )
        else:
            future_eta = p_rem * base_r
        return cur_rem_eff, future_eta

    def update(self, completed: float, timestamp: float | None = None) -> float | None:
        """Update active stage progress and return total pipeline ETA in seconds."""
        if self._active_eta is None or self._active_idx < 0:
            raise RuntimeError("no active stage; call start_stage() first")
        t = self._effective_time(timestamp)
        dt = (t - self._last_t) if self._last_t is not None else 0.0
        self._last_t = t

        cur_rem = self._active_eta.update(completed, timestamp=t)
        self._active_total_ticks += 1
        if self._active_eta.is_stalled:
            self._active_stalled_ticks += 1
        if cur_rem is None:
            return self._disp_eta

        cur_el = max(t - self._active_start_t, 0.0)
        cur_frac = self._active_eta.progress or 0.0
        cur_rem_eff, future_eta = self._compute_stage_and_future(cur_el, cur_frac, cur_rem, mutate_scale=True)
        raw_eta = cur_rem_eff + future_eta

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
        cur_frac = self._active_eta.progress or 0.0
        cur_rem_eff, future_eta = self._compute_stage_and_future(cur_el, cur_frac, cur_rem, mutate_scale=False)
        return cur_rem_eff + future_eta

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
                done_w += self._priors[j] * (self._active_eta.progress or 0.0)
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
