"""Standalone, zero-dependency intelligent progress & ETA estimator (SmartETA).

Pure Python standard library (``math``, ``time``, ``dataclasses``, ``typing``),
compatible with Python 3.8+, O(1) memory, ~4.5 us per update (~0.1 us with
``min_update_interval > 0``), and designed for 1:1 cross-language parity across
Python, TypeScript, Rust, C#, Go, C99/C++17, Java, and Kotlin.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

_EPS = 1e-9
_UNSET = object()
_MAX_FORMATTABLE_SECS = 9_007_199_254_740_992.0  # 2^53
_exp = math.exp
_floor = math.floor
_isfinite = math.isfinite
_log = math.log
_sqrt = math.sqrt


def _ou_phi(x: float) -> float:
    if x < 1e-3:
        return 1.0 - 0.5 * x + (x * x) / 6.0
    if x > 40.0:
        return 1.0 / x
    return (1.0 - _exp(-x)) / x


def _ou_g(x: float) -> float:
    if x < 0.02:
        return (2.0 / 3.0) * x - 0.5 * x * x + (7.0 / 30.0) * x * x * x
    if x > 35.0:
        return (2.0 * x - 3.0) / (x * x)
    ex = _exp(-x)
    return (2.0 * x - 3.0 + 4.0 * ex - ex * ex) / (x * x)


@dataclass(frozen=True)
class ETASnapshot:
    """Immutable snapshot of current progress and ETA estimates."""

    completed: float
    total: Optional[float]
    remaining: Optional[float]
    progress: Optional[float]
    elapsed_seconds: float
    eta_seconds: Optional[float]
    speed: Optional[float]
    is_stalled: bool
    is_finished: bool
    eta_formatted: str
    is_paused: bool = False
    eta_p10: Optional[float] = None
    eta_p90: Optional[float] = None


class SmartETA:
    """Intelligent, unit-agnostic ETA and speed estimator for progress bars & downloads.

    Works with any monotonic work units (bytes downloaded, bytes copied/compressed,
    frames rendered, ML steps, DB rows). Requires zero third-party dependencies.

    Args:
        total: Total work units (e.g., file size in bytes), or ``None`` if unknown.
            When provided, must be finite and >= 0.
        start_time: Optional monotonic start timestamp (seconds). Defaults to ``time.monotonic()``.
        smoothness: Optional UI display smoothing in ``[0.0, 1.0]``.
            ``0.0`` (default) gives maximum raw accuracy. Higher values (e.g. ``0.3`` to ``0.6``)
            gently damp sudden jumps in the displayed ETA without adding steady-state lag.
        min_update_interval: Optional minimum interval (seconds) between full recalculations
            (e.g. ``0.05`` when calling ``update()`` inside a tight chunk loop). ``0.0`` updates
            on every call.
        initial: Optional starting completed work offset (e.g. resuming a download at 6 GB
            or an ML checkpoint at epoch 50). Must be finite and >= 0.
    """

    __slots__ = (
        "total",
        "initial",
        "smoothness",
        "min_update_interval",
        "completed",
        "elapsed",
        "estimated_speed",
        "eta_seconds",
        "_start_time",
        "_prev_t",
        "_prev_c",
        "_last_t",
        "_base_eta",
        "_paused_at",
        "_paused_total",
        "_num_f",
        "_den_f",
        "_num_m",
        "_den_m",
        "_num_s",
        "_den_s",
        "_act_num",
        "_act_den",
        "_v_active",
        "_vol_var",
        "_mu_log",
        "_x_prev",
        "_cov1",
        "_var1",
        "_n_act",
        "_cusum_pos",
        "_cusum_neg",
        "_stall_dur",
        "_stall_ema_num",
        "_stall_ema_den",
        "_is_stalled",
        "_smooth_t_end",
        "_last_active_t",
        "_burst_count",
        "_burst_interval_ema",
        "_burst_interval_var",
        "_low_flow_dur",
        "_low_flow_c0",
        "_low_flow_t0",
        "_low_flow_v_ema",
        "_low_flow_v_var",
        "eta_p10",
        "eta_p90",
        "_unc_b_dc",
        "_unc_b_dt",
        "_unc_mu_x",
        "_unc_prev_xb",
        "_unc_has_xb",
        "_unc_sig_x2",
        "_unc_sig_diff2",
        "_unc_n_b",
        "_unc_theta",
        "_unc_q_up",
        "_unc_q_lo",
        "_unc_slot_s_t",
        "_unc_slot_s_c",
        "_unc_slot_s_v",
        "_unc_slot_s_sig",
        "_unc_slot_m_t",
        "_unc_slot_m_c",
        "_unc_slot_m_v",
        "_unc_slot_m_sig",
    )

    # Empirically tuned constants (exact 1:1 parity across all 8 language ports).
    _TAU_FAST = 0.8093
    _TAU_MID = 21.8106
    _TAU_SLOW = 45.0000
    _HORIZON_SCALE = 52.0505
    _HORIZON_POWER = 1.4178
    _RAMP_TAU = 22.9202
    _RAMP_GAIN = 4.0000
    _VOL_DAMPING = 0.6897
    _ACF_GAIN = 1.2597
    _REGIME_NEG_THRESH = 1.6761
    _REGIME_POS_THRESH = 1.3201
    _REGIME_SLOPE = 1.2563
    _W_FAST_MAX = 0.9167
    _W_MID_BASE = 0.1446
    _W_SLOW_BASE = 0.2148
    _STALL_ALPHA = 3.0545
    _STALL_BETA = 2.1296
    _STALL_DUTY_WEIGHT = 0.2832
    _JENSEN_BOOST = 0.0384
    _UNC_Q_UP_INIT = 1.282 * 1.25
    _UNC_Q_LO_INIT = 1.282 * 2.00
    _UNC_ACI_GAMMA_S = 0.12
    _UNC_ACI_GAMMA_M = 0.15
    _LOMAX_P10_MULT = (1.0 - 0.10) ** (-1.0 / 2.1296) - 1.0
    _LOMAX_P90_MULT = (1.0 - 0.90) ** (-1.0 / 2.1296) - 1.0

    def __init__(
        self,
        total: Optional[float],
        start_time: Optional[float] = None,
        *,
        smoothness: float = 0.0,
        min_update_interval: float = 0.0,
        initial: float = 0.0,
    ) -> None:
        sm = float(smoothness)
        mui = float(min_update_interval)
        if not _isfinite(sm):
            raise ValueError("smoothness must be finite")
        if not _isfinite(mui) or mui < 0.0:
            raise ValueError("min_update_interval must be finite and >= 0")

        self.smoothness = 0.0 if sm <= 0.0 else (1.0 if sm >= 1.0 else sm)
        self.min_update_interval = 0.0 if mui == 0.0 else mui
        self.total: Optional[float] = None
        self.initial: float = 0.0
        self.reset(total=total, start_time=start_time, initial=initial)

    def reset(
        self,
        total: object = _UNSET,
        start_time: Optional[float] = None,
        *,
        initial: float = 0.0,
    ) -> None:
        """Atomically reset all internal state for a new transfer/task."""
        raw_total = self.total if total is _UNSET else total
        if raw_total is not None:
            tot = float(raw_total)  # type: ignore[arg-type]
            if not _isfinite(tot) or tot < 0.0:
                raise ValueError("total must be finite and >= 0")
            tot = 0.0 if tot == 0.0 else tot
        else:
            tot = None

        init_c = float(initial)
        if not _isfinite(init_c) or init_c < 0.0:
            raise ValueError("initial must be finite and >= 0")
        init_c = 0.0 if init_c == 0.0 else init_c

        t0 = time.monotonic() if start_time is None else float(start_time)
        if not _isfinite(t0):
            raise ValueError("start_time must be finite")
        t0 = 0.0 if t0 == 0.0 else t0

        finished_on_start = tot is not None and (tot <= 0.0 or init_c >= tot)
        init_eta: Optional[float] = 0.0 if finished_on_start else None

        self.total = tot
        self.initial = init_c
        self._start_time = t0
        self._prev_t = t0
        self._prev_c = init_c
        self._last_t = t0
        self._base_eta: Optional[float] = init_eta
        self._paused_at: Optional[float] = None
        self._paused_total: float = 0.0

        self._num_f = self._den_f = 0.0
        self._num_m = self._den_m = 0.0
        self._num_s = self._den_s = 0.0

        self._act_num = self._act_den = self._v_active = 0.0

        self._vol_var = 0.04
        self._mu_log = 0.0
        self._x_prev: Optional[float] = None
        self._cov1 = 0.02
        self._var1 = 0.05
        self._n_act = 0.0

        self._cusum_pos = self._cusum_neg = 0.0

        self._stall_dur = self._stall_ema_num = self._stall_ema_den = 0.0
        self._is_stalled = False
        self._smooth_t_end: Optional[float] = t0 if finished_on_start else None

        self._last_active_t = t0
        self._burst_count = 0.0
        self._burst_interval_ema = 0.0
        self._burst_interval_var = 0.0

        self._low_flow_dur = 0.0
        self._low_flow_c0 = init_c
        self._low_flow_t0 = t0
        self._low_flow_v_ema = 0.0
        self._low_flow_v_var = 0.0

        self.completed = init_c
        self.elapsed = 0.0
        self.estimated_speed: Optional[float] = None
        self.eta_seconds: Optional[float] = init_eta
        self.eta_p10: Optional[float] = init_eta
        self.eta_p90: Optional[float] = init_eta

        self._unc_b_dc = 0.0
        self._unc_b_dt = 0.0
        self._unc_mu_x = 0.0
        self._unc_prev_xb = 0.0
        self._unc_has_xb = False
        self._unc_sig_x2 = 0.12
        self._unc_sig_diff2 = 0.015
        self._unc_n_b = 0.0
        self._unc_theta = 0.05
        self._unc_q_up = self._UNC_Q_UP_INIT
        self._unc_q_lo = self._UNC_Q_LO_INIT
        self._unc_slot_s_t: Optional[float] = None
        self._unc_slot_s_c = 0.0
        self._unc_slot_s_v = 0.0
        self._unc_slot_s_sig = 0.06
        self._unc_slot_m_t: Optional[float] = None
        self._unc_slot_m_c = 0.0
        self._unc_slot_m_v = 0.0
        self._unc_slot_m_sig = 0.06

    def set_total(self, total: Optional[float]) -> Optional[float]:
        """Dynamically update total work units mid-run without resetting learned speed."""
        if total is None:
            self.total = None
            self._base_eta = None
            self._smooth_t_end = None
            self.eta_seconds = None
            self.eta_p10 = None
            self.eta_p90 = None
            return None

        tot = float(total)
        if not _isfinite(tot) or tot < 0.0:
            raise ValueError("total must be finite and >= 0")
        tot = 0.0 if tot == 0.0 else tot
        self.total = tot

        if tot <= 0.0 or self.completed >= tot:
            self._is_stalled = False
            self._base_eta = 0.0
            self._smooth_t_end = self._last_t
            self.eta_seconds = 0.0
            self.eta_p10 = 0.0
            self.eta_p90 = 0.0
            return 0.0

        if self.estimated_speed is not None and self.estimated_speed > _EPS:
            rem = tot - self.completed
            eta = rem / self.estimated_speed
            if _isfinite(eta):
                self._base_eta = eta
                self._smooth_t_end = self._last_t + eta
                self.eta_seconds = eta
                self._compute_uncertainty_bounds(eta)
                return eta
        return self.eta_seconds

    def pause(self, timestamp: Optional[float] = None) -> None:
        """Pause elapsed time & speed tracking (e.g., user pause, sleep, ML validation)."""
        if self._paused_at is not None:
            return
        t = time.monotonic() if timestamp is None else float(timestamp)
        if not _isfinite(t):
            return
        self._paused_at = t if t >= self._last_t else self._last_t

    def resume(self, timestamp: Optional[float] = None) -> None:
        """Resume tracking after ``pause()``, excluding paused duration from EMAs & elapsed."""
        if self._paused_at is None:
            return
        t = time.monotonic() if timestamp is None else float(timestamp)
        if not _isfinite(t):
            return
        pause_dur = t - self._paused_at
        if pause_dur < 0.0:
            pause_dur = 0.0
        self._paused_total += pause_dur
        self._prev_t += pause_dur
        self._last_t += pause_dur
        self._last_active_t += pause_dur
        self._low_flow_t0 += pause_dur
        if self._smooth_t_end is not None:
            self._smooth_t_end += pause_dur
        if self._unc_slot_s_t is not None:
            self._unc_slot_s_t += pause_dur
        if self._unc_slot_m_t is not None:
            self._unc_slot_m_t += pause_dur
        self._paused_at = None

    @property
    def is_paused(self) -> bool:
        """Whether the estimator is currently paused."""
        return self._paused_at is not None

    def predict(self, timestamp: Optional[float] = None) -> Optional[float]:
        """Side-effect-free ETA countdown for high-frequency UI rendering (e.g., 60 Hz).

        Does not mutate internal state or trigger stall detection between discrete updates.
        """
        if self.is_finished:
            return 0.0
        if self.eta_seconds is None:
            return None
        if self._paused_at is not None:
            return self.eta_seconds
        t = time.monotonic() if timestamp is None else float(timestamp)
        if not _isfinite(t):
            return self.eta_seconds
        dt_since = t - self._last_t
        if dt_since <= 0.0:
            return self.eta_seconds
        out = self.eta_seconds - dt_since
        return out if out > 0.0 else 0.0

    def _apply_display_smoothing(self, raw_eta: float, t: float, dt: float) -> float:
        if self.smoothness <= 0.0:
            return raw_eta
        t_end_raw = t + raw_eta
        if self._smooth_t_end is None:
            self._smooth_t_end = t_end_raw if t_end_raw > t else t
            return raw_eta
        tau_disp = 0.5 + 11.5 * (self.smoothness * self.smoothness)
        alpha = 1.0 - _exp(-dt / tau_disp)
        blended = (1.0 - alpha) * self._smooth_t_end + alpha * t_end_raw
        next_end = blended if blended > t else t
        self._smooth_t_end = next_end
        return next_end - t

    def update(self, completed: float, timestamp: Optional[float] = None) -> Optional[float]:
        """Update with cumulative completed units and return estimated remaining seconds."""
        if self._paused_at is not None:
            return self.eta_seconds

        t = time.monotonic() if timestamp is None else float(timestamp)
        comp = float(completed)
        if not _isfinite(comp) or not _isfinite(t):
            return self.eta_seconds

        c = comp if comp > self.completed else self.completed
        c = 0.0 if c == 0.0 else c
        self.completed = c

        if self.total is not None and (self.total <= 0.0 or c >= self.total):
            if t > self._last_t:
                self._last_t = t
            if t > self._prev_t:
                self._prev_t = t
            self._prev_c = c
            el = self._last_t - self._start_time - self._paused_total
            self.elapsed = el if el > 0.0 else 0.0
            self._is_stalled = False
            self._smooth_t_end = self._last_t
            self._base_eta = 0.0
            self.eta_seconds = 0.0
            self.eta_p10 = 0.0
            self.eta_p90 = 0.0
            return 0.0

        if t <= self._last_t:
            return self.eta_seconds

        dt = t - self._prev_t
        if dt <= 0.0:
            return self.eta_seconds

        if self.min_update_interval > 0.0 and dt < self.min_update_interval and self._base_eta is not None:
            self._last_t = t
            el = t - self._start_time - self._paused_total
            self.elapsed = el if el > 0.0 else 0.0
            fast_eta = self._base_eta - dt
            if fast_eta < 0.0:
                fast_eta = 0.0
            self.eta_seconds = fast_eta
            return fast_eta

        dc = c - self._prev_c
        self._last_t = t
        self._prev_t = t
        self._prev_c = c
        elapsed = t - self._start_time - self._paused_total
        self.elapsed = elapsed if elapsed > 0.0 else 0.0

        if self.elapsed <= 0.0:
            return self.eta_seconds

        work_done = c - self.initial
        if work_done < 0.0:
            work_done = 0.0

        v_inst = dc / dt
        v_cum = work_done / self.elapsed if work_done > 0.0 else 0.0

        # Bias-corrected continuous-time multi-scale EMAs
        df = _exp(-dt / self._TAU_FAST)
        dm = _exp(-dt / self._TAU_MID)
        ds = _exp(-dt / self._TAU_SLOW)

        self._num_f = df * self._num_f + dc
        self._den_f = df * self._den_f + dt
        self._num_m = dm * self._num_m + dc
        self._den_m = dm * self._den_m + dt
        self._num_s = ds * self._num_s + dc
        self._den_s = ds * self._den_s + dt

        vf_raw = self._num_f / self._den_f if self._den_f > _EPS else 0.0
        vm_raw = self._num_m / self._den_m if self._den_m > _EPS else 0.0
        vs_raw = self._num_s / self._den_s if self._den_s > _EPS else 0.0

        # Detect temporary stall / disconnect
        v_ref = self._v_active if self._v_active > _EPS else max(v_cum, vm_raw, _EPS)
        raw_stalled = dc <= 0.0 or v_inst < 0.05 * v_ref

        # Unstick false stall on steady lower-speed active tier (e.g., USB flash after RAM cache)
        if raw_stalled and dc > 0.0:
            if self._low_flow_dur == 0.0:
                self._low_flow_c0 = c - dc
                self._low_flow_t0 = t - dt
                self._low_flow_v_ema = v_inst
                self._low_flow_v_var = 0.0
            else:
                dv_lf = _log(max(v_inst, _EPS) / max(self._low_flow_v_ema, _EPS))
                self._low_flow_v_ema = 0.7 * self._low_flow_v_ema + 0.3 * v_inst
                self._low_flow_v_var = 0.7 * self._low_flow_v_var + 0.3 * min(dv_lf * dv_lf, 4.0)
            self._low_flow_dur += dt
            if self._low_flow_dur >= 5.0 and _sqrt(max(self._low_flow_v_var, 0.0)) <= 0.28:
                raw_stalled = False
                v_tier = max((c - self._low_flow_c0) / max(t - self._low_flow_t0, dt), v_inst)
                self._v_active = v_tier
                self._act_den = min(self._act_den, self._low_flow_dur)
                self._act_num = v_tier * self._act_den
                self._low_flow_dur = 0.0
        else:
            self._low_flow_dur = 0.0

        stalled = raw_stalled
        self._is_stalled = stalled

        ds_ema = _exp(-dt / 50.0)
        self._stall_ema_num = ds_ema * self._stall_ema_num + (dt if stalled else 0.0)
        self._stall_ema_den = ds_ema * self._stall_ema_den + dt

        if stalled:
            self._stall_dur += dt
        else:
            gap = t - self._last_active_t
            if self._stall_dur > 0.0 and gap > dt * 1.5:
                self._burst_count += 1.0
                if self._burst_count == 1.0:
                    self._burst_interval_ema = gap
                    self._burst_interval_var = 0.0
                else:
                    diff_g = gap - self._burst_interval_ema
                    self._burst_interval_ema = 0.7 * self._burst_interval_ema + 0.3 * gap
                    self._burst_interval_var = 0.7 * self._burst_interval_var + 0.3 * (diff_g * diff_g)
            elif self._stall_dur == 0.0:
                self._burst_count = max(0.0, self._burst_count - 0.5)

            cv_gap = _sqrt(max(self._burst_interval_var, 0.0)) / max(self._burst_interval_ema, _EPS)
            chunked_confirmed = self._burst_count >= 3.0 and cv_gap < 0.65

            eff_dt_act = gap if (chunked_confirmed and self._stall_dur > 0.0) else dt
            self._last_active_t = t
            self._stall_dur = 0.0

            da = _exp(-eff_dt_act / 25.0)
            self._act_num = da * self._act_num + dc
            self._act_den = da * self._act_den + eff_dt_act
            self._v_active = self._act_num / self._act_den

            if v_inst > _EPS and vs_raw > _EPS and v_cum > _EPS:
                v_obs = (dc / eff_dt_act) if chunked_confirmed else v_inst
                v_obs_safe = v_obs if v_obs > _EPS else _EPS
                dev = _log(v_obs_safe / vs_raw)
                c_dec = _exp(-dt / 60.0)
                a_v = 1.0 - c_dec
                self._vol_var = c_dec * self._vol_var + a_v * min(dev * dev, 4.0)

                x_inst = _log(v_obs_safe)
                if self._x_prev is None:
                    self._mu_log = x_inst
                    self._x_prev = x_inst
                else:
                    d_prev = self._x_prev - self._mu_log
                    self._mu_log = c_dec * self._mu_log + a_v * x_inst
                    d_curr = x_inst - self._mu_log
                    self._var1 = c_dec * self._var1 + a_v * min(d_curr * d_curr, 5.0)
                    self._cov1 = c_dec * self._cov1 + a_v * max(min(d_prev * d_curr, 5.0), -2.0)
                    self._x_prev = x_inst
                    self._n_act += 1.0

                diff_cum = max(min(_log(v_obs_safe / v_cum), 2.0), -2.0)
                self._cusum_pos = max(0.0, c_dec * self._cusum_pos + (diff_cum - 0.15) * dt)
                self._cusum_neg = max(0.0, c_dec * self._cusum_neg + (-diff_cum - 0.15) * dt)

        cv_gap = _sqrt(max(self._burst_interval_var, 0.0)) / max(self._burst_interval_ema, _EPS)
        is_chunked_mode = (
            self._burst_count >= 3.0
            and cv_gap < 0.65
            and self._stall_dur <= 1.5 * max(self._burst_interval_ema, 2.0)
        )

        if v_cum <= _EPS:
            self._smooth_t_end = None
            self._base_eta = None
            self.eta_seconds = None
            self.eta_p10 = None
            self.eta_p90 = None
            return None

        floor_v = v_cum * 0.03
        v_fast = vf_raw if vf_raw > floor_v else floor_v
        v_mid = vm_raw if vm_raw > floor_v else floor_v
        v_slow = vs_raw if vs_raw > floor_v else floor_v

        shrink = self._n_act / (self._n_act + 12.0)
        acf1 = max(min(self._cov1 / max(self._var1, 0.02), 0.95), 0.0)
        acf_eff = (1.0 - shrink) * 0.55 + shrink * acf1
        acf_trust = max(min((0.35 + self._ACF_GAIN * acf_eff) / (0.35 + self._ACF_GAIN * 0.65), 1.0), 0.2)

        if self.total is None:
            # Unknown total: track speed cleanly, ETA remains None until set_total() is called.
            self.estimated_speed = v_mid if not is_chunked_mode else max(0.5 * v_cum + 0.3 * v_slow + 0.2 * v_mid, floor_v)
            self._base_eta = None
            self._smooth_t_end = None
            self.eta_seconds = None
            self.eta_p10 = None
            self.eta_p90 = None
            return None

        remaining = max(self.total - c, 0.0)
        eta_rough = remaining / max(v_mid, v_cum * 0.25)
        h_short = 1.0 / (1.0 + (eta_rough / self._HORIZON_SCALE) ** self._HORIZON_POWER)

        vol = _sqrt(max(self._vol_var, 1e-4))
        vol_trust = 1.0 / (1.0 + self._VOL_DAMPING * vol)

        log_mid_cum = _log(v_mid / v_cum)
        z_signed = log_mid_cum / (vol + 0.08)
        norm_t = max(self.elapsed * 0.15 + 4.0, 1.0)
        if z_signed < 0.0:
            reg_score = abs(z_signed) + 0.5 * (self._cusum_neg / norm_t)
            reg_thresh = self._REGIME_NEG_THRESH
        else:
            reg_score = abs(z_signed) + 0.5 * (self._cusum_pos / norm_t)
            reg_thresh = self._REGIME_POS_THRESH

        x_reg = max(min((reg_score - reg_thresh) * self._REGIME_SLOPE, 12.0), -12.0)
        r_shift = 1.0 / (1.0 + _exp(-x_reg))

        early_decay = _exp(-self.elapsed / self._RAMP_TAU)
        ramp_ratio = max(0.0, _log(v_fast / v_cum))
        ramp_gate = 1.0 - _exp(-self._RAMP_GAIN * early_decay * ramp_ratio)

        w_fast = (
            self._W_FAST_MAX
            * (0.20 + 0.80 * max(h_short, ramp_gate))
            * vol_trust
            * acf_trust
            * (0.5 + 0.5 * r_shift)
            + 0.85 * ramp_gate
        )
        w_mid = (
            self._W_MID_BASE
            * (0.35 + 0.65 * h_short + 0.9 * r_shift)
            * (0.4 + 0.6 * vol_trust)
            * (0.4 + 0.6 * acf_trust)
        )
        w_slow = self._W_SLOW_BASE * (1.0 - 0.5 * h_short) * (1.0 - 0.35 * r_shift) * (1.0 - 0.7 * ramp_gate)
        w_cum = max(
            0.02,
            (1.0 - h_short)
            * (1.0 - 0.85 * r_shift)
            * (1.0 - 0.90 * ramp_gate)
            * (0.6 + 0.8 * (1.0 - acf_trust * vol_trust)),
        )

        w_sum = w_fast + w_mid + w_slow + w_cum
        v_pred = (w_fast * v_fast + w_mid * v_mid + w_slow * v_slow + w_cum * v_cum) / w_sum
        v_pred *= _exp(min(self._JENSEN_BOOST * self._vol_var, 0.30))

        if stalled and self._v_active > _EPS and not is_chunked_mode:
            stall_frac = self._stall_ema_num / max(self._stall_ema_den, _EPS)
            v_act_eff = self._v_active * max(1.0 - self._STALL_DUTY_WEIGHT * stall_frac, 0.20)
            v_eff = max(0.5 * v_pred + 0.5 * v_act_eff, floor_v)
            rem_stall = (self._STALL_ALPHA + self._stall_dur) / max(self._STALL_BETA - 1.0, 0.25)
            self.estimated_speed = v_eff
            raw_eta = (remaining / v_eff) + rem_stall
        elif is_chunked_mode:
            v_chunk = max(0.5 * v_cum + 0.3 * v_slow + 0.2 * v_mid, floor_v)
            self.estimated_speed = v_chunk
            raw_eta = remaining / v_chunk
        else:
            if v_pred <= _EPS:
                self._smooth_t_end = None
                self._base_eta = None
                self.eta_seconds = None
                self.eta_p10 = None
                self.eta_p90 = None
                self.estimated_speed = None
                return None
            self.estimated_speed = v_pred
            raw_eta = remaining / v_pred

        if not _isfinite(raw_eta):
            self._smooth_t_end = None
            self._base_eta = None
            self.eta_seconds = None
            self.eta_p10 = None
            self.eta_p90 = None
            return None

        eta_out = self._apply_display_smoothing(raw_eta, t, dt)
        self._base_eta = eta_out
        self.eta_seconds = eta_out
        self._update_uncertainty(t, c, dc, dt, remaining, eta_out)
        return eta_out

    def _compute_uncertainty_bounds(self, eta_val: float) -> float:
        el = self.elapsed if self.elapsed > 0.5 else 0.5
        h_val = eta_val if eta_val > 0.5 else 0.5
        sig_cap = min(max(self._unc_sig_x2, 0.02), 2.0)
        x_h = self._unc_theta * h_val
        var_path = sig_cap * _ou_g(x_h)
        phi_h = _ou_phi(x_h)
        var_mean = ((1.0 - phi_h) ** 2) * (2.0 * sig_cap / (self._unc_theta * el + 1.5))
        var_early = 0.08 * _exp(-el / 12.0)
        sig_eta = _sqrt(max(var_path + var_mean + var_early, 0.0025))

        if self._is_stalled:
            st_d = self._stall_dur
            st_p10 = (self._STALL_ALPHA + st_d) * self._LOMAX_P10_MULT
            st_p90 = (self._STALL_ALPHA + st_d) * self._LOMAX_P90_MULT
            rem_stall = (self._STALL_ALPHA + st_d) / max(self._STALL_BETA - 1.0, 0.25)
            base_tr = max(eta_val - rem_stall, 0.0)
            self.eta_p10 = base_tr * _exp(-self._unc_q_lo * sig_eta) + st_p10
            self.eta_p90 = base_tr * _exp(self._unc_q_up * sig_eta) + st_p90
        else:
            self.eta_p10 = eta_val * _exp(-self._unc_q_lo * sig_eta)
            self.eta_p90 = min(eta_val * _exp(self._unc_q_up * sig_eta), 5.0 * eta_val + 60.0)
        return sig_eta

    def _update_uncertainty(
        self, t: float, c: float, dc: float, dt: float, remaining: float, eta_out: float
    ) -> None:
        if dt > 0.0 and dc > 0.0 and not self._is_stalled:
            self._unc_b_dc += dc
            self._unc_b_dt += dt
            if self._unc_b_dt >= 1.0:
                vb = self._unc_b_dc / self._unc_b_dt
                xb = _log(vb if vb > _EPS else _EPS)
                a_mu = 1.0 - _exp(-self._unc_b_dt / 60.0)
                if not self._unc_has_xb:
                    self._unc_mu_x = xb
                    self._unc_has_xb = True
                else:
                    dx = xb - self._unc_mu_x
                    self._unc_mu_x += a_mu * dx
                    self._unc_sig_x2 = (1.0 - a_mu) * self._unc_sig_x2 + a_mu * min(dx * dx, 4.0)
                    ddx = xb - self._unc_prev_xb
                    self._unc_sig_diff2 = (1.0 - a_mu) * self._unc_sig_diff2 + a_mu * min(
                        (ddx * ddx) / self._unc_b_dt, 6.0
                    )
                    self._unc_n_b += 1.0
                    th_raw = self._unc_sig_diff2 / (2.0 * max(self._unc_sig_x2, 0.02))
                    self._unc_theta = max(
                        0.004, min(0.80, (self._unc_n_b * th_raw + 8.0 * 0.05) / (self._unc_n_b + 8.0))
                    )
                self._unc_prev_xb = xb
                self._unc_b_dc = 0.0
                self._unc_b_dt = 0.0

        sig_eta = self._compute_uncertainty_bounds(eta_out)
        v_pred = max(remaining / max(eta_out, 1e-6), _EPS)
        sig_slot = sig_eta if sig_eta > 0.06 else 0.06

        # 2-slot O(1) Adaptive Conformal Inference (3s & 15s)
        if self._unc_slot_s_t is None:
            self._unc_slot_s_t = t
            self._unc_slot_s_c = c
            self._unc_slot_s_v = v_pred
            self._unc_slot_s_sig = sig_slot
        elif t - self._unc_slot_s_t >= 3.0:
            v_real = (c - self._unc_slot_s_c) / (t - self._unc_slot_s_t)
            if v_real > _EPS:
                z_s = _log(self._unc_slot_s_v / v_real) / self._unc_slot_s_sig
                self._unc_q_up = max(
                    0.70, min(3.8, self._unc_q_up + self._UNC_ACI_GAMMA_S * ((1.0 if z_s > self._unc_q_up else 0.0) - 0.10))
                )
                self._unc_q_lo = max(
                    0.70, min(3.8, self._unc_q_lo + self._UNC_ACI_GAMMA_S * ((1.0 if (-z_s) > self._unc_q_lo else 0.0) - 0.10))
                )
            self._unc_slot_s_t = t
            self._unc_slot_s_c = c
            self._unc_slot_s_v = v_pred
            self._unc_slot_s_sig = sig_slot

        if self._unc_slot_m_t is None:
            self._unc_slot_m_t = t
            self._unc_slot_m_c = c
            self._unc_slot_m_v = v_pred
            self._unc_slot_m_sig = sig_slot
        elif t - self._unc_slot_m_t >= 15.0:
            v_real = (c - self._unc_slot_m_c) / (t - self._unc_slot_m_t)
            if v_real > _EPS:
                z_m = _log(self._unc_slot_m_v / v_real) / self._unc_slot_m_sig
                self._unc_q_up = max(
                    0.70, min(3.8, self._unc_q_up + self._UNC_ACI_GAMMA_M * ((1.0 if z_m > self._unc_q_up else 0.0) - 0.10))
                )
                self._unc_q_lo = max(
                    0.70, min(3.8, self._unc_q_lo + self._UNC_ACI_GAMMA_M * ((1.0 if (-z_m) > self._unc_q_lo else 0.0) - 0.10))
                )
            self._unc_slot_m_t = t
            self._unc_slot_m_c = c
            self._unc_slot_m_v = v_pred
            self._unc_slot_m_sig = sig_slot

    def eta_bounds(self) -> Optional[Tuple[float, float]]:
        """Return calibrated (eta_p10, eta_p90) uncertainty interval in seconds, or None."""
        if self.eta_p10 is None or self.eta_p90 is None:
            return None
        return (self.eta_p10, self.eta_p90)

    def format_eta_range(self) -> str:
        """Format calibrated (eta_p10, eta_p90) interval (e.g. ``1m 15s - 2m 10s``)."""
        return format_eta_range(self.eta_p10, self.eta_p90)

    def advance(self, delta: float, timestamp: Optional[float] = None) -> Optional[float]:
        """Increment completed units by ``delta`` and return estimated remaining seconds."""
        d = float(delta)
        if not _isfinite(d):
            return self.eta_seconds
        return self.update(self.completed + (d if d > 0.0 else 0.0), timestamp=timestamp)

    @property
    def remaining(self) -> Optional[float]:
        """Remaining work units, or ``None`` if total is unknown."""
        if self.total is None:
            return None
        rem = self.total - self.completed
        return rem if rem > 0.0 else 0.0

    @property
    def progress(self) -> Optional[float]:
        """Completion fraction in ``[0.0, 1.0]``, or ``None`` if total is unknown."""
        if self.total is None:
            return None
        if self.total <= 0.0:
            return 1.0
        p = self.completed / self.total
        return 0.0 if p <= 0.0 else (1.0 if p >= 1.0 else p)

    @property
    def is_stalled(self) -> bool:
        """Whether the transfer/task is currently stalled."""
        return self._is_stalled

    @property
    def is_finished(self) -> bool:
        """Whether completed work has reached total work."""
        return self.total is not None and (self.total <= 0.0 or self.completed >= self.total)

    def snapshot(self, timestamp: Optional[float] = None) -> ETASnapshot:
        """Return an immutable snapshot (optionally counting down via ``predict(timestamp)``)."""
        eta = self.eta_seconds if timestamp is None else self.predict(timestamp)
        return ETASnapshot(
            completed=self.completed,
            total=self.total,
            remaining=self.remaining,
            progress=self.progress,
            elapsed_seconds=self.elapsed,
            eta_seconds=eta,
            speed=self.estimated_speed,
            is_stalled=self._is_stalled,
            is_finished=self.is_finished,
            eta_formatted=format_eta(eta),
            is_paused=self.is_paused,
            eta_p10=self.eta_p10,
            eta_p90=self.eta_p90,
        )

    def format_eta(self, seconds: Optional[float] = _UNSET) -> str:  # type: ignore[assignment]
        """Format current ETA (or an explicit duration in seconds) into a human-readable string."""
        val = self.eta_seconds if seconds is _UNSET else seconds
        return format_eta(val)

    def format_speed(self, unit: str = "B") -> str:
        """Format estimated speed (e.g. ``42.5 MB/s`` for bytes or ``120.0 items/s``)."""
        return format_speed(self.estimated_speed, unit=unit)

    def __repr__(self) -> str:
        pct = f"{self.progress * 100.0:.1f}%" if self.progress is not None else "?%"
        return f"SmartETA({pct}, eta={self.format_eta()})"


def format_eta(seconds: Optional[float]) -> str:
    """Format remaining seconds into a clean, human-readable string."""
    if seconds is None or not _isfinite(seconds):
        return "--:--"
    clamped = 0.0 if seconds <= 0.0 else seconds
    if clamped >= _MAX_FORMATTABLE_SECS:
        return "--:--"
    sec = int(_floor(clamped + 0.5))
    if sec < 60:
        return f"{sec}s"
    mins, rem_s = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem_s:02d}s"
    hrs, rem_m = divmod(mins, 60)
    if hrs < 24:
        return f"{hrs}h {rem_m:02d}m"
    days, rem_h = divmod(hrs, 24)
    return f"{days}d {rem_h:02d}h"


def format_eta_range(low: Optional[float], high: Optional[float]) -> str:
    """Format calibrated ETA bounds into a concise range string (e.g. ``1m 15s - 2m 10s``)."""
    if low is None or high is None or not _isfinite(low) or not _isfinite(high):
        return "--:--"
    s_lo = format_eta(low)
    s_hi = format_eta(high)
    if s_lo == s_hi:
        return s_lo
    return f"{s_lo} - {s_hi}"


def format_speed(speed: Optional[float], unit: str = "B") -> str:
    """Format speed into a human-readable string (e.g. ``42.5 MB/s``)."""
    u = unit if unit else "B"
    if speed is None or not _isfinite(speed):
        return f"-- {u}/s"
    val = 0.0 if speed <= 0.0 else speed
    if u == "B":
        suffixes = ("B/s", "KB/s", "MB/s", "GB/s", "TB/s")
        idx = 0
        while val >= 1024.0 and idx < 4:
            val /= 1024.0
            idx += 1
        return f"{val:.1f} {suffixes[idx]}"
    return f"{val:.1f} {u}/s"
