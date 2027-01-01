//! Standalone, zero-dependency intelligent progress & ETA estimator (`SmartEta`).
//!
//! Pure Rust standard library, O(1) memory, ~100 ns per update, and mathematically
//! identical (1:1 parity) to the Python and TypeScript implementations verified by
//! `spec/test_vectors.json`.
//!
//! # Example
//! ```rust
//! use smart_eta::SmartEta;
//!
//! let mut eta = SmartEta::new(5_000_000_000.0);
//! let remaining = eta.update_at(50_000_000.0, 1.0);
//! assert!(remaining.is_some());
//! println!("{:.1}% | ETA: {}", eta.progress() * 100.0, eta.format_eta());
//! ```

mod multifactor;
mod stage;

pub use multifactor::{MultiFactorEta, MultiFactorEtaOptions};
pub use stage::{StageEta, StageEtaOptions};

use std::fmt;
use std::time::{Duration, Instant};

const EPS: f64 = 1e-9;
const MAX_FORMATTABLE_SECS: f64 = 9_007_199_254_740_992.0; // 2^53 (~285M years, exact f64 integer range)
const BYTE_SUFFIXES: [&str; 5] = ["B/s", "KB/s", "MB/s", "GB/s", "TB/s"];

// Empirically tuned constants (exact 1:1 parity with Python & TypeScript SmartETA v1.3.0)
const TAU_FAST: f64 = 0.8093;
const TAU_MID: f64 = 21.8106;
const TAU_SLOW: f64 = 45.0;
const HORIZON_SCALE: f64 = 52.0505;
const HORIZON_POWER: f64 = 1.4178;
const RAMP_TAU: f64 = 22.9202;
const RAMP_GAIN: f64 = 4.0;
const VOL_DAMPING: f64 = 0.6897;
const ACF_GAIN: f64 = 1.2597;
const REGIME_NEG_THRESH: f64 = 1.6761;
const REGIME_POS_THRESH: f64 = 1.3201;
const REGIME_SLOPE: f64 = 1.2563;
const W_FAST_MAX: f64 = 0.9167;
const W_MID_BASE: f64 = 0.1446;
const W_SLOW_BASE: f64 = 0.2148;
const STALL_ALPHA: f64 = 3.0545;
const STALL_BETA: f64 = 2.1296;
const STALL_DUTY_WEIGHT: f64 = 0.2832;
const JENSEN_BOOST: f64 = 0.0384;
const UNC_Q_UP_INIT: f64 = 1.282 * 1.25;
const UNC_Q_LO_INIT: f64 = 1.282 * 2.00;
const UNC_ACI_GAMMA_S: f64 = 0.12;
const UNC_ACI_GAMMA_M: f64 = 0.15;

fn ou_phi(x: f64) -> f64 {
    if x < 1e-3 {
        return 1.0 - 0.5 * x + (x * x) / 6.0;
    }
    if x > 40.0 {
        return 1.0 / x;
    }
    (1.0 - (-x).exp()) / x
}

fn ou_g(x: f64) -> f64 {
    if x < 0.02 {
        return (2.0 / 3.0) * x - 0.5 * x * x + (7.0 / 30.0) * x * x * x;
    }
    if x > 35.0 {
        return (2.0 * x - 3.0) / (x * x);
    }
    let ex = (-x).exp();
    (2.0 * x - 3.0 + 4.0 * ex - ex * ex) / (x * x)
}

/// Validation and runtime errors returned by `SmartEta`, `MultiFactorEta`, and `StageEta`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SmartEtaError {
    /// `total` must be finite and `>= 0.0` (or `> 0.0` for `MultiFactorEta`).
    InvalidTotal,
    /// `start_time` must be finite.
    InvalidStartTime,
    /// `smoothness` must be finite (and in `[0.0, 1.0]` for `MultiFactorEta` / `StageEta`).
    InvalidSmoothness,
    /// `min_update_interval` must be finite and `>= 0.0`.
    InvalidMinUpdateInterval,
    /// `initial` must be finite and `>= 0.0`.
    InvalidInitial,
    /// Dimensions or stages slice must contain at least one element.
    EmptyDimensions,
    /// Input slice length does not match configured dimension count.
    DimensionMismatch,
    /// `timestamp` must be finite.
    InvalidTimestamp,
    /// Progress or delta value must be finite and `>= 0.0`.
    InvalidValue,
    /// Stage prior must be finite and `> 0.0`.
    InvalidPrior,
    /// Stage index is out of bounds.
    InvalidStageIndex,
    /// No active stage; call `start_stage` first.
    NoActiveStage,
}

impl fmt::Display for SmartEtaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTotal => f.write_str("total must be finite and valid"),
            Self::InvalidStartTime => f.write_str("start_time must be finite"),
            Self::InvalidSmoothness => f.write_str("smoothness must be finite and valid"),
            Self::InvalidMinUpdateInterval => {
                f.write_str("min_update_interval must be finite and >= 0")
            }
            Self::InvalidInitial => f.write_str("initial must be finite and >= 0"),
            Self::EmptyDimensions => f.write_str("must contain at least one dimension or stage"),
            Self::DimensionMismatch => f.write_str("slice length must match dimension count"),
            Self::InvalidTimestamp => f.write_str("timestamp must be finite"),
            Self::InvalidValue => f.write_str("value must be finite and >= 0"),
            Self::InvalidPrior => f.write_str("each prior must be finite and > 0"),
            Self::InvalidStageIndex => f.write_str("stage index out of bounds"),
            Self::NoActiveStage => f.write_str("no active stage; call start_stage() first"),
        }
    }
}

impl std::error::Error for SmartEtaError {}

/// Configuration options for [`SmartEta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmartEtaOptions {
    /// Optional explicit starting timestamp in seconds (for deterministic clocks).
    /// When `None`, defaults to `0.0` relative to an internal monotonic `Instant`.
    pub start_time: Option<f64>,
    /// Optional UI display smoothing in `[0.0, 1.0]`.
    /// `0.0` (default) gives maximum raw accuracy; higher values gently damp sudden ETA jumps
    /// without adding steady-state lag.
    pub smoothness: f64,
    /// Optional minimum interval (seconds) between full recalculations (`0.0` = every call).
    pub min_update_interval: f64,
    /// Optional starting completed work offset (e.g. resuming a download or checkpoint).
    pub initial: f64,
}

impl SmartEtaOptions {
    /// Create default options (`smoothness = 0.0`, `min_update_interval = 0.0`, `initial = 0.0`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            start_time: None,
            smoothness: 0.0,
            min_update_interval: 0.0,
            initial: 0.0,
        }
    }

    #[must_use]
    pub const fn with_start_time(mut self, start_time: f64) -> Self {
        self.start_time = Some(start_time);
        self
    }

    #[must_use]
    pub const fn with_smoothness(mut self, smoothness: f64) -> Self {
        self.smoothness = smoothness;
        self
    }

    #[must_use]
    pub const fn with_min_update_interval(mut self, min_update_interval: f64) -> Self {
        self.min_update_interval = min_update_interval;
        self
    }

    #[must_use]
    pub const fn with_initial(mut self, initial: f64) -> Self {
        self.initial = initial;
        self
    }
}

impl Default for SmartEtaOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Immutable snapshot of current progress and ETA estimates.
#[derive(Debug, Clone, PartialEq)]
pub struct EtaSnapshot {
    pub completed: f64,
    pub total: f64,
    pub remaining: f64,
    pub progress: f64,
    pub elapsed_seconds: f64,
    pub eta_seconds: Option<f64>,
    pub speed: Option<f64>,
    pub is_stalled: bool,
    pub is_finished: bool,
    pub eta_formatted: String,
    pub eta_p10: Option<f64>,
    pub eta_p90: Option<f64>,
}

/// Format a remaining-time duration (seconds) into a human-readable string
/// (exact 1:1 parity with Python and TypeScript).
#[must_use]
pub fn format_eta(seconds: Option<f64>) -> String {
    let s = match seconds {
        Some(v) if v.is_finite() => v,
        _ => return "--:--".to_string(),
    };
    let clamped = if s <= 0.0 { 0.0 } else { s };
    if clamped >= MAX_FORMATTABLE_SECS {
        return "--:--".to_string();
    }
    let sec = (clamped + 0.5).floor() as u64;
    if sec < 60 {
        return format!("{sec}s");
    }
    let mins = sec / 60;
    let rem_s = sec % 60;
    if mins < 60 {
        return format!("{mins}m {rem_s:02}s");
    }
    let hrs = mins / 60;
    let rem_m = mins % 60;
    if hrs < 24 {
        return format!("{hrs}h {rem_m:02}m");
    }
    let days = hrs / 24;
    let rem_h = hrs % 24;
    format!("{days}d {rem_h:02}h")
}

/// Format calibrated ETA bounds into a concise range string (e.g. `"1m 15s - 2m 10s"`).
#[must_use]
pub fn format_eta_range(low: Option<f64>, high: Option<f64>) -> String {
    let (lo, hi) = match (low, high) {
        (Some(l), Some(h)) if l.is_finite() && h.is_finite() => (l, h),
        _ => return "--:--".to_string(),
    };
    let s_lo = format_eta(Some(lo));
    let s_hi = format_eta(Some(hi));
    if s_lo == s_hi {
        return s_lo;
    }
    format!("{s_lo} - {s_hi}")
}

/// Format a throughput speed (e.g. `42.5 MB/s` for `"B"` or `120.0 items/s`).
#[must_use]
pub fn format_speed(speed: Option<f64>, unit: &str) -> String {
    let raw = match speed {
        Some(v) if v.is_finite() => v,
        _ => return format!("-- {unit}/s"),
    };
    let mut v = if raw <= 0.0 { 0.0 } else { raw };
    if unit == "B" {
        for suffix in BYTE_SUFFIXES {
            if v < 1024.0 || suffix == "TB/s" {
                return format!("{v:.1} {suffix}");
            }
            v /= 1024.0;
        }
    }
    format!("{v:.1} {unit}/s")
}

/// Intelligent, unit-agnostic ETA and speed estimator for progress bars & downloads.
#[derive(Debug, Clone)]
pub struct SmartEta {
    total: f64,
    initial: f64,
    smoothness: f64,
    min_update_interval: f64,

    completed: f64,
    elapsed: f64,
    estimated_speed: Option<f64>,
    eta_seconds: Option<f64>,

    origin: Instant,
    start_time: f64,
    prev_t: f64,
    prev_c: f64,
    last_t: f64,
    base_eta: Option<f64>,
    paused_at: Option<f64>,
    paused_total: f64,

    num_f: f64,
    den_f: f64,
    num_m: f64,
    den_m: f64,
    num_s: f64,
    den_s: f64,

    act_num: f64,
    act_den: f64,
    v_active: f64,

    vol_var: f64,
    mu_log: f64,
    x_prev: Option<f64>,
    cov1: f64,
    var1: f64,
    n_act: f64,

    cusum_pos: f64,
    cusum_neg: f64,

    stall_dur: f64,
    stall_ema_num: f64,
    stall_ema_den: f64,
    is_stalled: bool,
    smooth_t_end: Option<f64>,

    last_active_t: f64,
    burst_count: f64,
    burst_interval_ema: f64,
    burst_interval_var: f64,

    low_flow_dur: f64,
    low_flow_c0: f64,
    low_flow_t0: f64,
    low_flow_v_ema: f64,
    low_flow_v_var: f64,

    eta_p10: Option<f64>,
    eta_p90: Option<f64>,
    unc_b_dc: f64,
    unc_b_dt: f64,
    unc_mu_x: f64,
    unc_prev_xb: f64,
    unc_has_xb: bool,
    unc_sig_x2: f64,
    unc_sig_diff2: f64,
    unc_n_b: f64,
    unc_theta: f64,
    unc_q_up: f64,
    unc_q_lo: f64,
    unc_slot_s_t: Option<f64>,
    unc_slot_s_c: f64,
    unc_slot_s_v: f64,
    unc_slot_s_sig: f64,
    unc_slot_m_t: Option<f64>,
    unc_slot_m_c: f64,
    unc_slot_m_v: f64,
    unc_slot_m_sig: f64,
}

impl SmartEta {
    /// Create a new estimator with default options.
    ///
    /// # Panics
    /// Panics if `total` is negative or non-finite. Use [`SmartEta::try_new`] for fallible construction.
    #[must_use]
    pub fn new(total: f64) -> Self {
        Self::try_new(total, SmartEtaOptions::default()).expect("invalid SmartEta total")
    }

    /// Create a new estimator with explicit [`SmartEtaOptions`].
    pub fn try_new(total: f64, options: SmartEtaOptions) -> Result<Self, SmartEtaError> {
        if !options.smoothness.is_finite() {
            return Err(SmartEtaError::InvalidSmoothness);
        }
        if !options.min_update_interval.is_finite() || options.min_update_interval < 0.0 {
            return Err(SmartEtaError::InvalidMinUpdateInterval);
        }
        if !options.initial.is_finite() || options.initial < 0.0 {
            return Err(SmartEtaError::InvalidInitial);
        }

        let mut est = Self {
            total: 0.0,
            initial: 0.0,
            smoothness: options.smoothness.clamp(0.0, 1.0),
            min_update_interval: options.min_update_interval,
            completed: 0.0,
            elapsed: 0.0,
            estimated_speed: None,
            eta_seconds: None,
            origin: Instant::now(),
            start_time: 0.0,
            prev_t: 0.0,
            prev_c: 0.0,
            last_t: 0.0,
            base_eta: None,
            paused_at: None,
            paused_total: 0.0,
            num_f: 0.0,
            den_f: 0.0,
            num_m: 0.0,
            den_m: 0.0,
            num_s: 0.0,
            den_s: 0.0,
            act_num: 0.0,
            act_den: 0.0,
            v_active: 0.0,
            vol_var: 0.04,
            mu_log: 0.0,
            x_prev: None,
            cov1: 0.02,
            var1: 0.05,
            n_act: 0.0,
            cusum_pos: 0.0,
            cusum_neg: 0.0,
            stall_dur: 0.0,
            stall_ema_num: 0.0,
            stall_ema_den: 0.0,
            is_stalled: false,
            smooth_t_end: None,
            last_active_t: 0.0,
            burst_count: 0.0,
            burst_interval_ema: 0.0,
            burst_interval_var: 0.0,
            low_flow_dur: 0.0,
            low_flow_c0: 0.0,
            low_flow_t0: 0.0,
            low_flow_v_ema: 0.0,
            low_flow_v_var: 0.0,
            eta_p10: None,
            eta_p90: None,
            unc_b_dc: 0.0,
            unc_b_dt: 0.0,
            unc_mu_x: 0.0,
            unc_prev_xb: 0.0,
            unc_has_xb: false,
            unc_sig_x2: 0.12,
            unc_sig_diff2: 0.015,
            unc_n_b: 0.0,
            unc_theta: 0.05,
            unc_q_up: UNC_Q_UP_INIT,
            unc_q_lo: UNC_Q_LO_INIT,
            unc_slot_s_t: None,
            unc_slot_s_c: 0.0,
            unc_slot_s_v: 0.0,
            unc_slot_s_sig: 0.06,
            unc_slot_m_t: None,
            unc_slot_m_c: 0.0,
            unc_slot_m_v: 0.0,
            unc_slot_m_sig: 0.06,
        };
        est.try_reset_with_initial(Some(total), options.start_time, options.initial)?;
        Ok(est)
    }

    /// Reset estimator state for a new task (preserves `smoothness` & `min_update_interval`).
    ///
    /// Atomic on error: if validation fails, the existing estimator state is untouched.
    pub fn try_reset(
        &mut self,
        total: Option<f64>,
        start_time: Option<f64>,
    ) -> Result<(), SmartEtaError> {
        self.try_reset_with_initial(total, start_time, 0.0)
    }

    /// Reset estimator state with an explicit starting completed work offset `initial`.
    pub fn try_reset_with_initial(
        &mut self,
        total: Option<f64>,
        start_time: Option<f64>,
        initial: f64,
    ) -> Result<(), SmartEtaError> {
        let raw_tot = total.unwrap_or(self.total);
        if !raw_tot.is_finite() || raw_tot < 0.0 {
            return Err(SmartEtaError::InvalidTotal);
        }
        let tot = if raw_tot == 0.0 { 0.0 } else { raw_tot };

        if !initial.is_finite() || initial < 0.0 {
            return Err(SmartEtaError::InvalidInitial);
        }
        let init_c = if initial == 0.0 { 0.0 } else { initial };

        let t0 = match start_time {
            Some(v) => {
                if !v.is_finite() {
                    return Err(SmartEtaError::InvalidStartTime);
                }
                if v == 0.0 { 0.0 } else { v }
            }
            None => 0.0,
        };

        self.origin = Instant::now();
        let finished = tot == 0.0 || init_c >= tot;
        let init_eta = if finished { Some(0.0) } else { None };

        self.total = tot;
        self.initial = init_c;
        self.start_time = t0;
        self.prev_t = t0;
        self.prev_c = init_c;
        self.last_t = t0;
        self.base_eta = init_eta;
        self.paused_at = None;
        self.paused_total = 0.0;

        self.num_f = 0.0;
        self.den_f = 0.0;
        self.num_m = 0.0;
        self.den_m = 0.0;
        self.num_s = 0.0;
        self.den_s = 0.0;

        self.act_num = 0.0;
        self.act_den = 0.0;
        self.v_active = 0.0;

        self.vol_var = 0.04;
        self.mu_log = 0.0;
        self.x_prev = None;
        self.cov1 = 0.02;
        self.var1 = 0.05;
        self.n_act = 0.0;

        self.cusum_pos = 0.0;
        self.cusum_neg = 0.0;

        self.stall_dur = 0.0;
        self.stall_ema_num = 0.0;
        self.stall_ema_den = 0.0;
        self.is_stalled = false;
        self.smooth_t_end = if finished { Some(t0) } else { None };

        self.last_active_t = t0;
        self.burst_count = 0.0;
        self.burst_interval_ema = 0.0;
        self.burst_interval_var = 0.0;

        self.low_flow_dur = 0.0;
        self.low_flow_c0 = init_c;
        self.low_flow_t0 = t0;
        self.low_flow_v_ema = 0.0;
        self.low_flow_v_var = 0.0;

        self.completed = init_c;
        self.elapsed = 0.0;
        self.estimated_speed = None;
        self.eta_seconds = init_eta;
        self.eta_p10 = init_eta;
        self.eta_p90 = init_eta;

        self.unc_b_dc = 0.0;
        self.unc_b_dt = 0.0;
        self.unc_mu_x = 0.0;
        self.unc_prev_xb = 0.0;
        self.unc_has_xb = false;
        self.unc_sig_x2 = 0.12;
        self.unc_sig_diff2 = 0.015;
        self.unc_n_b = 0.0;
        self.unc_theta = 0.05;
        self.unc_q_up = UNC_Q_UP_INIT;
        self.unc_q_lo = UNC_Q_LO_INIT;
        self.unc_slot_s_t = None;
        self.unc_slot_s_c = 0.0;
        self.unc_slot_s_v = 0.0;
        self.unc_slot_s_sig = 0.06;
        self.unc_slot_m_t = None;
        self.unc_slot_m_c = 0.0;
        self.unc_slot_m_v = 0.0;
        self.unc_slot_m_sig = 0.06;
        Ok(())
    }

    /// Dynamically update `total` mid-run without resetting learned speed.
    pub fn set_total(&mut self, total: f64) -> Result<Option<f64>, SmartEtaError> {
        if !total.is_finite() || total < 0.0 {
            return Err(SmartEtaError::InvalidTotal);
        }
        let tot = if total == 0.0 { 0.0 } else { total };
        self.total = tot;

        if tot <= 0.0 || self.completed >= tot {
            self.is_stalled = false;
            self.base_eta = Some(0.0);
            self.smooth_t_end = Some(self.last_t);
            self.eta_seconds = Some(0.0);
            self.eta_p10 = Some(0.0);
            self.eta_p90 = Some(0.0);
            return Ok(Some(0.0));
        }

        if let Some(spd) = self.estimated_speed {
            if spd > EPS {
                let eta = (tot - self.completed) / spd;
                if eta.is_finite() {
                    self.base_eta = Some(eta);
                    self.smooth_t_end = Some(self.last_t + eta);
                    self.eta_seconds = Some(eta);
                    self.compute_uncertainty_bounds(eta);
                    return Ok(Some(eta));
                }
            }
        }
        Ok(self.eta_seconds)
    }

    /// Pause elapsed time and speed tracking using the internal monotonic clock.
    pub fn pause(&mut self) {
        let t = self.start_time + self.origin.elapsed().as_secs_f64();
        self.pause_at(t);
    }

    /// Pause elapsed time and speed tracking at an explicit `timestamp` (seconds).
    pub fn pause_at(&mut self, timestamp: f64) {
        if self.paused_at.is_some() || !timestamp.is_finite() {
            return;
        }
        self.paused_at = Some(timestamp.max(self.last_t));
    }

    /// Resume tracking after [`SmartEta::pause`] using the internal monotonic clock.
    pub fn resume(&mut self) {
        let t = self.start_time + self.origin.elapsed().as_secs_f64();
        self.resume_at(t);
    }

    /// Resume tracking after [`SmartEta::pause_at`] at an explicit `timestamp` (seconds).
    pub fn resume_at(&mut self, timestamp: f64) {
        let paused_at = match self.paused_at {
            Some(p) if timestamp.is_finite() => p,
            _ => return,
        };
        let pause_dur = (timestamp - paused_at).max(0.0);
        self.paused_total += pause_dur;
        self.prev_t += pause_dur;
        self.last_t += pause_dur;
        self.last_active_t += pause_dur;
        self.low_flow_t0 += pause_dur;
        if let Some(end) = self.smooth_t_end {
            self.smooth_t_end = Some(end + pause_dur);
        }
        if let Some(st) = self.unc_slot_s_t {
            self.unc_slot_s_t = Some(st + pause_dur);
        }
        if let Some(mt) = self.unc_slot_m_t {
            self.unc_slot_m_t = Some(mt + pause_dur);
        }
        self.paused_at = None;
    }

    /// Whether the estimator is currently paused.
    #[must_use]
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused_at.is_some()
    }

    /// Side-effect-free ETA countdown for high-frequency UI rendering using the monotonic clock.
    #[must_use]
    pub fn predict(&self) -> Option<f64> {
        let t = self.start_time + self.origin.elapsed().as_secs_f64();
        self.predict_at(t)
    }

    /// Side-effect-free ETA countdown at an explicit `timestamp` (seconds).
    #[must_use]
    pub fn predict_at(&self, timestamp: f64) -> Option<f64> {
        if self.is_finished() {
            return Some(0.0);
        }
        let eta = self.eta_seconds?;
        if self.paused_at.is_some() || !timestamp.is_finite() {
            return Some(eta);
        }
        let dt_since = timestamp - self.last_t;
        if dt_since <= 0.0 {
            Some(eta)
        } else {
            Some((eta - dt_since).max(0.0))
        }
    }

    /// Reset estimator state, reusing the current `total` and resetting the monotonic clock.
    pub fn reset(&mut self) {
        let _ = self.try_reset(None, None);
    }

    #[must_use]
    #[inline]
    pub fn total(&self) -> f64 {
        self.total
    }

    #[must_use]
    #[inline]
    pub fn completed(&self) -> f64 {
        self.completed
    }

    #[must_use]
    #[inline]
    pub fn remaining(&self) -> f64 {
        (self.total - self.completed).max(0.0)
    }

    #[must_use]
    #[inline]
    pub fn progress(&self) -> f64 {
        if self.total <= 0.0 {
            1.0
        } else {
            (self.completed / self.total).clamp(0.0, 1.0)
        }
    }

    #[must_use]
    #[inline]
    pub fn elapsed_seconds(&self) -> f64 {
        self.elapsed
    }

    #[must_use]
    #[inline]
    pub fn eta_seconds(&self) -> Option<f64> {
        self.eta_seconds
    }

    /// Lower calibrated 10th-percentile ETA bound in seconds, if available.
    #[must_use]
    #[inline]
    pub fn eta_p10(&self) -> Option<f64> {
        self.eta_p10
    }

    /// Upper calibrated 90th-percentile ETA bound in seconds, if available.
    #[must_use]
    #[inline]
    pub fn eta_p90(&self) -> Option<f64> {
        self.eta_p90
    }

    /// Return calibrated `(eta_p10, eta_p90)` uncertainty interval in seconds, or `None`.
    #[must_use]
    #[inline]
    pub fn eta_bounds(&self) -> Option<(f64, f64)> {
        match (self.eta_p10, self.eta_p90) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        }
    }

    /// Format calibrated `(eta_p10, eta_p90)` interval (e.g. `"1m 15s - 2m 10s"`).
    #[must_use]
    pub fn format_eta_range(&self) -> String {
        format_eta_range(self.eta_p10, self.eta_p90)
    }

    /// Current ETA as a [`std::time::Duration`], if available and representable.
    #[must_use]
    pub fn eta_duration(&self) -> Option<Duration> {
        let s = self.eta_seconds?;
        if !s.is_finite() || s < 0.0 {
            return None;
        }
        Duration::try_from_secs_f64(s).ok()
    }

    #[must_use]
    #[inline]
    pub fn estimated_speed(&self) -> Option<f64> {
        self.estimated_speed
    }

    #[must_use]
    #[inline]
    pub fn smoothness(&self) -> f64 {
        self.smoothness
    }

    #[must_use]
    #[inline]
    pub fn min_update_interval(&self) -> f64 {
        self.min_update_interval
    }

    #[must_use]
    #[inline]
    pub fn is_stalled(&self) -> bool {
        self.is_stalled
    }

    #[must_use]
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.total <= 0.0 || self.completed >= self.total
    }

    /// Update using the internal monotonic clock (`Instant::now()`).
    /// Do not mix wall-clock `update`/`advance` calls with explicit-timestamp `update_at`/`advance_at` calls.
    pub fn update(&mut self, completed: f64) -> Option<f64> {
        let t = self.start_time + self.origin.elapsed().as_secs_f64();
        self.update_at(completed, t)
    }

    /// Increment completed units by `delta` using the internal monotonic clock.
    /// Do not mix wall-clock `update`/`advance` calls with explicit-timestamp `update_at`/`advance_at` calls.
    pub fn advance(&mut self, delta: f64) -> Option<f64> {
        let t = self.start_time + self.origin.elapsed().as_secs_f64();
        self.advance_at(delta, t)
    }

    /// Increment completed units by `delta` at an explicit `timestamp` (seconds).
    pub fn advance_at(&mut self, delta: f64, timestamp: f64) -> Option<f64> {
        if !delta.is_finite() {
            return self.eta_seconds;
        }
        self.update_at(self.completed + delta.max(0.0), timestamp)
    }

    fn apply_display_smoothing(&mut self, raw_eta: f64, timestamp: f64, dt: f64) -> f64 {
        if self.smoothness <= 0.0 {
            return raw_eta;
        }
        let t_end_raw = timestamp + raw_eta;
        match self.smooth_t_end {
            None => {
                self.smooth_t_end = Some(t_end_raw.max(timestamp));
                raw_eta
            }
            Some(prev_end) => {
                let tau_disp = 0.5 + 11.5 * (self.smoothness * self.smoothness);
                let alpha = 1.0 - (-dt / tau_disp).exp();
                let next_end = ((1.0 - alpha) * prev_end + alpha * t_end_raw).max(timestamp);
                self.smooth_t_end = Some(next_end);
                next_end - timestamp
            }
        }
    }

    /// Update with cumulative `completed` units at an explicit monotonic `timestamp` (seconds).
    ///
    /// Non-finite inputs (`NaN` / `±inf`) are safely ignored without poisoning internal state.
    pub fn update_at(&mut self, completed: f64, timestamp: f64) -> Option<f64> {
        if self.paused_at.is_some() || !completed.is_finite() || !timestamp.is_finite() {
            return self.eta_seconds;
        }

        let c_raw = completed.max(self.completed);
        let c = if c_raw == 0.0 { 0.0 } else { c_raw };
        self.completed = c;

        if self.total <= 0.0 || c >= self.total {
            self.last_t = timestamp.max(self.last_t);
            self.prev_t = timestamp.max(self.prev_t);
            self.prev_c = c;
            self.elapsed = (self.last_t - self.start_time - self.paused_total).max(0.0);
            self.is_stalled = false;
            self.smooth_t_end = Some(self.last_t);
            self.base_eta = Some(0.0);
            self.eta_seconds = Some(0.0);
            self.eta_p10 = Some(0.0);
            self.eta_p90 = Some(0.0);
            return Some(0.0);
        }

        if timestamp <= self.last_t {
            return self.eta_seconds;
        }

        let dt = timestamp - self.prev_t;
        if dt <= 0.0 {
            return self.eta_seconds;
        }

        if self.min_update_interval > 0.0 && dt < self.min_update_interval {
            if let Some(base) = self.base_eta {
                self.last_t = timestamp;
                self.elapsed = (timestamp - self.start_time - self.paused_total).max(0.0);
                let fast_eta = (base - dt).max(0.0);
                self.eta_seconds = Some(fast_eta);
                return Some(fast_eta);
            }
        }

        let dc = c - self.prev_c;
        self.last_t = timestamp;
        self.prev_t = timestamp;
        self.prev_c = c;
        self.elapsed = (timestamp - self.start_time - self.paused_total).max(0.0);
        let remaining = (self.total - c).max(0.0);

        if self.elapsed <= 0.0 {
            return self.eta_seconds;
        }

        let work_done = (c - self.initial).max(0.0);
        let v_inst = dc / dt;
        let v_cum = if work_done > 0.0 { work_done / self.elapsed } else { 0.0 };

        // Bias-corrected continuous-time multi-scale EMAs
        let df = (-dt / TAU_FAST).exp();
        let dm = (-dt / TAU_MID).exp();
        let ds = (-dt / TAU_SLOW).exp();

        self.num_f = df * self.num_f + dc;
        self.den_f = df * self.den_f + dt;
        self.num_m = dm * self.num_m + dc;
        self.den_m = dm * self.den_m + dt;
        self.num_s = ds * self.num_s + dc;
        self.den_s = ds * self.den_s + dt;

        let vf_raw = if self.den_f > EPS { self.num_f / self.den_f } else { 0.0 };
        let vm_raw = if self.den_m > EPS { self.num_m / self.den_m } else { 0.0 };
        let vs_raw = if self.den_s > EPS { self.num_s / self.den_s } else { 0.0 };

        // Detect temporary stall / disconnect
        let v_ref = if self.v_active > EPS {
            self.v_active
        } else {
            v_cum.max(vm_raw).max(EPS)
        };
        let mut raw_stalled = dc <= 0.0 || v_inst < 0.05 * v_ref;

        // Unstick false stall on steady lower-speed active tier (e.g. USB flash after RAM cache)
        if raw_stalled && dc > 0.0 {
            if self.low_flow_dur == 0.0 {
                self.low_flow_c0 = c - dc;
                self.low_flow_t0 = timestamp - dt;
                self.low_flow_v_ema = v_inst;
                self.low_flow_v_var = 0.0;
            } else {
                let dv_lf = (v_inst.max(EPS) / self.low_flow_v_ema.max(EPS)).ln();
                self.low_flow_v_ema = 0.7 * self.low_flow_v_ema + 0.3 * v_inst;
                self.low_flow_v_var = 0.7 * self.low_flow_v_var + 0.3 * (dv_lf * dv_lf).min(4.0);
            }
            self.low_flow_dur += dt;
            if self.low_flow_dur >= 5.0 && self.low_flow_v_var.max(0.0).sqrt() <= 0.28 {
                raw_stalled = false;
                let v_tier = ((c - self.low_flow_c0) / (timestamp - self.low_flow_t0).max(dt)).max(v_inst);
                self.v_active = v_tier;
                self.act_den = self.act_den.min(self.low_flow_dur);
                self.act_num = v_tier * self.act_den;
                self.low_flow_dur = 0.0;
            }
        } else {
            self.low_flow_dur = 0.0;
        }

        let stalled = raw_stalled;
        self.is_stalled = stalled;

        let ds_ema = (-dt / 50.0).exp();
        self.stall_ema_num = ds_ema * self.stall_ema_num + if stalled { dt } else { 0.0 };
        self.stall_ema_den = ds_ema * self.stall_ema_den + dt;

        if stalled {
            self.stall_dur += dt;
        } else {
            let gap = timestamp - self.last_active_t;
            if self.stall_dur > 0.0 && gap > dt * 1.5 {
                self.burst_count += 1.0;
                if self.burst_count == 1.0 {
                    self.burst_interval_ema = gap;
                    self.burst_interval_var = 0.0;
                } else {
                    let diff_g = gap - self.burst_interval_ema;
                    self.burst_interval_ema = 0.7 * self.burst_interval_ema + 0.3 * gap;
                    self.burst_interval_var = 0.7 * self.burst_interval_var + 0.3 * (diff_g * diff_g);
                }
            } else if self.stall_dur == 0.0 {
                self.burst_count = (self.burst_count - 0.5).max(0.0);
            }

            let cv_gap = self.burst_interval_var.max(0.0).sqrt() / self.burst_interval_ema.max(EPS);
            let chunked_confirmed = self.burst_count >= 3.0 && cv_gap < 0.65;

            let eff_dt_act = if chunked_confirmed && self.stall_dur > 0.0 { gap } else { dt };
            self.last_active_t = timestamp;
            self.stall_dur = 0.0;

            let da = (-eff_dt_act / 25.0).exp();
            self.act_num = da * self.act_num + dc;
            self.act_den = da * self.act_den + eff_dt_act;
            self.v_active = self.act_num / self.act_den;

            if v_inst > EPS && vs_raw > EPS && v_cum > EPS {
                let v_obs = if chunked_confirmed { dc / eff_dt_act } else { v_inst }.max(EPS);
                let dev = (v_obs / vs_raw).ln();
                let c_dec = (-dt / 60.0).exp();
                let a_v = 1.0 - c_dec;
                self.vol_var = c_dec * self.vol_var + a_v * (dev * dev).min(4.0);

                let x_inst = v_obs.ln();
                match self.x_prev {
                    None => {
                        self.mu_log = x_inst;
                        self.x_prev = Some(x_inst);
                    }
                    Some(x_prev) => {
                        let d_prev = x_prev - self.mu_log;
                        self.mu_log = c_dec * self.mu_log + a_v * x_inst;
                        let d_curr = x_inst - self.mu_log;
                        self.var1 = c_dec * self.var1 + a_v * (d_curr * d_curr).min(5.0);
                        self.cov1 = c_dec * self.cov1 + a_v * (d_prev * d_curr).clamp(-2.0, 5.0);
                        self.x_prev = Some(x_inst);
                        self.n_act += 1.0;
                    }
                }

                let diff_cum = (v_obs / v_cum).ln().clamp(-2.0, 2.0);
                self.cusum_pos = (c_dec * self.cusum_pos + (diff_cum - 0.15) * dt).max(0.0);
                self.cusum_neg = (c_dec * self.cusum_neg + (-diff_cum - 0.15) * dt).max(0.0);
            }
        }

        let cv_gap = self.burst_interval_var.max(0.0).sqrt() / self.burst_interval_ema.max(EPS);
        let is_chunked_mode = self.burst_count >= 3.0
            && cv_gap < 0.65
            && self.stall_dur <= 1.5 * self.burst_interval_ema.max(2.0);

        if v_cum <= EPS {
            self.smooth_t_end = None;
            self.base_eta = None;
            self.eta_seconds = None;
            self.eta_p10 = None;
            self.eta_p90 = None;
            return None;
        }

        let floor_v = v_cum * 0.03;
        let v_fast = vf_raw.max(floor_v);
        let v_mid = vm_raw.max(floor_v);
        let v_slow = vs_raw.max(floor_v);

        // Online lag-1 autocorrelation persistence
        let shrink = self.n_act / (self.n_act + 12.0);
        let acf1 = (self.cov1 / self.var1.max(0.02)).clamp(0.0, 0.95);
        let acf_eff = (1.0 - shrink) * 0.55 + shrink * acf1;
        let acf_trust = ((0.35 + ACF_GAIN * acf_eff) / (0.35 + ACF_GAIN * 0.65)).clamp(0.2, 1.0);

        // Remaining horizon gate
        let eta_rough = remaining / v_mid.max(v_cum * 0.25);
        let h_short = 1.0 / (1.0 + (eta_rough / HORIZON_SCALE).powf(HORIZON_POWER));

        let vol = self.vol_var.max(1e-4).sqrt();
        let vol_trust = 1.0 / (1.0 + VOL_DAMPING * vol);

        // Asymmetric regime-shift detector
        let log_mid_cum = (v_mid / v_cum).ln();
        let z_signed = log_mid_cum / (vol + 0.08);
        let norm_t = (self.elapsed * 0.15 + 4.0).max(1.0);
        let (reg_score, reg_thresh) = if z_signed < 0.0 {
            (z_signed.abs() + 0.5 * (self.cusum_neg / norm_t), REGIME_NEG_THRESH)
        } else {
            (z_signed.abs() + 0.5 * (self.cusum_pos / norm_t), REGIME_POS_THRESH)
        };

        let x_reg = ((reg_score - reg_thresh) * REGIME_SLOPE).clamp(-12.0, 12.0);
        let r_shift = 1.0 / (1.0 + (-x_reg).exp());

        // Physics-bounded early slow-start ramp gate
        let early_decay = (-self.elapsed / RAMP_TAU).exp();
        let ramp_ratio = (v_fast / v_cum).ln().max(0.0);
        let ramp_gate = 1.0 - (-RAMP_GAIN * early_decay * ramp_ratio).exp();

        let w_fast = W_FAST_MAX
            * (0.20 + 0.80 * h_short.max(ramp_gate))
            * vol_trust
            * acf_trust
            * (0.5 + 0.5 * r_shift)
            + 0.85 * ramp_gate;
        let w_mid = W_MID_BASE
            * (0.35 + 0.65 * h_short + 0.9 * r_shift)
            * (0.4 + 0.6 * vol_trust)
            * (0.4 + 0.6 * acf_trust);
        let w_slow = W_SLOW_BASE
            * (1.0 - 0.5 * h_short)
            * (1.0 - 0.35 * r_shift)
            * (1.0 - 0.7 * ramp_gate);
        let w_cum = ((1.0 - h_short)
            * (1.0 - 0.85 * r_shift)
            * (1.0 - 0.90 * ramp_gate)
            * (0.6 + 0.8 * (1.0 - acf_trust * vol_trust)))
        .max(0.02);

        let w_sum = w_fast + w_mid + w_slow + w_cum;
        let mut v_pred = (w_fast * v_fast + w_mid * v_mid + w_slow * v_slow + w_cum * v_cum) / w_sum;
        v_pred *= (JENSEN_BOOST * self.vol_var).min(0.30).exp();

        let raw_eta = if stalled && self.v_active > EPS && !is_chunked_mode {
            let stall_frac = self.stall_ema_num / self.stall_ema_den.max(EPS);
            let v_act_eff = self.v_active * (1.0 - STALL_DUTY_WEIGHT * stall_frac).max(0.20);
            let v_eff = (0.5 * v_pred + 0.5 * v_act_eff).max(floor_v);
            let rem_stall = (STALL_ALPHA + self.stall_dur) / (STALL_BETA - 1.0).max(0.25);
            self.estimated_speed = Some(v_eff);
            (remaining / v_eff) + rem_stall
        } else if is_chunked_mode {
            let v_chunk = (0.5 * v_cum + 0.3 * v_slow + 0.2 * v_mid).max(floor_v);
            self.estimated_speed = Some(v_chunk);
            remaining / v_chunk
        } else {
            if v_pred <= EPS {
                self.smooth_t_end = None;
                self.base_eta = None;
                self.eta_seconds = None;
                self.eta_p10 = None;
                self.eta_p90 = None;
                self.estimated_speed = None;
                return None;
            }
            self.estimated_speed = Some(v_pred);
            remaining / v_pred
        };

        if !raw_eta.is_finite() {
            self.smooth_t_end = None;
            self.base_eta = None;
            self.eta_seconds = None;
            self.eta_p10 = None;
            self.eta_p90 = None;
            return None;
        }

        let eta_out = self.apply_display_smoothing(raw_eta, timestamp, dt);
        self.base_eta = Some(eta_out);
        self.eta_seconds = Some(eta_out);
        self.update_uncertainty(timestamp, c, dc, dt, remaining, eta_out);
        Some(eta_out)
    }

    fn compute_uncertainty_bounds(&mut self, eta_val: f64) -> f64 {
        let el = if self.elapsed > 0.5 { self.elapsed } else { 0.5 };
        let h_val = if eta_val > 0.5 { eta_val } else { 0.5 };
        let sig_cap = self.unc_sig_x2.clamp(0.02, 2.0);
        let x_h = self.unc_theta * h_val;
        let var_path = sig_cap * ou_g(x_h);
        let phi_h = ou_phi(x_h);
        let var_mean =
            (1.0 - phi_h).powi(2) * (2.0 * sig_cap / (self.unc_theta * el + 1.5));
        let var_early = 0.08 * (-el / 12.0).exp();
        let sig_eta = (var_path + var_mean + var_early).max(0.0025).sqrt();

        if self.is_stalled {
            let st_d = self.stall_dur;
            let lomax_p10_mult = (1.0_f64 - 0.10).powf(-1.0 / STALL_BETA) - 1.0;
            let lomax_p90_mult = (1.0_f64 - 0.90).powf(-1.0 / STALL_BETA) - 1.0;
            let st_p10 = (STALL_ALPHA + st_d) * lomax_p10_mult;
            let st_p90 = (STALL_ALPHA + st_d) * lomax_p90_mult;
            let rem_stall = (STALL_ALPHA + st_d) / (STALL_BETA - 1.0).max(0.25);
            let base_tr = (eta_val - rem_stall).max(0.0);
            self.eta_p10 = Some(base_tr * (-self.unc_q_lo * sig_eta).exp() + st_p10);
            self.eta_p90 = Some(base_tr * (self.unc_q_up * sig_eta).exp() + st_p90);
        } else {
            self.eta_p10 = Some(eta_val * (-self.unc_q_lo * sig_eta).exp());
            self.eta_p90 = Some(
                (eta_val * (self.unc_q_up * sig_eta).exp()).min(5.0 * eta_val + 60.0),
            );
        }
        sig_eta
    }

    fn update_uncertainty(
        &mut self,
        t: f64,
        c: f64,
        dc: f64,
        dt: f64,
        remaining: f64,
        eta_out: f64,
    ) {
        if dt > 0.0 && dc > 0.0 && !self.is_stalled {
            self.unc_b_dc += dc;
            self.unc_b_dt += dt;
            if self.unc_b_dt >= 1.0 {
                let vb = self.unc_b_dc / self.unc_b_dt;
                let xb = vb.max(EPS).ln();
                let a_mu = 1.0 - (-self.unc_b_dt / 60.0).exp();
                if !self.unc_has_xb {
                    self.unc_mu_x = xb;
                    self.unc_has_xb = true;
                } else {
                    let dx = xb - self.unc_mu_x;
                    self.unc_mu_x += a_mu * dx;
                    self.unc_sig_x2 =
                        (1.0 - a_mu) * self.unc_sig_x2 + a_mu * (dx * dx).min(4.0);
                    let ddx = xb - self.unc_prev_xb;
                    self.unc_sig_diff2 = (1.0 - a_mu) * self.unc_sig_diff2
                        + a_mu * ((ddx * ddx) / self.unc_b_dt).min(6.0);
                    self.unc_n_b += 1.0;
                    let th_raw = self.unc_sig_diff2 / (2.0 * self.unc_sig_x2.max(0.02));
                    self.unc_theta = ((self.unc_n_b * th_raw + 8.0 * 0.05)
                        / (self.unc_n_b + 8.0))
                        .clamp(0.004, 0.80);
                }
                self.unc_prev_xb = xb;
                self.unc_b_dc = 0.0;
                self.unc_b_dt = 0.0;
            }
        }

        let sig_eta = self.compute_uncertainty_bounds(eta_out);
        let v_pred = (remaining / eta_out.max(1e-6)).max(EPS);
        let sig_slot = sig_eta.max(0.06);

        // 2-slot O(1) Adaptive Conformal Inference (3s & 15s)
        match self.unc_slot_s_t {
            None => {
                self.unc_slot_s_t = Some(t);
                self.unc_slot_s_c = c;
                self.unc_slot_s_v = v_pred;
                self.unc_slot_s_sig = sig_slot;
            }
            Some(slot_t) if t - slot_t >= 3.0 => {
                let v_real = (c - self.unc_slot_s_c) / (t - slot_t);
                if v_real > EPS {
                    let z_s = (self.unc_slot_s_v / v_real).ln() / self.unc_slot_s_sig;
                    let miss_up = if z_s > self.unc_q_up { 1.0 } else { 0.0 };
                    let miss_lo = if -z_s > self.unc_q_lo { 1.0 } else { 0.0 };
                    self.unc_q_up = (self.unc_q_up + UNC_ACI_GAMMA_S * (miss_up - 0.10))
                        .clamp(0.70, 3.8);
                    self.unc_q_lo = (self.unc_q_lo + UNC_ACI_GAMMA_S * (miss_lo - 0.10))
                        .clamp(0.70, 3.8);
                }
                self.unc_slot_s_t = Some(t);
                self.unc_slot_s_c = c;
                self.unc_slot_s_v = v_pred;
                self.unc_slot_s_sig = sig_slot;
            }
            Some(_) => {}
        }

        match self.unc_slot_m_t {
            None => {
                self.unc_slot_m_t = Some(t);
                self.unc_slot_m_c = c;
                self.unc_slot_m_v = v_pred;
                self.unc_slot_m_sig = sig_slot;
            }
            Some(slot_t) if t - slot_t >= 15.0 => {
                let v_real = (c - self.unc_slot_m_c) / (t - slot_t);
                if v_real > EPS {
                    let z_m = (self.unc_slot_m_v / v_real).ln() / self.unc_slot_m_sig;
                    let miss_up = if z_m > self.unc_q_up { 1.0 } else { 0.0 };
                    let miss_lo = if -z_m > self.unc_q_lo { 1.0 } else { 0.0 };
                    self.unc_q_up = (self.unc_q_up + UNC_ACI_GAMMA_M * (miss_up - 0.10))
                        .clamp(0.70, 3.8);
                    self.unc_q_lo = (self.unc_q_lo + UNC_ACI_GAMMA_M * (miss_lo - 0.10))
                        .clamp(0.70, 3.8);
                }
                self.unc_slot_m_t = Some(t);
                self.unc_slot_m_c = c;
                self.unc_slot_m_v = v_pred;
                self.unc_slot_m_sig = sig_slot;
            }
            Some(_) => {}
        }
    }

    /// Return an immutable snapshot of all current progress & ETA metrics.
    #[must_use]
    pub fn snapshot(&self) -> EtaSnapshot {
        EtaSnapshot {
            completed: self.completed,
            total: self.total,
            remaining: self.remaining(),
            progress: self.progress(),
            elapsed_seconds: self.elapsed,
            eta_seconds: self.eta_seconds,
            speed: self.estimated_speed,
            is_stalled: self.is_stalled,
            is_finished: self.is_finished(),
            eta_formatted: self.format_eta(),
            eta_p10: self.eta_p10,
            eta_p90: self.eta_p90,
        }
    }

    /// Format current ETA into a human-readable string (exact 1:1 parity with Python/TS).
    #[must_use]
    pub fn format_eta(&self) -> String {
        format_eta(self.eta_seconds)
    }

    /// Format estimated speed (e.g. `42.5 MB/s` for `"B"` or `120.0 items/s`).
    #[must_use]
    pub fn format_speed(&self, unit: &str) -> String {
        format_speed(self.estimated_speed, unit)
    }
}

impl fmt::Display for SmartEta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "SmartEta(completed={:.1}, total={:.1}, progress={:.1}%, eta={})",
            self.completed,
            self.total,
            self.progress() * 100.0,
            self.format_eta()
        )
    }
}
