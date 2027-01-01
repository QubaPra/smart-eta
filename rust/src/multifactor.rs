//! Multi-factor O(K) online ETA estimator for multi-dimensional progress.
//!
//! Designed for transfers and workloads driven by K simultaneous cost factors,
//! such as `[bytes, files]` (file copies, backups, archives) or
//! `[text_bytes, binary_bytes, media_bytes]` (compression), where 1D byte-only
//! estimators fail when the workload mix changes mid-flight.
//!
//! Algorithm (v1.3.0): 2-Streak Student-t Log-Space EKF (Diagonal O(K), zero
//! matrices, zero linear solvers). Parameterizes factor costs as
//! `alpha_j = exp(theta_j)` so costs stay strictly positive without NNLS, uses
//! exact Student-t redescending weights to suppress single-tick outliers (e.g.
//! antivirus locks), and opens process noise via a 2-streak CUSUM gate on
//! sustained speed shifts (e.g. USB RAM-cache cliffs or thermal throttling).

use std::fmt;
use std::time::Instant;

use crate::{format_eta, SmartEtaError};

// Core tuned constants (shared across all language ports)
const R0: f64 = 0.04;
const NU: f64 = 3.0;
const Q_BASE: f64 = 0.0012;
const Q_SHIFT: f64 = 0.30;
const V_INIT: f64 = 1.8;
const V_MIN: f64 = 0.008;
const V_MAX: f64 = 4.0;
const EPS_MIX: f64 = 0.06;
const CUSUM_CLIP: f64 = 0.70;
const CUSUM_THRESH: f64 = 0.20;
const CUSUM_DRIFT: f64 = 0.18;
const CUSUM_DECAY: f64 = 0.35;
const CUSUM_DEADZONE: f64 = 0.72;
const CUSUM_SCALE: f64 = 1.15;
const CUSUM_CAP: f64 = 4.0;
const STEP_CLIP: f64 = 1.2;
const MIN_ALPHA: f64 = 1e-6;
const MAX_ALPHA: f64 = 1e8;
const DUTY_TAU: f64 = 40.0;
const MIN_DUTY: f64 = 0.25;
const STALL_THRESHOLD: f64 = 2.0;
const LOMAX_ALPHA: f64 = 2.5;
const LOMAX_DENOM: f64 = 2.5;

fn validate_finite_pos(val: f64, err: SmartEtaError) -> Result<f64, SmartEtaError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(err);
    }
    Ok(val)
}

fn validate_finite_nonneg(val: f64, err: SmartEtaError) -> Result<f64, SmartEtaError> {
    if !val.is_finite() || val < 0.0 {
        return Err(err);
    }
    Ok(val)
}

/// Configuration options for [`MultiFactorEta`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiFactorEtaOptions {
    /// Optional UI display smoothing in `[0.0, 1.0]`.
    pub smoothness: f64,
    /// Optional starting completed amounts per dimension.
    pub initial: Option<Vec<f64>>,
    /// Optional explicit starting timestamp in seconds (for deterministic clocks).
    pub start_time: Option<f64>,
}

impl MultiFactorEtaOptions {
    /// Create default options (`smoothness = 0.0`, `initial = None`, `start_time = None`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            smoothness: 0.0,
            initial: None,
            start_time: None,
        }
    }

    #[must_use]
    pub const fn with_smoothness(mut self, smoothness: f64) -> Self {
        self.smoothness = smoothness;
        self
    }

    #[must_use]
    pub fn with_initial(mut self, initial: impl Into<Vec<f64>>) -> Self {
        self.initial = Some(initial.into());
        self
    }

    #[must_use]
    pub const fn with_start_time(mut self, start_time: f64) -> Self {
        self.start_time = Some(start_time);
        self
    }
}

impl Default for MultiFactorEtaOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Zero-dependency O(K) online ETA estimator for K simultaneous cost factors.
#[derive(Debug, Clone)]
pub struct MultiFactorEta {
    totals: Vec<f64>,
    k: usize,
    smoothness: f64,
    origin: Instant,
    start_time: f64,
    last_t: f64,
    completed: Vec<f64>,
    prev_u: Vec<f64>,
    theta: Vec<f64>,
    alpha: Vec<f64>,
    v_diag: Vec<f64>,
    initialized: bool,
    active_time: f64,
    stall_time: f64,
    duty_ema: f64,
    cusum_pos: f64,
    cusum_neg: f64,
    disp_eta: Option<f64>,
    raw_eta: Option<f64>,
    is_done: bool,
    is_stalled: bool,
    paused_at: Option<f64>,
    paused_total: f64,
}

impl MultiFactorEta {
    /// Create a new estimator with default options.
    pub fn new(totals: &[f64]) -> Result<Self, SmartEtaError> {
        Self::try_new(totals, MultiFactorEtaOptions::default())
    }

    /// Create a new estimator with explicit [`MultiFactorEtaOptions`].
    pub fn try_new(
        totals: &[f64],
        options: MultiFactorEtaOptions,
    ) -> Result<Self, SmartEtaError> {
        if totals.is_empty() {
            return Err(SmartEtaError::EmptyDimensions);
        }
        let mut parsed_totals = Vec::with_capacity(totals.len());
        for &t in totals {
            parsed_totals.push(validate_finite_pos(t, SmartEtaError::InvalidTotal)?);
        }
        let k = parsed_totals.len();

        if !options.smoothness.is_finite()
            || options.smoothness < 0.0
            || options.smoothness > 1.0
        {
            return Err(SmartEtaError::InvalidSmoothness);
        }

        let init_vals = match options.initial {
            Some(init) => {
                if init.len() != k {
                    return Err(SmartEtaError::DimensionMismatch);
                }
                let mut v = Vec::with_capacity(k);
                for x in init {
                    v.push(validate_finite_nonneg(x, SmartEtaError::InvalidInitial)?);
                }
                v
            }
            None => vec![0.0; k],
        };

        let now = match options.start_time {
            Some(t) => {
                if !t.is_finite() {
                    return Err(SmartEtaError::InvalidStartTime);
                }
                t
            }
            None => 0.0,
        };

        let mut est = Self {
            totals: parsed_totals,
            k,
            smoothness: options.smoothness,
            origin: Instant::now(),
            start_time: now,
            last_t: now,
            completed: Vec::new(),
            prev_u: Vec::new(),
            theta: Vec::new(),
            alpha: Vec::new(),
            v_diag: Vec::new(),
            initialized: false,
            active_time: 0.0,
            stall_time: 0.0,
            duty_ema: 1.0,
            cusum_pos: 0.0,
            cusum_neg: 0.0,
            disp_eta: None,
            raw_eta: None,
            is_done: false,
            is_stalled: false,
            paused_at: None,
            paused_total: 0.0,
        };
        est.init_state(&init_vals, now);
        Ok(est)
    }

    fn init_state(&mut self, init_vals: &[f64], now: f64) {
        let init_th = 10.0_f64.ln();
        self.origin = Instant::now();
        self.start_time = now;
        self.last_t = now;
        self.completed = (0..self.k)
            .map(|j| init_vals[j].min(self.totals[j]))
            .collect();
        self.prev_u = (0..self.k)
            .map(|j| self.completed[j] / self.totals[j])
            .collect();
        self.theta = vec![init_th; self.k];
        self.alpha = vec![init_th.exp(); self.k];
        self.v_diag = vec![V_INIT; self.k];
        self.initialized = false;
        self.active_time = 0.0;
        self.stall_time = 0.0;
        self.duty_ema = 1.0;
        self.cusum_pos = 0.0;
        self.cusum_neg = 0.0;
        self.is_done = (0..self.k).all(|j| self.completed[j] >= self.totals[j]);
        if self.is_done {
            self.disp_eta = Some(0.0);
            self.raw_eta = Some(0.0);
        } else {
            self.disp_eta = None;
            self.raw_eta = None;
        }
        self.is_stalled = false;
        self.paused_at = None;
        self.paused_total = 0.0;
    }

    fn now_secs(&self) -> f64 {
        self.start_time + self.origin.elapsed().as_secs_f64()
    }

    fn effective_time(&self, raw_t: f64) -> Result<f64, SmartEtaError> {
        if !raw_t.is_finite() {
            return Err(SmartEtaError::InvalidTimestamp);
        }
        if let Some(p) = self.paused_at {
            Ok(p - self.paused_total)
        } else {
            Ok(raw_t - self.paused_total)
        }
    }

    /// Pause the estimator clock using the internal monotonic clock.
    pub fn pause(&mut self) {
        let t = self.now_secs();
        let _ = self.pause_at(t);
    }

    /// Pause the estimator clock at an explicit `timestamp` (seconds).
    pub fn pause_at(&mut self, timestamp: f64) -> Result<(), SmartEtaError> {
        if self.paused_at.is_some() {
            return Ok(());
        }
        if !timestamp.is_finite() {
            return Err(SmartEtaError::InvalidTimestamp);
        }
        self.paused_at = Some(timestamp);
        Ok(())
    }

    /// Resume the estimator clock after [`MultiFactorEta::pause`].
    pub fn resume(&mut self) {
        let t = self.now_secs();
        let _ = self.resume_at(t);
    }

    /// Resume the estimator clock at an explicit `timestamp` (seconds).
    pub fn resume_at(&mut self, timestamp: f64) -> Result<(), SmartEtaError> {
        let Some(paused_at) = self.paused_at else {
            return Ok(());
        };
        if !timestamp.is_finite() {
            return Err(SmartEtaError::InvalidTimestamp);
        }
        if timestamp > paused_at {
            self.paused_total += timestamp - paused_at;
        }
        self.paused_at = None;
        Ok(())
    }

    /// Update per-dimension totals dynamically mid-flight.
    pub fn set_totals(&mut self, totals: &[f64]) -> Result<(), SmartEtaError> {
        if totals.len() != self.k {
            return Err(SmartEtaError::DimensionMismatch);
        }
        let mut new_totals = Vec::with_capacity(self.k);
        for &t in totals {
            new_totals.push(validate_finite_pos(t, SmartEtaError::InvalidTotal)?);
        }
        let lo_theta = MIN_ALPHA.ln();
        let hi_theta = MAX_ALPHA.ln();
        for (j, &new_t) in new_totals.iter().enumerate() {
            let scale_ratio = new_t / self.totals[j];
            self.theta[j] = (self.theta[j] + scale_ratio.ln()).clamp(lo_theta, hi_theta);
            self.alpha[j] = self.theta[j].exp();
            self.totals[j] = new_t;
            self.prev_u[j] = (self.completed[j] / self.totals[j]).min(1.0);
        }
        self.is_done = (0..self.k).all(|j| self.completed[j] >= self.totals[j]);
        if self.is_done {
            self.raw_eta = Some(0.0);
            self.disp_eta = Some(0.0);
        }
        Ok(())
    }

    /// Reset estimator state for a fresh run. Atomic on validation error.
    pub fn reset(
        &mut self,
        totals: Option<&[f64]>,
        initial: Option<&[f64]>,
        start_time: Option<f64>,
    ) -> Result<(), SmartEtaError> {
        let new_totals = match totals {
            Some(ts) => {
                if ts.is_empty() {
                    return Err(SmartEtaError::EmptyDimensions);
                }
                let mut v = Vec::with_capacity(ts.len());
                for &t in ts {
                    v.push(validate_finite_pos(t, SmartEtaError::InvalidTotal)?);
                }
                Some(v)
            }
            None => None,
        };
        let target_k = new_totals.as_ref().map_or(self.k, Vec::len);

        let init_vals = match initial {
            Some(init) => {
                if init.len() != target_k {
                    return Err(SmartEtaError::DimensionMismatch);
                }
                let mut v = Vec::with_capacity(target_k);
                for &x in init {
                    v.push(validate_finite_nonneg(x, SmartEtaError::InvalidInitial)?);
                }
                v
            }
            None => vec![0.0; target_k],
        };

        let now = match start_time {
            Some(t) => {
                if !t.is_finite() {
                    return Err(SmartEtaError::InvalidStartTime);
                }
                t
            }
            None => 0.0,
        };

        if let Some(nt) = new_totals {
            self.totals = nt;
            self.k = target_k;
        }
        self.init_state(&init_vals, now);
        Ok(())
    }

    /// Update with cumulative completed amounts using the internal monotonic clock.
    pub fn update(&mut self, completed: &[f64]) -> Result<Option<f64>, SmartEtaError> {
        let t = self.now_secs();
        self.update_at(completed, t)
    }

    /// Update with cumulative completed amounts at an explicit `timestamp` (seconds).
    pub fn update_at(
        &mut self,
        completed: &[f64],
        timestamp: f64,
    ) -> Result<Option<f64>, SmartEtaError> {
        if completed.len() != self.k {
            return Err(SmartEtaError::DimensionMismatch);
        }
        let mut vals = Vec::with_capacity(self.k);
        for &v in completed {
            vals.push(validate_finite_nonneg(v, SmartEtaError::InvalidValue)?);
        }
        let t = self.effective_time(timestamp)?;

        for (j, &val) in vals.iter().enumerate() {
            if val > self.completed[j] {
                self.completed[j] = val.min(self.totals[j]);
            }
        }

        let u: Vec<f64> = (0..self.k)
            .map(|j| (self.completed[j] / self.totals[j]).min(1.0))
            .collect();

        if (0..self.k).all(|j| self.completed[j] >= self.totals[j]) {
            self.prev_u = u;
            self.last_t = self.last_t.max(t);
            self.is_done = true;
            self.is_stalled = false;
            self.raw_eta = Some(0.0);
            self.disp_eta = Some(0.0);
            return Ok(Some(0.0));
        }

        let dt = t - self.last_t;
        if dt <= 0.0 {
            self.prev_u = u;
            return Ok(self.disp_eta);
        }

        let du: Vec<f64> = (0..self.k)
            .map(|j| (u[j] - self.prev_u[j]).max(0.0))
            .collect();
        self.last_t = t;
        self.prev_u = u;

        let du_sum: f64 = du.iter().sum();
        let a_duty = 1.0 - (-dt / DUTY_TAU).exp();
        if du_sum <= 1e-12 {
            self.stall_time += dt;
            self.duty_ema *= 1.0 - a_duty;
            self.is_stalled = self.stall_time >= STALL_THRESHOLD;
        } else {
            self.active_time += dt;
            self.stall_time = 0.0;
            self.duty_ema = (1.0 - a_duty) * self.duty_ema + a_duty;
            self.is_stalled = false;

            if !self.initialized {
                let init_a = (dt / du_sum).clamp(MIN_ALPHA, MAX_ALPHA);
                let init_th = init_a.ln();
                self.theta.fill(init_th);
                self.alpha.fill(init_th.exp());
                self.initialized = true;
            }

            let pred_dt = (0..self.k)
                .map(|j| self.alpha[j] * du[j])
                .sum::<f64>()
                .max(1e-9);
            let e_t = (dt / pred_dt).ln();

            // 2-Streak CUSUM gate: single outlier stays below deadzone -> shift = 0.0
            let c_lr = e_t.clamp(-CUSUM_CLIP, CUSUM_CLIP);
            if c_lr > CUSUM_THRESH {
                self.cusum_pos = (self.cusum_pos + c_lr - CUSUM_DRIFT).min(CUSUM_CAP);
                self.cusum_neg *= CUSUM_DECAY;
            } else if c_lr < -CUSUM_THRESH {
                self.cusum_neg = (self.cusum_neg - c_lr - CUSUM_DRIFT).min(CUSUM_CAP);
                self.cusum_pos *= CUSUM_DECAY;
            } else {
                self.cusum_pos *= CUSUM_DECAY;
                self.cusum_neg *= CUSUM_DECAY;
            }

            let peak_c = self.cusum_pos.max(self.cusum_neg);
            let shift = ((peak_c - CUSUM_DEADZONE) / CUSUM_SCALE).clamp(0.0, 1.0);

            let h: Vec<f64> = (0..self.k)
                .map(|j| {
                    (1.0 - EPS_MIX) * ((self.alpha[j] * du[j]) / pred_dt)
                        + EPS_MIX * (du[j] / du_sum)
                })
                .collect();

            let mut q_vec = vec![0.0; self.k];
            let mut hq = 0.0;
            for j in 0..self.k {
                let vj = (self.v_diag[j] + Q_BASE * h[j] + Q_SHIFT * shift).min(V_MAX);
                self.v_diag[j] = vj;
                let qj = vj * h[j];
                q_vec[j] = qj;
                hq += h[j] * qj;
            }

            let s0 = hq + R0;
            let w_rob = ((NU + 1.0) / (NU + (e_t * e_t) / s0.max(1e-9))).powf(1.0 - shift);
            let r_eff = R0 / w_rob.max(0.015);

            let s_tot = hq + r_eff;
            if s_tot > 1e-12 {
                let lo_theta = MIN_ALPHA.ln();
                let hi_theta = MAX_ALPHA.ln();
                for (j, &qj) in q_vec.iter().enumerate() {
                    let k_gain = qj / s_tot;
                    let step = (k_gain * e_t).clamp(-STEP_CLIP, STEP_CLIP);
                    self.theta[j] = (self.theta[j] + step).clamp(lo_theta, hi_theta);
                    self.alpha[j] = self.theta[j].exp();
                    self.v_diag[j] = (self.v_diag[j] - (qj * qj) / s_tot)
                        .clamp(V_MIN, V_MAX);
                }
            }
        }

        if !self.initialized {
            return Ok(None);
        }

        let mut raw_eta: f64 = (0..self.k)
            .map(|j| self.alpha[j] * (1.0 - self.prev_u[j]).max(0.0))
            .sum();
        raw_eta /= self.duty_ema.max(MIN_DUTY);
        if self.stall_time >= STALL_THRESHOLD {
            raw_eta += (LOMAX_ALPHA + self.stall_time) / LOMAX_DENOM;
        }

        self.raw_eta = Some(raw_eta);
        if self.smoothness > 0.0 {
            if let Some(disp) = self.disp_eta {
                let expected = (disp - dt).max(0.0);
                let tau_disp = 1.5 + 8.0 * self.smoothness;
                let a_disp = 1.0 - (-dt / tau_disp).exp();
                self.disp_eta = Some(expected + a_disp * (raw_eta - expected));
            } else {
                self.disp_eta = Some(raw_eta);
            }
        } else {
            self.disp_eta = Some(raw_eta);
        }

        Ok(self.disp_eta)
    }

    /// Advance each dimension by delta amounts using the internal monotonic clock.
    pub fn advance(&mut self, deltas: &[f64]) -> Result<Option<f64>, SmartEtaError> {
        let t = self.now_secs();
        self.advance_at(deltas, t)
    }

    /// Advance each dimension by delta amounts at an explicit `timestamp` (seconds).
    pub fn advance_at(
        &mut self,
        deltas: &[f64],
        timestamp: f64,
    ) -> Result<Option<f64>, SmartEtaError> {
        if deltas.len() != self.k {
            return Err(SmartEtaError::DimensionMismatch);
        }
        let mut new_completed = Vec::with_capacity(self.k);
        for (j, &delta) in deltas.iter().enumerate() {
            let d = validate_finite_nonneg(delta, SmartEtaError::InvalidValue)?;
            new_completed.push(self.completed[j] + d);
        }
        self.update_at(&new_completed, timestamp)
    }

    /// Side-effect-free ETA query using the internal monotonic clock.
    #[must_use]
    pub fn predict(&self) -> Option<f64> {
        let t = self.now_secs();
        self.predict_at(t)
    }

    /// Side-effect-free ETA query at an explicit `timestamp` (seconds).
    #[must_use]
    pub fn predict_at(&self, timestamp: f64) -> Option<f64> {
        if self.is_done {
            return Some(0.0);
        }
        if !self.initialized {
            return None;
        }
        let disp = self.disp_eta?;
        let Ok(t) = self.effective_time(timestamp) else {
            return Some(disp);
        };
        let dt = (t - self.last_t).max(0.0);
        Some((disp - dt).max(0.0))
    }

    /// Format current ETA using the standard smart-eta formatter.
    #[must_use]
    pub fn format_eta(&self) -> String {
        format_eta(self.disp_eta)
    }

    #[must_use]
    #[inline]
    pub fn eta_seconds(&self) -> Option<f64> {
        self.disp_eta
    }

    #[must_use]
    pub fn progress(&self) -> f64 {
        let sum: f64 = (0..self.k)
            .map(|j| self.completed[j] / self.totals[j])
            .sum();
        sum / self.k as f64
    }

    #[must_use]
    #[inline]
    pub fn is_done(&self) -> bool {
        self.is_done
    }

    #[must_use]
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused_at.is_some()
    }

    #[must_use]
    #[inline]
    pub fn is_stalled(&self) -> bool {
        self.is_stalled
    }

    #[must_use]
    #[inline]
    pub fn elapsed(&self) -> f64 {
        (self.last_t - self.start_time).max(0.0)
    }

    /// Current estimated total seconds per full dimension (`alpha = exp(theta)` vector).
    #[must_use]
    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.alpha
    }

    #[must_use]
    #[inline]
    pub fn totals(&self) -> &[f64] {
        &self.totals
    }

    #[must_use]
    #[inline]
    pub fn completed(&self) -> &[f64] {
        &self.completed
    }

    #[must_use]
    #[inline]
    pub fn dimensions(&self) -> usize {
        self.k
    }
}

impl fmt::Display for MultiFactorEta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MultiFactorEta(dims={}, progress={:.1}%, eta={})",
            self.k,
            self.progress() * 100.0,
            self.format_eta()
        )
    }
}
