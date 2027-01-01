//! Multi-stage pipeline and ML-epoch ETA estimator (Pure James-Stein + Fenton-Wilkinson).
//!
//! Combines per-stage [`SmartEta`] (handling stalls, bursts, and speed drops
//! inside the active stage) with:
//! - When priors are estimated seconds (`priors_are_seconds = true`): Pure
//!   James-Stein SNR Empirical Bayes shrinkage + Fenton-Wilkinson multi-stage
//!   sum correction + stall-discounted stage reliability weights + smooth
//!   cold-start boundary prior.
//! - When priors are relative weights (`priors_are_seconds = false`, e.g. ML
//!   epochs): stage-0 JIT/cache warmup detection (>1.5x slower than stage 1),
//!   recency-weighted EMA, and shrunken linear drift tracking for thermal
//!   throttling.

use std::fmt;
use std::time::Instant;

use crate::{format_eta, SmartEta, SmartEtaError, SmartEtaOptions};

// Core tuned constants (shared across all language ports)
const MIN_RATIO: f64 = 1e-4;
const COLD_PRIOR_FRAC: f64 = 0.20;
const COLD_PRIOR_TAU: f64 = 0.05;
const CUR_WEIGHT_HALF: f64 = 0.08;
const MIN_STALL_WEIGHT: f64 = 0.25;
const SEC_CUR_FRAC: f64 = 0.06;
const SEC_WARMUP_RATIO: f64 = 1.6;
const SEC_WARMUP_WEIGHT: f64 = 0.20;
const SINGLE_SIGMA_BASE: f64 = 0.50;
const SINGLE_SIGMA_LOG_MULT: f64 = 0.40;
const FW_SCALE: f64 = 0.40;
const FW_SIG_CAP: f64 = 0.60;
const WARMUP_RATIO: f64 = 1.5;
const EMA_ALPHA: f64 = 0.45;
const WARMUP_LIVE_FRAC: f64 = 0.25;
const WARMUP_LIVE_MULT: f64 = 1.2;
const WARMUP_LIVE_CAP: f64 = 0.85;
const WEIGHT_CUR_FRAC: f64 = 0.20;
const WEIGHT_CUR_MULT: f64 = 0.30;
const DRIFT_SHRINK_C: f64 = 2.5;
const DRIFT_MIN: f64 = -0.04;
const DRIFT_MAX: f64 = 0.05;

/// Configuration options for [`StageEta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StageEtaOptions {
    /// If `true`, priors are estimated durations in seconds; if `false`, relative weights.
    pub priors_are_seconds: bool,
    /// Optional UI display smoothing in `[0.0, 1.0]`.
    pub smoothness: f64,
    /// Optional explicit starting timestamp in seconds (for deterministic clocks).
    pub start_time: Option<f64>,
}

impl StageEtaOptions {
    /// Create default options (`priors_are_seconds = false`, `smoothness = 0.0`, `start_time = None`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            priors_are_seconds: false,
            smoothness: 0.0,
            start_time: None,
        }
    }

    #[must_use]
    pub const fn with_priors_are_seconds(mut self, priors_are_seconds: bool) -> Self {
        self.priors_are_seconds = priors_are_seconds;
        self
    }

    #[must_use]
    pub const fn with_smoothness(mut self, smoothness: f64) -> Self {
        self.smoothness = smoothness;
        self
    }

    #[must_use]
    pub const fn with_start_time(mut self, start_time: f64) -> Self {
        self.start_time = Some(start_time);
        self
    }
}

impl Default for StageEtaOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Zero-dependency ETA estimator for multi-stage pipelines and ML epochs.
#[derive(Debug, Clone)]
pub struct StageEta {
    priors: Vec<f64>,
    priors_are_seconds: bool,
    smoothness: f64,
    origin: Instant,
    clock_origin: f64,
    active_idx: Option<usize>,
    active_eta: Option<SmartEta>,
    active_start_t: f64,
    active_stalled_ticks: u64,
    active_total_ticks: u64,
    stage_completed: Vec<bool>,
    stage_durations: Vec<Option<f64>>,
    completed_ratios: Vec<f64>,
    completed_log_ratios: Vec<f64>,
    completed_weights: Vec<f64>,
    completed_indices: Vec<usize>,
    last_scale: f64,
    disp_eta: Option<f64>,
    last_t: Option<f64>,
    paused_at: Option<f64>,
    paused_total: f64,
}

impl StageEta {
    /// Create a new estimator with default options (relative weight priors).
    pub fn new(priors: &[f64]) -> Result<Self, SmartEtaError> {
        Self::try_new(priors, StageEtaOptions::default())
    }

    /// Create a new estimator with explicit [`StageEtaOptions`].
    pub fn try_new(priors: &[f64], options: StageEtaOptions) -> Result<Self, SmartEtaError> {
        if priors.is_empty() {
            return Err(SmartEtaError::EmptyDimensions);
        }
        let mut parsed = Vec::with_capacity(priors.len());
        for &p in priors {
            if !p.is_finite() || p <= 0.0 {
                return Err(SmartEtaError::InvalidPrior);
            }
            parsed.push(p);
        }

        if !options.smoothness.is_finite()
            || options.smoothness < 0.0
            || options.smoothness > 1.0
        {
            return Err(SmartEtaError::InvalidSmoothness);
        }

        if let Some(t) = options.start_time {
            if !t.is_finite() {
                return Err(SmartEtaError::InvalidStartTime);
            }
        }

        let m = parsed.len();
        Ok(Self {
            priors: parsed,
            priors_are_seconds: options.priors_are_seconds,
            smoothness: options.smoothness,
            origin: Instant::now(),
            clock_origin: options.start_time.unwrap_or(0.0),
            active_idx: None,
            active_eta: None,
            active_start_t: 0.0,
            active_stalled_ticks: 0,
            active_total_ticks: 0,
            stage_completed: vec![false; m],
            stage_durations: vec![None; m],
            completed_ratios: Vec::new(),
            completed_log_ratios: Vec::new(),
            completed_weights: Vec::new(),
            completed_indices: Vec::new(),
            last_scale: 1.0,
            disp_eta: None,
            last_t: options.start_time,
            paused_at: None,
            paused_total: 0.0,
        })
    }

    fn now_secs(&self) -> f64 {
        self.clock_origin + self.origin.elapsed().as_secs_f64()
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

    /// Pause the pipeline clock using the internal monotonic clock.
    pub fn pause(&mut self) {
        let t = self.now_secs();
        let _ = self.pause_at(t);
    }

    /// Pause the pipeline clock at an explicit `timestamp` (seconds).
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

    /// Resume the pipeline clock after [`StageEta::pause`].
    pub fn resume(&mut self) {
        let t = self.now_secs();
        let _ = self.resume_at(t);
    }

    /// Resume the pipeline clock at an explicit `timestamp` (seconds).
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

    /// Mark the currently active stage as complete using the internal monotonic clock.
    pub fn finish_stage(&mut self) {
        let t = self.now_secs();
        let _ = self.finish_stage_at(t);
    }

    /// Mark the currently active stage as complete at an explicit `timestamp` (seconds).
    pub fn finish_stage_at(&mut self, timestamp: f64) -> Result<(), SmartEtaError> {
        let Some(idx) = self.active_idx else {
            return Ok(());
        };
        if self.active_eta.is_none() {
            return Ok(());
        }
        let t = self.effective_time(timestamp)?;
        let dur = (t - self.active_start_t).max(0.0);
        if !self.stage_completed[idx] {
            self.stage_completed[idx] = true;
            self.stage_durations[idx] = Some(dur);
            if dur > 0.0 {
                let r_done = dur / self.priors[idx];
                let rho = 1.0
                    - (self.active_stalled_ticks as f64 / self.active_total_ticks.max(1) as f64);
                self.completed_ratios.push(r_done);
                self.completed_log_ratios.push(r_done.max(MIN_RATIO).ln());
                self.completed_weights
                    .push((rho * rho).max(MIN_STALL_WEIGHT));
                self.completed_indices.push(idx);
            }
        }
        self.active_eta = None;
        self.active_idx = None;
        self.active_stalled_ticks = 0;
        self.active_total_ticks = 0;
        self.last_t = Some(t);
        if self.stage_completed.iter().all(|&c| c) {
            self.disp_eta = Some(0.0);
        }
        Ok(())
    }

    /// Start stage `index` with work `total` using the internal monotonic clock.
    pub fn start_stage(&mut self, index: usize, total: f64) -> Result<(), SmartEtaError> {
        let t = self.now_secs();
        self.start_stage_with_initial_at(index, total, 0.0, t)
    }

    /// Start stage `index` with work `total` and `initial` offset using the internal monotonic clock.
    pub fn start_stage_with_initial(
        &mut self,
        index: usize,
        total: f64,
        initial: f64,
    ) -> Result<(), SmartEtaError> {
        let t = self.now_secs();
        self.start_stage_with_initial_at(index, total, initial, t)
    }

    /// Start stage `index` with work `total` at an explicit `timestamp` (seconds).
    pub fn start_stage_at(
        &mut self,
        index: usize,
        total: f64,
        timestamp: f64,
    ) -> Result<(), SmartEtaError> {
        self.start_stage_with_initial_at(index, total, 0.0, timestamp)
    }

    /// Start stage `index` with work `total` and `initial` offset at an explicit `timestamp` (seconds).
    pub fn start_stage_with_initial_at(
        &mut self,
        index: usize,
        total: f64,
        initial: f64,
        timestamp: f64,
    ) -> Result<(), SmartEtaError> {
        if index >= self.priors.len() {
            return Err(SmartEtaError::InvalidStageIndex);
        }
        let t = self.effective_time(timestamp)?;
        let stage_eta = SmartEta::try_new(
            total,
            SmartEtaOptions::new()
                .with_smoothness(0.0)
                .with_initial(initial)
                .with_start_time(t),
        )?;
        if self.active_idx.is_some() && self.active_eta.is_some() {
            self.finish_stage_at(t + self.paused_total)?;
        }
        self.active_idx = Some(index);
        self.active_start_t = t;
        self.active_stalled_ticks = 0;
        self.active_total_ticks = 0;
        self.active_eta = Some(stage_eta);
        self.last_t = Some(t);
        Ok(())
    }

    /// Dynamically update total work of the currently active stage.
    pub fn set_stage_total(&mut self, total: f64) -> Result<(), SmartEtaError> {
        let active = self.active_eta.as_mut().ok_or(SmartEtaError::NoActiveStage)?;
        active.set_total(total)?;
        Ok(())
    }

    fn compute_stage_and_future(
        &self,
        cur_el: f64,
        cur_frac: f64,
        cur_rem: f64,
    ) -> (f64, f64, Option<f64>) {
        let Some(active_idx) = self.active_idx else {
            return (cur_rem, 0.0, None);
        };
        let cur_p = self.priors[active_idx];

        // Cold-start prior ONLY when priors_are_seconds=true
        let cur_rem_eff = if self.priors_are_seconds && cur_frac < COLD_PRIOR_FRAC {
            let prior_cur_rem = (cur_p * self.last_scale - cur_el).max(0.0);
            let lam_cold = (-cur_frac / COLD_PRIOR_TAU).exp();
            (1.0 - lam_cold) * cur_rem + lam_cold * prior_cur_rem
        } else {
            cur_rem
        };

        let rem_list: Vec<f64> = (0..self.priors.len())
            .filter(|&j| j != active_idx && !self.stage_completed[j])
            .map(|j| self.priors[j])
            .collect();
        let p_rem: f64 = rem_list.iter().sum();
        if p_rem <= 0.0 {
            return (cur_rem_eff, 0.0, None);
        }

        let cur_ratio = ((cur_el + cur_rem_eff) / cur_p).max(MIN_RATIO);
        let cur_rho =
            1.0 - (self.active_stalled_ticks as f64 / self.active_total_ticks.max(1) as f64);
        let w_cur_base = (cur_frac * cur_frac) / (cur_frac * cur_frac + CUR_WEIGHT_HALF);
        let w_cur = w_cur_base * (cur_rho * cur_rho).max(MIN_STALL_WEIGHT);

        if self.priors_are_seconds {
            let mut ys = self.completed_log_ratios.clone();
            let mut ws = self.completed_weights.clone();
            if self.completed_ratios.len() >= 2
                && self.completed_ratios[0] > SEC_WARMUP_RATIO * self.completed_ratios[1]
            {
                ws[0] = ws[0].min(SEC_WARMUP_WEIGHT);
            }
            if cur_frac > SEC_CUR_FRAC {
                ys.push(cur_ratio.ln());
                ws.push(w_cur);
            }

            let w_sum: f64 = ws.iter().sum();
            let scale = if w_sum <= 1e-6 {
                1.0
            } else {
                let y_bar: f64 = ws
                    .iter()
                    .zip(&ys)
                    .map(|(w, y)| w * y)
                    .sum::<f64>()
                    / w_sum;
                let w_sq: f64 = ws.iter().map(|w| w * w).sum();
                let n_eff = (w_sum * w_sum) / w_sq.max(1e-9);
                let (s_y2, sigma_bar2) = if n_eff >= 1.5 && ys.len() >= 2 {
                    let denom = (w_sum - w_sq / w_sum).max(0.5);
                    let sy2: f64 = ws
                        .iter()
                        .zip(&ys)
                        .map(|(w, y)| w * (y - y_bar).powi(2))
                        .sum::<f64>()
                        / denom;
                    (sy2, sy2 / w_sum)
                } else {
                    (
                        0.15,
                        SINGLE_SIGMA_BASE + SINGLE_SIGMA_LOG_MULT * y_bar.abs(),
                    )
                };

                let tau2 = (y_bar * y_bar - sigma_bar2).max(0.0);
                let mu_eb = if tau2 + sigma_bar2 > 1e-9 {
                    (tau2 / (tau2 + sigma_bar2)) * y_bar
                } else {
                    0.0
                };

                let mut delta_fw = 0.0;
                if rem_list.len() >= 2 && s_y2 > 1e-4 && n_eff >= 1.5 {
                    let h_rem: f64 =
                        rem_list.iter().map(|p| p * p).sum::<f64>() / (p_rem * p_rem);
                    let sig_cap = s_y2.min(FW_SIG_CAP);
                    delta_fw = FW_SCALE
                        * (0.5 * sig_cap - 0.5 * (1.0 + h_rem * (sig_cap.exp() - 1.0)).ln());
                }
                (mu_eb + delta_fw).exp()
            };

            return (cur_rem_eff, p_rem * scale, Some(scale));
        }

        // Relative weights mode (ML epochs / equal weights)
        if self.completed_ratios.is_empty() {
            return (cur_rem_eff, p_rem * cur_ratio, Some(cur_ratio));
        }

        let start_k = if self.completed_ratios.len() >= 2
            && self.completed_ratios[0] > WARMUP_RATIO * self.completed_ratios[1]
        {
            1
        } else {
            0
        };
        let eff_r = &self.completed_ratios[start_k..];
        let eff_y = &self.completed_log_ratios[start_k..];
        let eff_idx = &self.completed_indices[start_k..];

        let mut ema_r = eff_r[0];
        for &r in &eff_r[1..] {
            ema_r = (1.0 - EMA_ALPHA) * ema_r + EMA_ALPHA * r;
        }

        let base_r = if self.completed_ratios.len() == 1
            && cur_frac > WARMUP_LIVE_FRAC
            && self.completed_ratios[0] > WARMUP_RATIO * cur_ratio
        {
            let w_b = (cur_frac * WARMUP_LIVE_MULT).min(WARMUP_LIVE_CAP);
            (1.0 - w_b) * ema_r + w_b * cur_ratio
        } else if cur_frac > WEIGHT_CUR_FRAC {
            let w_b = WEIGHT_CUR_MULT * cur_frac;
            (1.0 - w_b) * ema_r + w_b * cur_ratio
        } else {
            ema_r
        };

        // Shrunken linear drift for thermal throttling in ML epochs
        let mut b_eff = 0.0;
        let n_eff_y = eff_y.len();
        if n_eff_y >= 3 {
            let n_f = n_eff_y as f64;
            let xm: f64 = eff_idx.iter().map(|&x| x as f64).sum::<f64>() / n_f;
            let ym: f64 = eff_y.iter().sum::<f64>() / n_f;
            let sxx: f64 = eff_idx.iter().map(|&x| (x as f64 - xm).powi(2)).sum();
            if sxx > 0.5 {
                let sxy: f64 = eff_idx
                    .iter()
                    .zip(eff_y)
                    .map(|(&x, &y)| (x as f64 - xm) * (y - ym))
                    .sum();
                let b_hat = sxy / sxx;
                let sse: f64 = eff_idx
                    .iter()
                    .zip(eff_y)
                    .map(|(&x, &y)| (y - (ym + b_hat * (x as f64 - xm))).powi(2))
                    .sum();
                let s2 = sse / (n_eff_y - 2).max(1) as f64;
                let se_b = (s2 / sxx).max(1e-8).sqrt();
                let t_stat = b_hat.abs() / se_b.max(1e-3);
                let shrink = (1.0 - DRIFT_SHRINK_C / (t_stat * t_stat).max(1e-6)).max(0.0);
                b_eff = (b_hat * shrink).clamp(DRIFT_MIN, DRIFT_MAX);
            }
        }

        let future_eta = if b_eff.abs() > 1e-4 {
            rem_list
                .iter()
                .enumerate()
                .map(|(i, &pr)| {
                    let step_i = (i + 1).min(10) as f64;
                    pr * base_r * (b_eff * step_i).exp()
                })
                .sum()
        } else {
            p_rem * base_r
        };

        (cur_rem_eff, future_eta, Some(base_r))
    }

    /// Update active stage progress using the internal monotonic clock.
    pub fn update(&mut self, completed: f64) -> Result<Option<f64>, SmartEtaError> {
        let t = self.now_secs();
        self.update_at(completed, t)
    }

    /// Update active stage progress at an explicit `timestamp` (seconds).
    pub fn update_at(
        &mut self,
        completed: f64,
        timestamp: f64,
    ) -> Result<Option<f64>, SmartEtaError> {
        if self.active_eta.is_none() || self.active_idx.is_none() {
            return Err(SmartEtaError::NoActiveStage);
        }
        let t = self.effective_time(timestamp)?;
        let dt = self.last_t.map_or(0.0, |lt| t - lt);
        self.last_t = Some(t);

        let (cur_rem, cur_frac, stalled) = {
            let active = self.active_eta.as_mut().ok_or(SmartEtaError::NoActiveStage)?;
            let rem = active.update_at(completed, t);
            (rem, active.progress(), active.is_stalled())
        };
        self.active_total_ticks += 1;
        if stalled {
            self.active_stalled_ticks += 1;
        }
        let Some(cur_rem) = cur_rem else {
            return Ok(self.disp_eta);
        };

        let cur_el = (t - self.active_start_t).max(0.0);
        let (cur_rem_eff, future_eta, next_scale) =
            self.compute_stage_and_future(cur_el, cur_frac, cur_rem);
        if let Some(scale) = next_scale {
            self.last_scale = scale;
        }
        let raw_eta = cur_rem_eff + future_eta;

        if self.smoothness > 0.0 && dt > 0.0 {
            if let Some(disp) = self.disp_eta {
                let expected = (disp - dt).max(0.0);
                let tau_disp = 1.0 + 6.0 * self.smoothness;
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

    /// Advance active stage progress by `delta` using the internal monotonic clock.
    pub fn advance(&mut self, delta: f64) -> Result<Option<f64>, SmartEtaError> {
        let t = self.now_secs();
        self.advance_at(delta, t)
    }

    /// Advance active stage progress by `delta` at an explicit `timestamp` (seconds).
    pub fn advance_at(
        &mut self,
        delta: f64,
        timestamp: f64,
    ) -> Result<Option<f64>, SmartEtaError> {
        let cur_completed = self
            .active_eta
            .as_ref()
            .ok_or(SmartEtaError::NoActiveStage)?
            .completed();
        self.update_at(cur_completed + delta, timestamp)
    }

    /// Side-effect-free pipeline ETA query using the internal monotonic clock.
    #[must_use]
    pub fn predict(&self) -> Option<f64> {
        let t = self.now_secs();
        self.predict_at(t)
    }

    /// Side-effect-free pipeline ETA query at an explicit `timestamp` (seconds).
    #[must_use]
    pub fn predict_at(&self, timestamp: f64) -> Option<f64> {
        if self.is_done() {
            return Some(0.0);
        }
        let active = match (&self.active_eta, self.active_idx) {
            (Some(a), Some(_)) => a,
            _ => return self.disp_eta,
        };
        let Ok(t) = self.effective_time(timestamp) else {
            return self.disp_eta;
        };
        let Some(cur_rem) = active.predict_at(t) else {
            return self.disp_eta;
        };
        let cur_el = (t - self.active_start_t).max(0.0);
        let cur_frac = active.progress();
        let (cur_rem_eff, future_eta, _) =
            self.compute_stage_and_future(cur_el, cur_frac, cur_rem);
        Some(cur_rem_eff + future_eta)
    }

    /// Format current total pipeline ETA using the standard smart-eta formatter.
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
    #[inline]
    pub fn stage_eta_seconds(&self) -> Option<f64> {
        self.active_eta.as_ref().and_then(SmartEta::eta_seconds)
    }

    #[must_use]
    #[inline]
    pub fn stage_index(&self) -> Option<usize> {
        self.active_idx
    }

    #[must_use]
    #[inline]
    pub fn stage_count(&self) -> usize {
        self.priors.len()
    }

    #[must_use]
    pub fn progress(&self) -> f64 {
        let total_w: f64 = self.priors.iter().sum();
        let mut done_w = 0.0;
        for j in 0..self.priors.len() {
            if self.stage_completed[j] {
                done_w += self.priors[j];
            } else if self.active_idx == Some(j) {
                if let Some(ref active) = self.active_eta {
                    done_w += self.priors[j] * active.progress();
                }
            }
        }
        (done_w / total_w).clamp(0.0, 1.0)
    }

    #[must_use]
    pub fn is_done(&self) -> bool {
        self.stage_completed.iter().all(|&c| c)
    }

    #[must_use]
    #[inline]
    pub fn is_paused(&self) -> bool {
        self.paused_at.is_some()
    }

    /// Recorded actual duration (seconds) of each completed stage, or `None` if unfinished.
    #[must_use]
    #[inline]
    pub fn stage_durations(&self) -> &[Option<f64>] {
        &self.stage_durations
    }
}

impl fmt::Display for StageEta {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "StageEta(stages={}, active={:?}, progress={:.1}%, eta={})",
            self.priors.len(),
            self.active_idx,
            self.progress() * 100.0,
            self.format_eta()
        )
    }
}
