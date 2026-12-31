//! Multi-stage pipeline and ML-epoch ETA estimator (Consistency-Gated Empirical Bayes).
//!
//! Combines per-stage [`SmartEta`] (handling stalls, bursts, and speed drops
//! inside the active stage) with consistency-gated Empirical Bayes scaling for
//! future stages:
//! - When priors are estimated seconds (`priors_are_seconds = true`), scales
//!   future stages by the observed hardware speed factor when completed stages
//!   agree, and shrinks back toward stage priors when stages have uncorrelated
//!   bottlenecks.
//! - When priors are relative weights (`priors_are_seconds = false`, e.g. ML
//!   epochs), detects slow stage-0 warmup (>1.5x slower than stage 1) and
//!   adapts via recency-weighted EMA.

use std::fmt;
use std::time::Instant;

use crate::{format_eta, SmartEta, SmartEtaError, SmartEtaOptions};

// Core tuned constants (shared across all language ports)
const MIN_RATIO: f64 = 1e-4;
const CUR_STAGE_FRAC_SEC: f64 = 0.12;
const CUR_STAGE_WEIGHT_MULT: f64 = 1.15;
const MULTI_KAPPA_BASE: f64 = 0.12;
const MULTI_KAPPA_VAR_MULT: f64 = 3.5;
const SINGLE_KAPPA_BASE: f64 = 0.45;
const SINGLE_KAPPA_LOG_MULT: f64 = 0.35;
const WARMUP_RATIO: f64 = 1.5;
const EMA_ALPHA: f64 = 0.45;
const WARMUP_LIVE_FRAC: f64 = 0.25;
const WARMUP_LIVE_MULT: f64 = 1.2;
const WARMUP_LIVE_CAP: f64 = 0.85;
const WEIGHT_CUR_FRAC: f64 = 0.20;
const WEIGHT_CUR_MULT: f64 = 0.30;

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
    stage_completed: Vec<bool>,
    stage_durations: Vec<Option<f64>>,
    completed_ratios: Vec<f64>,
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
            stage_completed: vec![false; m],
            stage_durations: vec![None; m],
            completed_ratios: Vec::new(),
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
                self.completed_ratios.push(dur / self.priors[idx]);
            }
        }
        self.active_eta = None;
        self.active_idx = None;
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

    fn compute_future_eta(&self, cur_el: f64, cur_frac: f64, cur_rem: f64) -> f64 {
        let Some(active_idx) = self.active_idx else {
            return 0.0;
        };
        let rem_priors: f64 = (0..self.priors.len())
            .filter(|&j| j != active_idx && !self.stage_completed[j])
            .map(|j| self.priors[j])
            .sum();
        if rem_priors <= 0.0 {
            return 0.0;
        }

        let cur_p = self.priors[active_idx];
        let cur_ratio = (cur_el + cur_rem) / cur_p;

        if self.priors_are_seconds {
            let mut log_vals: Vec<f64> = self
                .completed_ratios
                .iter()
                .map(|&r| r.max(MIN_RATIO).ln())
                .collect();
            let mut weights = vec![1.0; self.completed_ratios.len()];
            if cur_frac > CUR_STAGE_FRAC_SEC {
                log_vals.push(cur_ratio.max(MIN_RATIO).ln());
                weights.push((cur_frac * CUR_STAGE_WEIGHT_MULT).min(1.0));
            }

            let scale = if log_vals.is_empty() {
                1.0
            } else {
                let w_tot: f64 = weights.iter().sum();
                let log_mean: f64 = weights
                    .iter()
                    .zip(&log_vals)
                    .map(|(w, lv)| w * lv)
                    .sum::<f64>()
                    / w_tot;
                let eff_kappa = if log_vals.len() >= 2 {
                    let var: f64 = weights
                        .iter()
                        .zip(&log_vals)
                        .map(|(w, lv)| w * (lv - log_mean).powi(2))
                        .sum::<f64>()
                        / w_tot;
                    MULTI_KAPPA_BASE + MULTI_KAPPA_VAR_MULT * var
                } else {
                    SINGLE_KAPPA_BASE + SINGLE_KAPPA_LOG_MULT * log_mean.abs()
                };
                ((w_tot * log_mean) / (w_tot + eff_kappa)).exp()
            };
            return rem_priors * scale;
        }

        // Relative weights mode (no prior seconds, e.g. ML epochs)
        let scale = if self.completed_ratios.is_empty() {
            cur_ratio
        } else {
            let mut ema_r = self.completed_ratios[0];
            for j in 1..self.completed_ratios.len() {
                let r = self.completed_ratios[j];
                if j == 1 && self.completed_ratios[0] > WARMUP_RATIO * r {
                    ema_r = r;
                } else {
                    ema_r = (1.0 - EMA_ALPHA) * ema_r + EMA_ALPHA * r;
                }
            }

            if self.completed_ratios.len() == 1
                && cur_frac > WARMUP_LIVE_FRAC
                && self.completed_ratios[0] > WARMUP_RATIO * cur_ratio
            {
                let w_cur = (cur_frac * WARMUP_LIVE_MULT).min(WARMUP_LIVE_CAP);
                (1.0 - w_cur) * ema_r + w_cur * cur_ratio
            } else if cur_frac > WEIGHT_CUR_FRAC {
                let w_cur = WEIGHT_CUR_MULT * cur_frac;
                (1.0 - w_cur) * ema_r + w_cur * cur_ratio
            } else {
                ema_r
            }
        };
        rem_priors * scale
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

        let (cur_rem, cur_frac) = {
            let active = self.active_eta.as_mut().ok_or(SmartEtaError::NoActiveStage)?;
            let rem = active.update_at(completed, t);
            (rem, active.progress())
        };
        let Some(cur_rem) = cur_rem else {
            return Ok(self.disp_eta);
        };

        let cur_el = (t - self.active_start_t).max(0.0);
        let future_eta = self.compute_future_eta(cur_el, cur_frac, cur_rem);
        let raw_eta = cur_rem + future_eta;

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
        let active = self.active_eta.as_ref()?;
        self.active_idx?;
        let Ok(t) = self.effective_time(timestamp) else {
            return self.disp_eta;
        };
        let Some(cur_rem) = active.predict_at(t) else {
            return self.disp_eta;
        };
        let cur_el = (t - self.active_start_t).max(0.0);
        let cur_frac = active.progress();
        Some(cur_rem + self.compute_future_eta(cur_el, cur_frac, cur_rem))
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
