/**
 * Multi-stage pipeline and ML-epoch ETA estimator (Consistency-Gated Empirical Bayes).
 *
 * Combines per-stage SmartETA (handling stalls, bursts, and speed drops inside
 * the active stage) with consistency-gated Empirical Bayes scaling for future stages:
 * - When priors are estimated seconds (`priorsAreSeconds: true`), scales future
 *   stages by the observed hardware speed factor when completed stages agree, and
 *   automatically shrinks back toward stage priors when stages have uncorrelated
 *   bottlenecks (e.g. fast network + slow disk).
 * - When priors are relative weights (`priorsAreSeconds: false`, e.g. ML epochs),
 *   detects slow stage-0 JIT/cache warmup (>1.5x slower than stage 1) and adapts
 *   via recency-weighted EMA.
 */

import { SmartETA, formatEta } from "./estimator.ts";

// Core tuned constants (shared across all 8 language ports)
const MIN_RATIO = 1e-4;
const CUR_STAGE_FRAC_SEC = 0.12;
const CUR_STAGE_WEIGHT_MULT = 1.15;
const MULTI_KAPPA_BASE = 0.12;
const MULTI_KAPPA_VAR_MULT = 3.5;
const SINGLE_KAPPA_BASE = 0.45;
const SINGLE_KAPPA_LOG_MULT = 0.35;
const WARMUP_RATIO = 1.5;
const EMA_ALPHA = 0.45;
const WARMUP_LIVE_FRAC = 0.25;
const WARMUP_LIVE_MULT = 1.2;
const WARMUP_LIVE_CAP = 0.85;
const WEIGHT_CUR_FRAC = 0.20;
const WEIGHT_CUR_MULT = 0.30;

function nowSeconds(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now() / 1000.0;
  }
  return Date.now() / 1000.0;
}

function validatePlainObject(value: unknown, name: string): void {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new TypeError(`${name} must be a plain object`);
  }
}

/** Configuration options for {@link StageETA}. */
export interface StageETAOptions {
  /** If true, `priors` represent estimated seconds per stage; otherwise relative weights. Defaults to `false`. */
  priorsAreSeconds?: boolean;
  /** Optional UI display smoothing in `[0.0, 1.0]`. Defaults to `0.0`. */
  smoothness?: number;
  /** Optional monotonic start timestamp in seconds. */
  startTime?: number;
}

/** Options for {@link StageETA.startStage}. */
export interface StartStageOptions {
  /** Optional initial completed work offset for the stage. Defaults to `0.0`. */
  initial?: number;
  /** Optional monotonic timestamp in seconds. */
  timestamp?: number;
}

/**
 * Zero-dependency ETA estimator for multi-stage pipelines and ML epochs.
 *
 * Example (pipeline with approximate stage seconds):
 * ```ts
 * const eta = new StageETA([20.0, 35.0, 15.0], { priorsAreSeconds: true });
 * eta.startStage(0, downloadBytes);
 * eta.update(bytesDone);
 * ```
 */
export class StageETA {
  private readonly _priors: number[];
  private readonly _m: number;
  private readonly _priorsAreSeconds: boolean;
  private readonly _smoothness: number;
  private _activeIdx = -1;
  private _activeEta: SmartETA | null = null;
  private _activeStartT = 0.0;
  private readonly _stageCompleted: boolean[];
  private readonly _stageDurations: (number | null)[];
  private readonly _completedRatios: number[] = [];
  private _dispEta: number | null = null;
  private _lastT: number | null;
  private _pausedAt: number | null = null;
  private _pausedTotal = 0.0;

  constructor(priors: readonly number[], options: StageETAOptions = {}) {
    validatePlainObject(options, "options");
    if (!Array.isArray(priors) || priors.length === 0) {
      throw new RangeError("priors must contain at least one stage");
    }
    const parsed: number[] = [];
    for (const p of priors) {
      if (!Number.isFinite(p) || p <= 0.0) {
        throw new RangeError(`each prior must be finite and > 0, got ${p}`);
      }
      parsed.push(p);
    }

    const sm = options.smoothness ?? 0.0;
    if (!Number.isFinite(sm) || sm < 0.0 || sm > 1.0) {
      throw new RangeError(`smoothness must be in [0.0, 1.0], got ${sm}`);
    }

    if (options.startTime !== undefined && !Number.isFinite(options.startTime)) {
      throw new RangeError(`startTime must be finite, got ${options.startTime}`);
    }

    this._priors = parsed;
    this._m = parsed.length;
    this._priorsAreSeconds = Boolean(options.priorsAreSeconds ?? false);
    this._smoothness = sm === 0.0 ? 0.0 : sm;
    this._stageCompleted = new Array<boolean>(this._m).fill(false);
    this._stageDurations = new Array<number | null>(this._m).fill(null);
    this._lastT = options.startTime === undefined ? null : options.startTime === 0.0 ? 0.0 : options.startTime;
  }

  private _effectiveTime(timestamp?: number): number {
    const rawT = timestamp === undefined ? nowSeconds() : timestamp;
    if (!Number.isFinite(rawT)) {
      throw new RangeError(`timestamp must be finite, got ${timestamp}`);
    }
    if (this._pausedAt !== null) {
      return this._pausedAt - this._pausedTotal;
    }
    return rawT - this._pausedTotal;
  }

  /** Pause the pipeline clock without inflating ETA. */
  public pause(timestamp?: number): void {
    if (this._pausedAt !== null) return;
    const rawT = timestamp === undefined ? nowSeconds() : timestamp;
    if (!Number.isFinite(rawT)) {
      throw new RangeError(`timestamp must be finite, got ${timestamp}`);
    }
    this._pausedAt = rawT;
  }

  /** Resume the pipeline clock after pause(). */
  public resume(timestamp?: number): void {
    if (this._pausedAt === null) return;
    const rawT = timestamp === undefined ? nowSeconds() : timestamp;
    if (!Number.isFinite(rawT)) {
      throw new RangeError(`timestamp must be finite, got ${timestamp}`);
    }
    if (rawT > this._pausedAt) {
      this._pausedTotal += rawT - this._pausedAt;
    }
    this._pausedAt = null;
  }

  /** Mark the currently active stage as complete and record its duration. */
  public finishStage(timestamp?: number): void {
    if (this._activeIdx < 0 || this._activeEta === null) {
      return;
    }
    const t = this._effectiveTime(timestamp);
    const dur = Math.max(t - this._activeStartT, 0.0);
    const idx = this._activeIdx;
    if (!this._stageCompleted[idx]) {
      this._stageCompleted[idx] = true;
      this._stageDurations[idx] = dur;
      if (dur > 0.0) {
        this._completedRatios.push(dur / this._priors[idx]!);
      }
    }
    this._activeEta = null;
    this._activeIdx = -1;
    this._lastT = t;
    if (this.isDone) {
      this._dispEta = 0.0;
    }
  }

  /** Start stage `index` with its work `total` (auto-finishes previous active stage). */
  public startStage(index: number, total: number, options: StartStageOptions = {}): void {
    validatePlainObject(options, "options");
    if (!Number.isInteger(index) || index < 0 || index >= this._m) {
      throw new RangeError(`stage index must be in [0, ${this._m - 1}], got ${index}`);
    }
    const t = this._effectiveTime(options.timestamp);
    if (this._activeIdx >= 0 && this._activeEta !== null) {
      this.finishStage(t + this._pausedTotal);
    }
    this._activeIdx = index;
    this._activeStartT = t;
    this._activeEta = new SmartETA(total, {
      smoothness: 0.0,
      initial: options.initial ?? 0.0,
      startTime: t,
    });
    this._lastT = t;
  }

  /** Dynamically update total work of the currently active stage. */
  public setStageTotal(total: number): void {
    if (this._activeEta === null) {
      throw new Error("no active stage; call startStage() first");
    }
    this._activeEta.setTotal(total);
  }

  private _computeFutureEta(curEl: number, curFrac: number, curRem: number): number {
    let remPriors = 0.0;
    for (let j = 0; j < this._m; j++) {
      if (j !== this._activeIdx && !this._stageCompleted[j]) {
        remPriors += this._priors[j]!;
      }
    }
    if (remPriors <= 0.0) {
      return 0.0;
    }

    const curP = this._priors[this._activeIdx]!;
    const curRatio = (curEl + curRem) / curP;

    if (this._priorsAreSeconds) {
      const logVals: number[] = [];
      const weights: number[] = [];
      for (const r of this._completedRatios) {
        logVals.push(Math.log(Math.max(r, MIN_RATIO)));
        weights.push(1.0);
      }
      if (curFrac > CUR_STAGE_FRAC_SEC) {
        logVals.push(Math.log(Math.max(curRatio, MIN_RATIO)));
        weights.push(Math.min(1.0, curFrac * CUR_STAGE_WEIGHT_MULT));
      }

      let scale: number;
      if (logVals.length === 0) {
        scale = 1.0;
      } else {
        let wTot = 0.0;
        let wLogSum = 0.0;
        for (let i = 0; i < logVals.length; i++) {
          const w = weights[i]!;
          wTot += w;
          wLogSum += w * logVals[i]!;
        }
        const logMean = wLogSum / wTot;
        let effKappa: number;
        if (logVals.length >= 2) {
          let wVarSum = 0.0;
          for (let i = 0; i < logVals.length; i++) {
            const diff = logVals[i]! - logMean;
            wVarSum += weights[i]! * diff * diff;
          }
          const variance = wVarSum / wTot;
          effKappa = MULTI_KAPPA_BASE + MULTI_KAPPA_VAR_MULT * variance;
        } else {
          effKappa = SINGLE_KAPPA_BASE + SINGLE_KAPPA_LOG_MULT * Math.abs(logMean);
        }
        scale = Math.exp((wTot * logMean) / (wTot + effKappa));
      }
      return remPriors * scale;
    }

    // Relative weights mode (no prior seconds, e.g. ML epochs)
    let scale: number;
    if (this._completedRatios.length === 0) {
      scale = curRatio;
    } else {
      let emaR = this._completedRatios[0]!;
      for (let j = 1; j < this._completedRatios.length; j++) {
        const r = this._completedRatios[j]!;
        if (j === 1 && this._completedRatios[0]! > WARMUP_RATIO * r) {
          emaR = r;
        } else {
          emaR = (1.0 - EMA_ALPHA) * emaR + EMA_ALPHA * r;
        }
      }

      if (
        this._completedRatios.length === 1 &&
        curFrac > WARMUP_LIVE_FRAC &&
        this._completedRatios[0]! > WARMUP_RATIO * curRatio
      ) {
        const wCur = Math.min(WARMUP_LIVE_CAP, curFrac * WARMUP_LIVE_MULT);
        scale = (1.0 - wCur) * emaR + wCur * curRatio;
      } else if (curFrac > WEIGHT_CUR_FRAC) {
        const wCur = WEIGHT_CUR_MULT * curFrac;
        scale = (1.0 - wCur) * emaR + wCur * curRatio;
      } else {
        scale = emaR;
      }
    }
    return remPriors * scale;
  }

  /** Update active stage progress and return total pipeline ETA in seconds. */
  public update(completed: number, timestamp?: number): number | null {
    if (this._activeEta === null || this._activeIdx < 0) {
      throw new Error("no active stage; call startStage() first");
    }
    const t = this._effectiveTime(timestamp);
    const dt = this._lastT !== null ? t - this._lastT : 0.0;
    this._lastT = t;

    const curRem = this._activeEta.update(completed, t);
    if (curRem === null) {
      return this._dispEta;
    }

    const curEl = Math.max(t - this._activeStartT, 0.0);
    const curFrac = this._activeEta.progress;
    const futureEta = this._computeFutureEta(curEl, curFrac, curRem);
    const rawEta = curRem + futureEta;

    if (this._smoothness > 0.0 && this._dispEta !== null && dt > 0.0) {
      const expected = Math.max(this._dispEta - dt, 0.0);
      const tauDisp = 1.0 + 6.0 * this._smoothness;
      const aDisp = 1.0 - Math.exp(-dt / tauDisp);
      this._dispEta = expected + aDisp * (rawEta - expected);
    } else {
      this._dispEta = rawEta;
    }

    return this._dispEta;
  }

  /** Advance active stage progress by delta and return total pipeline ETA. */
  public advance(delta: number, timestamp?: number): number | null {
    if (this._activeEta === null) {
      throw new Error("no active stage; call startStage() first");
    }
    return this.update(this._activeEta.completed + delta, timestamp);
  }

  /** Side-effect-free pipeline ETA query for high-frequency UI render loops. */
  public predict(timestamp?: number): number | null {
    if (this.isDone) {
      return 0.0;
    }
    if (this._activeEta === null || this._activeIdx < 0) {
      return this._dispEta;
    }
    const t = this._effectiveTime(timestamp);
    const curRem = this._activeEta.predict(t);
    if (curRem === null) {
      return this._dispEta;
    }
    const curEl = Math.max(t - this._activeStartT, 0.0);
    const curFrac = this._activeEta.progress;
    return curRem + this._computeFutureEta(curEl, curFrac, curRem);
  }

  /** Format current total pipeline ETA using the standard smart-eta formatter. */
  public formatEta(): string {
    return formatEta(this._dispEta);
  }

  public get etaSeconds(): number | null {
    return this._dispEta;
  }

  public get stageEtaSeconds(): number | null {
    return this._activeEta !== null ? this._activeEta.etaSeconds : null;
  }

  public get stageIndex(): number {
    return this._activeIdx;
  }

  public get stageCount(): number {
    return this._m;
  }

  public get progress(): number {
    let totalW = 0.0;
    let doneW = 0.0;
    for (let j = 0; j < this._m; j++) {
      const p = this._priors[j]!;
      totalW += p;
      if (this._stageCompleted[j]) {
        doneW += p;
      } else if (j === this._activeIdx && this._activeEta !== null) {
        doneW += p * this._activeEta.progress;
      }
    }
    const frac = doneW / totalW;
    return frac <= 0.0 ? 0.0 : frac >= 1.0 ? 1.0 : frac;
  }

  public get isDone(): boolean {
    for (let j = 0; j < this._m; j++) {
      if (!this._stageCompleted[j]) {
        return false;
      }
    }
    return true;
  }

  public get isPaused(): boolean {
    return this._pausedAt !== null;
  }

  /** Recorded actual duration (seconds) of each completed stage, or null if unfinished. */
  public get stageDurations(): readonly (number | null)[] {
    return this._stageDurations.slice();
  }
}
