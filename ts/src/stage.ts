/**
 * Multi-stage pipeline and ML-epoch ETA estimator (Pure James-Stein + Fenton-Wilkinson).
 *
 * Combines per-stage SmartETA (handling stalls, bursts, and speed drops inside
 * the active stage) with:
 * - When priors are estimated seconds (`priorsAreSeconds: true`): Pure James-Stein
 *   SNR Empirical Bayes shrinkage + Fenton-Wilkinson multi-stage sum correction +
 *   stall-discounted stage reliability weights + smooth cold-start boundary prior.
 * - When priors are relative weights (`priorsAreSeconds: false`, e.g. ML epochs):
 *   stage-0 JIT/cache warmup detection (>1.5x slower than stage 1), recency-weighted
 *   EMA, and shrunken linear drift tracking for thermal throttling.
 */

import { SmartETA, formatEta } from "./estimator.ts";

// Core tuned constants (shared across all 8 language ports)
const MIN_RATIO = 1e-4;
const COLD_PRIOR_FRAC = 0.20;
const COLD_PRIOR_TAU = 0.05;
const CUR_WEIGHT_HALF = 0.08;
const MIN_STALL_WEIGHT = 0.25;
const SEC_CUR_FRAC = 0.06;
const SEC_WARMUP_RATIO = 1.6;
const SEC_WARMUP_WEIGHT = 0.20;
const SINGLE_SIGMA_BASE = 0.50;
const SINGLE_SIGMA_LOG_MULT = 0.40;
const FW_SCALE = 0.40;
const FW_SIG_CAP = 0.60;
const WARMUP_RATIO = 1.5;
const EMA_ALPHA = 0.45;
const WARMUP_LIVE_FRAC = 0.25;
const WARMUP_LIVE_MULT = 1.2;
const WARMUP_LIVE_CAP = 0.85;
const WEIGHT_CUR_FRAC = 0.20;
const WEIGHT_CUR_MULT = 0.30;
const DRIFT_SHRINK_C = 2.5;
const DRIFT_MIN = -0.04;
const DRIFT_MAX = 0.05;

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
  private _activeStalledTicks = 0;
  private _activeTotalTicks = 0;
  private readonly _stageCompleted: boolean[];
  private readonly _stageDurations: (number | null)[];
  private readonly _completedRatios: number[] = [];
  private readonly _completedLogRatios: number[] = [];
  private readonly _completedWeights: number[] = [];
  private readonly _completedIndices: number[] = [];
  private _lastScale = 1.0;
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
        const rDone = dur / this._priors[idx]!;
        const rho = 1.0 - this._activeStalledTicks / Math.max(this._activeTotalTicks, 1);
        this._completedRatios.push(rDone);
        this._completedLogRatios.push(Math.log(Math.max(rDone, MIN_RATIO)));
        this._completedWeights.push(Math.max(MIN_STALL_WEIGHT, rho * rho));
        this._completedIndices.push(idx);
      }
    }
    this._activeEta = null;
    this._activeIdx = -1;
    this._activeStalledTicks = 0;
    this._activeTotalTicks = 0;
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
    this._activeStalledTicks = 0;
    this._activeTotalTicks = 0;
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

  private _computeStageAndFuture(
    curEl: number,
    curFrac: number,
    curRem: number,
    mutateScale: boolean,
  ): [number, number] {
    const curP = this._priors[this._activeIdx]!;

    // Cold-start prior ONLY when priorsAreSeconds is true
    let curRemEff: number;
    if (this._priorsAreSeconds && curFrac < COLD_PRIOR_FRAC) {
      const priorCurRem = Math.max(curP * this._lastScale - curEl, 0.0);
      const lamCold = Math.exp(-curFrac / COLD_PRIOR_TAU);
      curRemEff = (1.0 - lamCold) * curRem + lamCold * priorCurRem;
    } else {
      curRemEff = curRem;
    }

    const remList: number[] = [];
    let pRem = 0.0;
    for (let j = 0; j < this._m; j++) {
      if (j !== this._activeIdx && !this._stageCompleted[j]) {
        const p = this._priors[j]!;
        remList.push(p);
        pRem += p;
      }
    }
    if (pRem <= 0.0) {
      return [curRemEff, 0.0];
    }

    const curRatio = Math.max((curEl + curRemEff) / curP, MIN_RATIO);
    const curRho = 1.0 - this._activeStalledTicks / Math.max(this._activeTotalTicks, 1);
    const wCurBase = (curFrac * curFrac) / (curFrac * curFrac + CUR_WEIGHT_HALF);
    const wCur = wCurBase * Math.max(MIN_STALL_WEIGHT, curRho * curRho);

    if (this._priorsAreSeconds) {
      const ys = this._completedLogRatios.slice();
      const ws = this._completedWeights.slice();
      if (
        this._completedRatios.length >= 2 &&
        this._completedRatios[0]! > SEC_WARMUP_RATIO * this._completedRatios[1]!
      ) {
        ws[0] = Math.min(ws[0]!, SEC_WARMUP_WEIGHT);
      }
      if (curFrac > SEC_CUR_FRAC) {
        ys.push(Math.log(curRatio));
        ws.push(wCur);
      }

      let wSum = 0.0;
      for (let i = 0; i < ws.length; i++) {
        wSum += ws[i]!;
      }

      let scale: number;
      if (wSum <= 1e-6) {
        scale = 1.0;
      } else {
        let wySum = 0.0;
        let wSq = 0.0;
        for (let i = 0; i < ys.length; i++) {
          const w = ws[i]!;
          wySum += w * ys[i]!;
          wSq += w * w;
        }
        const yBar = wySum / wSum;
        const nEff = (wSum * wSum) / Math.max(wSq, 1e-9);
        let sY2: number;
        let sigmaBar2: number;
        if (nEff >= 1.5 && ys.length >= 2) {
          const denom = Math.max(wSum - wSq / wSum, 0.5);
          let wVarSum = 0.0;
          for (let i = 0; i < ys.length; i++) {
            const diff = ys[i]! - yBar;
            wVarSum += ws[i]! * diff * diff;
          }
          sY2 = wVarSum / denom;
          sigmaBar2 = sY2 / wSum;
        } else {
          sY2 = 0.15;
          sigmaBar2 = SINGLE_SIGMA_BASE + SINGLE_SIGMA_LOG_MULT * Math.abs(yBar);
        }

        const tau2 = Math.max(0.0, yBar * yBar - sigmaBar2);
        const muEb = tau2 + sigmaBar2 > 1e-9 ? (tau2 / (tau2 + sigmaBar2)) * yBar : 0.0;

        let deltaFw = 0.0;
        if (remList.length >= 2 && sY2 > 1e-4 && nEff >= 1.5) {
          let pSqSum = 0.0;
          for (let i = 0; i < remList.length; i++) {
            const p = remList[i]!;
            pSqSum += p * p;
          }
          const hRem = pSqSum / (pRem * pRem);
          const sigCap = Math.min(sY2, FW_SIG_CAP);
          deltaFw = FW_SCALE * (0.5 * sigCap - 0.5 * Math.log(1.0 + hRem * (Math.exp(sigCap) - 1.0)));
        }
        scale = Math.exp(muEb + deltaFw);
      }

      if (mutateScale) {
        this._lastScale = scale;
      }
      return [curRemEff, pRem * scale];
    }

    // Relative weights mode (ML epochs / equal weights)
    if (this._completedRatios.length === 0) {
      if (mutateScale) {
        this._lastScale = curRatio;
      }
      return [curRemEff, pRem * curRatio];
    }

    const startK =
      this._completedRatios.length >= 2 &&
      this._completedRatios[0]! > WARMUP_RATIO * this._completedRatios[1]!
        ? 1
        : 0;
    const effR = this._completedRatios.slice(startK);
    const effY = this._completedLogRatios.slice(startK);
    const effIdx = this._completedIndices.slice(startK);

    let emaR = effR[0]!;
    for (let i = 1; i < effR.length; i++) {
      emaR = (1.0 - EMA_ALPHA) * emaR + EMA_ALPHA * effR[i]!;
    }

    let baseR: number;
    if (
      this._completedRatios.length === 1 &&
      curFrac > WARMUP_LIVE_FRAC &&
      this._completedRatios[0]! > WARMUP_RATIO * curRatio
    ) {
      const wB = Math.min(WARMUP_LIVE_CAP, curFrac * WARMUP_LIVE_MULT);
      baseR = (1.0 - wB) * emaR + wB * curRatio;
    } else if (curFrac > WEIGHT_CUR_FRAC) {
      const wB = WEIGHT_CUR_MULT * curFrac;
      baseR = (1.0 - wB) * emaR + wB * curRatio;
    } else {
      baseR = emaR;
    }

    // Shrunken linear drift for thermal throttling in ML epochs
    let bEff = 0.0;
    const nEffY = effY.length;
    if (nEffY >= 3) {
      let xSum = 0.0;
      let ySum = 0.0;
      for (let i = 0; i < nEffY; i++) {
        xSum += effIdx[i]!;
        ySum += effY[i]!;
      }
      const xm = xSum / nEffY;
      const ym = ySum / nEffY;
      let sxx = 0.0;
      for (let i = 0; i < nEffY; i++) {
        const dx = effIdx[i]! - xm;
        sxx += dx * dx;
      }
      if (sxx > 0.5) {
        let sxy = 0.0;
        for (let i = 0; i < nEffY; i++) {
          sxy += (effIdx[i]! - xm) * (effY[i]! - ym);
        }
        const bHat = sxy / sxx;
        let sse = 0.0;
        for (let i = 0; i < nEffY; i++) {
          const resid = effY[i]! - (ym + bHat * (effIdx[i]! - xm));
          sse += resid * resid;
        }
        const s2 = sse / Math.max(nEffY - 2, 1);
        const seB = Math.sqrt(Math.max(s2 / sxx, 1e-8));
        const tStat = Math.abs(bHat) / Math.max(seB, 1e-3);
        const shrink = Math.max(0.0, 1.0 - DRIFT_SHRINK_C / Math.max(tStat * tStat, 1e-6));
        bEff = Math.max(DRIFT_MIN, Math.min(DRIFT_MAX, bHat * shrink));
      }
    }

    if (mutateScale) {
      this._lastScale = baseR;
    }

    let futureEta: number;
    if (Math.abs(bEff) > 1e-4) {
      futureEta = 0.0;
      for (let i = 0; i < remList.length; i++) {
        const stepI = i + 1;
        futureEta += remList[i]! * baseR * Math.exp(bEff * Math.min(stepI, 10));
      }
    } else {
      futureEta = pRem * baseR;
    }
    return [curRemEff, futureEta];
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
    this._activeTotalTicks += 1;
    if (this._activeEta.isStalled) {
      this._activeStalledTicks += 1;
    }
    if (curRem === null) {
      return this._dispEta;
    }

    const curEl = Math.max(t - this._activeStartT, 0.0);
    const curFrac = this._activeEta.progress;
    const [curRemEff, futureEta] = this._computeStageAndFuture(curEl, curFrac, curRem, true);
    const rawEta = curRemEff + futureEta;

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
    const [curRemEff, futureEta] = this._computeStageAndFuture(curEl, curFrac, curRem, false);
    return curRemEff + futureEta;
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
