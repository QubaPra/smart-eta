/**
 * Multi-factor O(K) online ETA estimator for multi-dimensional progress.
 *
 * Designed for transfers and workloads driven by K simultaneous cost factors,
 * such as [bytes, files] (file copies, backups, archives) or [textBytes,
 * binaryBytes, mediaBytes] (compression), where 1D byte-only estimators fail
 * when the workload mix changes mid-flight.
 *
 * Algorithm (v1.3.0): 2-Streak Student-t Log-Space EKF (Diagonal O(K), zero
 * matrices, zero linear solvers). Parameterizes factor costs as alpha_j = exp(theta_j)
 * so costs stay strictly positive without NNLS, uses exact Student-t redescending
 * weights to suppress single-tick outliers (e.g. antivirus locks), and opens
 * process noise via a 2-streak CUSUM gate on sustained speed shifts (e.g. USB
 * RAM-cache cliffs or thermal throttling).
 */

import { formatEta } from "./estimator.ts";

// Core tuned constants (shared across all 8 language ports)
const R0 = 0.04;
const NU = 3.0;
const Q_BASE = 0.0012;
const Q_SHIFT = 0.30;
const V_INIT = 1.8;
const V_MIN = 0.008;
const V_MAX = 4.0;
const EPS_MIX = 0.06;
const CUSUM_CLIP = 0.70;
const CUSUM_THRESH = 0.20;
const CUSUM_DRIFT = 0.18;
const CUSUM_DECAY = 0.35;
const CUSUM_DEADZONE = 0.72;
const CUSUM_SCALE = 1.15;
const CUSUM_CAP = 4.0;
const STEP_CLIP = 1.2;
const MIN_ALPHA = 1e-6;
const MAX_ALPHA = 1e8;
const LO_THETA = Math.log(MIN_ALPHA);
const HI_THETA = Math.log(MAX_ALPHA);
const DUTY_TAU = 40.0;
const MIN_DUTY = 0.25;
const STALL_THRESHOLD = 2.0;
const LOMAX_ALPHA = 2.5;
const LOMAX_DENOM = 2.5;

function nowSeconds(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now() / 1000.0;
  }
  return Date.now() / 1000.0;
}

function validateFinitePos(val: number, name: string): number {
  if (!Number.isFinite(val) || val <= 0.0) {
    throw new RangeError(`${name} must be finite and > 0, got ${val}`);
  }
  return val;
}

function validateFiniteNonNeg(val: number, name: string): number {
  if (!Number.isFinite(val) || val < 0.0) {
    throw new RangeError(`${name} must be finite and >= 0, got ${val}`);
  }
  return val === 0.0 ? 0.0 : val;
}

function validatePlainObject(value: unknown, name: string): void {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new TypeError(`${name} must be a plain object`);
  }
}

/** Configuration options for {@link MultiFactorETA}. */
export interface MultiFactorETAOptions {
  /** Optional UI display smoothing in `[0.0, 1.0]`. Defaults to `0.0`. */
  smoothness?: number;
  /** Optional initial completed amounts per dimension (length must match `totals`). */
  initial?: readonly number[];
  /** Optional monotonic start timestamp in seconds. Defaults to `performance.now() / 1000`. */
  startTime?: number;
}

/** Options for {@link MultiFactorETA.reset}. */
export interface MultiFactorResetOptions {
  /** Optional initial completed amounts per dimension. */
  initial?: readonly number[];
  /** Optional monotonic start timestamp in seconds. */
  startTime?: number;
}

/**
 * Zero-dependency O(K) online ETA estimator for K simultaneous cost factors.
 *
 * Example:
 * ```ts
 * const eta = new MultiFactorETA([totalBytes, totalFiles]);
 * eta.update([bytesDone, filesDone]);
 * console.log(eta.formatEta());
 * ```
 */
export class MultiFactorETA {
  private _totals: number[];
  private _k: number;
  private readonly _smoothness: number;
  private _startTime = 0.0;
  private _lastT = 0.0;
  private _completed: number[] = [];
  private _prevU: number[] = [];
  private _theta: number[] = [];
  private _vDiag: number[] = [];
  private _initialized = false;
  private _activeTime = 0.0;
  private _stallTime = 0.0;
  private _dutyEma = 1.0;
  private _cusumPos = 0.0;
  private _cusumNeg = 0.0;
  private _dispEta: number | null = null;
  private _rawEta: number | null = null;
  private _isDone = false;
  private _isStalled = false;
  private _pausedAt: number | null = null;
  private _pausedTotal = 0.0;

  constructor(totals: readonly number[], options: MultiFactorETAOptions = {}) {
    validatePlainObject(options, "options");
    if (!Array.isArray(totals) || totals.length === 0) {
      throw new RangeError("totals must contain at least one dimension");
    }
    this._totals = totals.map((t) => validateFinitePos(t, "total"));
    this._k = this._totals.length;

    const sm = options.smoothness ?? 0.0;
    if (!Number.isFinite(sm) || sm < 0.0 || sm > 1.0) {
      throw new RangeError(`smoothness must be in [0.0, 1.0], got ${sm}`);
    }
    this._smoothness = sm === 0.0 ? 0.0 : sm;

    let initVals: number[];
    if (options.initial !== undefined) {
      if (options.initial.length !== this._k) {
        throw new RangeError(
          `initial length (${options.initial.length}) must match totals length (${this._k})`,
        );
      }
      initVals = options.initial.map((v) => validateFiniteNonNeg(v, "initial"));
    } else {
      initVals = new Array<number>(this._k).fill(0.0);
    }

    const now = options.startTime === undefined ? nowSeconds() : options.startTime;
    if (!Number.isFinite(now)) {
      throw new RangeError(`startTime must be finite, got ${options.startTime}`);
    }

    this._initState(initVals, now === 0.0 ? 0.0 : now);
  }

  private _initState(initVals: number[], now: number): void {
    this._startTime = now;
    this._lastT = now;
    this._completed = new Array<number>(this._k);
    this._prevU = new Array<number>(this._k);
    let allDone = true;
    for (let j = 0; j < this._k; j++) {
      const tot = this._totals[j]!;
      const comp = Math.min(initVals[j]!, tot);
      this._completed[j] = comp;
      this._prevU[j] = comp / tot;
      if (comp < tot) {
        allDone = false;
      }
    }
    this._theta = new Array<number>(this._k).fill(Math.log(10.0));
    this._vDiag = new Array<number>(this._k).fill(V_INIT);
    this._initialized = false;
    this._activeTime = 0.0;
    this._stallTime = 0.0;
    this._dutyEma = 1.0;
    this._cusumPos = 0.0;
    this._cusumNeg = 0.0;
    this._dispEta = allDone ? 0.0 : null;
    this._rawEta = allDone ? 0.0 : null;
    this._isDone = allDone;
    this._isStalled = false;
    this._pausedAt = null;
    this._pausedTotal = 0.0;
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

  /** Pause the estimator clock without inflating ETA. */
  public pause(timestamp?: number): void {
    if (this._pausedAt !== null) return;
    const rawT = timestamp === undefined ? nowSeconds() : timestamp;
    if (!Number.isFinite(rawT)) {
      throw new RangeError(`timestamp must be finite, got ${timestamp}`);
    }
    this._pausedAt = rawT;
  }

  /** Resume the estimator clock after pause(). */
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

  /** Update per-dimension totals dynamically mid-flight. */
  public setTotals(totals: readonly number[]): void {
    if (totals.length !== this._k) {
      throw new RangeError(
        `totals length (${totals.length}) must match dimension count (${this._k})`,
      );
    }
    const newTotals = totals.map((t) => validateFinitePos(t, "total"));
    let allDone = true;
    for (let j = 0; j < this._k; j++) {
      const oldTot = this._totals[j]!;
      const newTot = newTotals[j]!;
      const scaleRatio = newTot / oldTot;
      this._theta[j] = Math.min(Math.max(this._theta[j]! + Math.log(scaleRatio), LO_THETA), HI_THETA);
      this._totals[j] = newTot;
      this._prevU[j] = Math.min(this._completed[j]! / newTot, 1.0);
      if (this._completed[j]! < newTot) {
        allDone = false;
      }
    }
    this._isDone = allDone;
    if (this._isDone) {
      this._rawEta = 0.0;
      this._dispEta = 0.0;
    }
  }

  /** Reset estimator state for a fresh run. */
  public reset(totals?: readonly number[], options: MultiFactorResetOptions = {}): void {
    validatePlainObject(options, "options");
    if (totals !== undefined) {
      if (!Array.isArray(totals) || totals.length === 0) {
        throw new RangeError("totals must contain at least one dimension");
      }
      this._totals = totals.map((t) => validateFinitePos(t, "total"));
      this._k = this._totals.length;
    }
    let initVals: number[];
    if (options.initial !== undefined) {
      if (options.initial.length !== this._k) {
        throw new RangeError(
          `initial length (${options.initial.length}) must match totals length (${this._k})`,
        );
      }
      initVals = options.initial.map((v) => validateFiniteNonNeg(v, "initial"));
    } else {
      initVals = new Array<number>(this._k).fill(0.0);
    }
    const now = options.startTime === undefined ? nowSeconds() : options.startTime;
    if (!Number.isFinite(now)) {
      throw new RangeError(`startTime must be finite, got ${options.startTime}`);
    }
    this._initState(initVals, now === 0.0 ? 0.0 : now);
  }

  /** Update with cumulative completed amounts for each dimension and return ETA in seconds. */
  public update(completed: readonly number[], timestamp?: number): number | null {
    if (completed.length !== this._k) {
      throw new RangeError(
        `completed length (${completed.length}) must match dimension count (${this._k})`,
      );
    }
    const vals = completed.map((v) => validateFiniteNonNeg(v, "completed"));
    const t = this._effectiveTime(timestamp);

    const u = new Array<number>(this._k);
    let allDone = true;
    for (let j = 0; j < this._k; j++) {
      const tot = this._totals[j]!;
      const v = vals[j]!;
      if (v > this._completed[j]!) {
        this._completed[j] = Math.min(v, tot);
      }
      const comp = this._completed[j]!;
      u[j] = Math.min(comp / tot, 1.0);
      if (comp < tot) {
        allDone = false;
      }
    }

    if (allDone) {
      this._prevU = u;
      this._lastT = Math.max(this._lastT, t);
      this._isDone = true;
      this._isStalled = false;
      this._rawEta = 0.0;
      this._dispEta = 0.0;
      return 0.0;
    }

    const dt = t - this._lastT;
    if (dt <= 0.0) {
      this._prevU = u;
      return this._dispEta;
    }

    const du = new Array<number>(this._k);
    let duSum = 0.0;
    for (let j = 0; j < this._k; j++) {
      const d = Math.max(u[j]! - this._prevU[j]!, 0.0);
      du[j] = d;
      duSum += d;
    }
    this._lastT = t;
    this._prevU = u;

    const aDuty = 1.0 - Math.exp(-dt / DUTY_TAU);
    if (duSum <= 1e-12) {
      this._stallTime += dt;
      this._dutyEma = (1.0 - aDuty) * this._dutyEma;
      this._isStalled = this._stallTime >= STALL_THRESHOLD;
    } else {
      this._activeTime += dt;
      this._stallTime = 0.0;
      this._dutyEma = (1.0 - aDuty) * this._dutyEma + aDuty;
      this._isStalled = false;

      if (!this._initialized) {
        const initA = Math.min(Math.max(dt / duSum, MIN_ALPHA), MAX_ALPHA);
        this._theta.fill(Math.log(initA));
        this._initialized = true;
      }

      const alphas = new Array<number>(this._k);
      let predDtRaw = 0.0;
      for (let j = 0; j < this._k; j++) {
        const aj = Math.exp(this._theta[j]!);
        alphas[j] = aj;
        predDtRaw += aj * du[j]!;
      }
      const predDt = Math.max(predDtRaw, 1e-9);
      const eT = Math.log(dt / predDt);

      // 2-Streak CUSUM gate: single outlier stays below deadzone -> shift = 0.0
      const cLr = Math.max(-CUSUM_CLIP, Math.min(CUSUM_CLIP, eT));
      if (cLr > CUSUM_THRESH) {
        this._cusumPos = Math.min(CUSUM_CAP, this._cusumPos + cLr - CUSUM_DRIFT);
        this._cusumNeg *= CUSUM_DECAY;
      } else if (cLr < -CUSUM_THRESH) {
        this._cusumNeg = Math.min(CUSUM_CAP, this._cusumNeg - cLr - CUSUM_DRIFT);
        this._cusumPos *= CUSUM_DECAY;
      } else {
        this._cusumPos *= CUSUM_DECAY;
        this._cusumNeg *= CUSUM_DECAY;
      }

      const peakC = Math.max(this._cusumPos, this._cusumNeg);
      const shift = Math.min(1.0, Math.max(0.0, (peakC - CUSUM_DEADZONE) / CUSUM_SCALE));

      const h = new Array<number>(this._k);
      const qVec = new Array<number>(this._k);
      let hq = 0.0;
      for (let j = 0; j < this._k; j++) {
        const duj = du[j]!;
        const hj = (1.0 - EPS_MIX) * ((alphas[j]! * duj) / predDt) + EPS_MIX * (duj / duSum);
        h[j] = hj;
        const vj = Math.min(V_MAX, this._vDiag[j]! + Q_BASE * hj + Q_SHIFT * shift);
        this._vDiag[j] = vj;
        const qj = vj * hj;
        qVec[j] = qj;
        hq += hj * qj;
      }

      const s0 = hq + R0;
      const wRob = Math.pow((NU + 1.0) / (NU + (eT * eT) / Math.max(s0, 1e-9)), 1.0 - shift);
      const rEff = R0 / Math.max(wRob, 0.015);

      const sTot = hq + rEff;
      if (sTot > 1e-12) {
        for (let j = 0; j < this._k; j++) {
          const qj = qVec[j]!;
          const kGain = qj / sTot;
          const step = Math.max(-STEP_CLIP, Math.min(STEP_CLIP, kGain * eT));
          this._theta[j] = Math.min(Math.max(this._theta[j]! + step, LO_THETA), HI_THETA);
          this._vDiag[j] = Math.min(V_MAX, Math.max(V_MIN, this._vDiag[j]! - (qj * qj) / sTot));
        }
      }
    }

    if (!this._initialized) {
      return null;
    }

    let rawEta = 0.0;
    for (let j = 0; j < this._k; j++) {
      rawEta += Math.exp(this._theta[j]!) * Math.max(1.0 - u[j]!, 0.0);
    }
    rawEta = rawEta / Math.max(this._dutyEma, MIN_DUTY);
    if (this._stallTime >= STALL_THRESHOLD) {
      rawEta += (LOMAX_ALPHA + this._stallTime) / LOMAX_DENOM;
    }

    this._rawEta = rawEta;
    if (this._smoothness > 0.0 && this._dispEta !== null) {
      const expected = Math.max(this._dispEta - dt, 0.0);
      const tauDisp = 1.5 + 8.0 * this._smoothness;
      const aDisp = 1.0 - Math.exp(-dt / tauDisp);
      this._dispEta = expected + aDisp * (rawEta - expected);
    } else {
      this._dispEta = rawEta;
    }

    return this._dispEta;
  }

  /** Advance each dimension by delta amounts and return ETA in seconds. */
  public advance(deltas: readonly number[], timestamp?: number): number | null {
    if (deltas.length !== this._k) {
      throw new RangeError(
        `deltas length (${deltas.length}) must match dimension count (${this._k})`,
      );
    }
    const newCompleted = new Array<number>(this._k);
    for (let j = 0; j < this._k; j++) {
      newCompleted[j] = this._completed[j]! + validateFiniteNonNeg(deltas[j]!, "delta");
    }
    return this.update(newCompleted, timestamp);
  }

  /** Side-effect-free ETA query for high-frequency UI render loops. */
  public predict(timestamp?: number): number | null {
    if (this._isDone) {
      return 0.0;
    }
    if (!this._initialized || this._dispEta === null) {
      return null;
    }
    const t = this._effectiveTime(timestamp);
    const dt = Math.max(t - this._lastT, 0.0);
    return Math.max(this._dispEta - dt, 0.0);
  }

  /** Format current ETA using the standard smart-eta formatter. */
  public formatEta(): string {
    return formatEta(this._dispEta);
  }

  public get etaSeconds(): number | null {
    return this._dispEta;
  }

  public get progress(): number {
    let sum = 0.0;
    for (let j = 0; j < this._k; j++) {
      sum += this._completed[j]! / this._totals[j]!;
    }
    return sum / this._k;
  }

  public get isDone(): boolean {
    return this._isDone;
  }

  public get isPaused(): boolean {
    return this._pausedAt !== null;
  }

  public get isStalled(): boolean {
    return this._isStalled;
  }

  public get elapsed(): number {
    return Math.max(this._lastT - this._startTime, 0.0);
  }

  /** Current estimated total seconds per full dimension (alpha = exp(theta) vector). */
  public get weights(): readonly number[] {
    return this._theta.map((th) => Math.exp(th));
  }
}
