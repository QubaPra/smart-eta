/**
 * Standalone, zero-dependency intelligent progress & ETA estimator (SmartETA).
 *
 * Works in Browser, Node.js, Deno, Bun, and Edge Workers. O(1) memory, zero
 * external dependencies, and mathematically identical (1:1 parity) to the Python
 * implementation verified by ``spec/test_vectors.json``.
 */

const EPS = 1e-9;
const BYTE_SUFFIXES = ["B/s", "KB/s", "MB/s", "GB/s", "TB/s"] as const;

// Empirically tuned constants (identical to Python SmartETA v0.1.0)
const TAU_FAST = 0.8093;
const TAU_MID = 21.8106;
const TAU_SLOW = 45.0;
const HORIZON_SCALE = 52.0505;
const HORIZON_POWER = 1.4178;
const RAMP_TAU = 22.9202;
const RAMP_GAIN = 4.0;
const VOL_DAMPING = 0.6897;
const ACF_GAIN = 1.2597;
const REGIME_NEG_THRESH = 1.6761;
const REGIME_POS_THRESH = 1.3201;
const REGIME_SLOPE = 1.2563;
const W_FAST_MAX = 0.9167;
const W_MID_BASE = 0.1446;
const W_SLOW_BASE = 0.2148;
const STALL_ALPHA = 3.0545;
const STALL_BETA = 2.1296;
const STALL_DUTY_WEIGHT = 0.2832;
const JENSEN_BOOST = 0.0384;

function nowSeconds(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now() / 1000.0;
  }
  return Date.now() / 1000.0;
}

/**
 * Format a remaining-time duration (seconds) into a human-readable string
 * (exact 1:1 parity with Python's `SmartETA.format_eta()`).
 */
export function formatEta(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) {
    return "--:--";
  }
  const sec = Math.floor(Math.max(seconds, 0.0) + 0.5);
  if (sec < 60) {
    return `${sec}s`;
  }
  const mins = Math.floor(sec / 60);
  const s = sec % 60;
  if (mins < 60) {
    return `${mins}m ${String(s).padStart(2, "0")}s`;
  }
  const hrs = Math.floor(mins / 60);
  const m = mins % 60;
  if (hrs < 24) {
    return `${hrs}h ${String(m).padStart(2, "0")}m`;
  }
  const days = Math.floor(hrs / 24);
  const h = hrs % 24;
  return `${days}d ${String(h).padStart(2, "0")}h`;
}

/** Format a throughput speed (e.g. `42.5 MB/s` for bytes or `120.0 items/s`). */
export function formatSpeed(speed: number | null, unit = "B"): string {
  if (speed === null || !Number.isFinite(speed)) {
    return `-- ${unit}/s`;
  }
  let v = Math.max(speed, 0.0);
  if (unit === "B") {
    for (const suffix of BYTE_SUFFIXES) {
      if (v < 1024.0 || suffix === "TB/s") {
        return `${v.toFixed(1)} ${suffix}`;
      }
      v /= 1024.0;
    }
  }
  return `${v.toFixed(1)} ${unit}/s`;
}

/** Configuration options for {@link SmartETA}. */
export interface SmartETAOptions {
  /** Optional monotonic start timestamp in seconds. Defaults to `performance.now() / 1000`. */
  startTime?: number;
  /**
   * Optional UI display smoothing in `[0.0, 1.0]`.
   * `0.0` (default) gives maximum raw accuracy. Higher values (e.g. `0.3` to `0.7`)
   * gently damp sudden jumps in the displayed ETA without adding steady-state lag.
   */
  smoothness?: number;
  /**
   * Optional minimum interval (seconds) between full recalculations
   * (e.g. `0.05` when calling `update()` inside a tight chunk loop).
   * `0.0` (default) recalculates on every call.
   */
  minUpdateInterval?: number;
}

/** Immutable snapshot of current progress and ETA estimates. */
export interface ETASnapshot {
  readonly completed: number;
  readonly total: number;
  readonly remaining: number;
  readonly progress: number;
  readonly elapsedSeconds: number;
  readonly etaSeconds: number | null;
  readonly speed: number | null;
  readonly isStalled: boolean;
  readonly isFinished: boolean;
  readonly etaFormatted: string;
}

/**
 * Intelligent, unit-agnostic ETA and speed estimator for progress bars & downloads.
 *
 * @example
 * ```ts
 * const eta = new SmartETA(5_000_000_000);
 * const remaining = eta.update(50_000_000);
 * console.log(`${(eta.progress * 100).toFixed(1)}% | ETA: ${eta.formatEta()}`);
 * ```
 */
export class SmartETA {
  public readonly smoothness: number;
  public readonly minUpdateInterval: number;

  private _total = 0.0;
  private _completed = 0.0;
  private _elapsed = 0.0;
  private _estimatedSpeed: number | null = null;
  private _etaSeconds: number | null = null;

  private _startTime = 0.0;
  private _prevT = 0.0;
  private _prevC = 0.0;
  private _lastT = 0.0;
  private _baseEta: number | null = null;

  private _numF = 0.0;
  private _denF = 0.0;
  private _numM = 0.0;
  private _denM = 0.0;
  private _numS = 0.0;
  private _denS = 0.0;

  private _actNum = 0.0;
  private _actDen = 0.0;
  private _vActive = 0.0;

  private _volVar = 0.04;
  private _muLog = 0.0;
  private _xPrev: number | null = null;
  private _cov1 = 0.02;
  private _var1 = 0.05;
  private _nAct = 0.0;

  private _cusumPos = 0.0;
  private _cusumNeg = 0.0;

  private _stallDur = 0.0;
  private _stallEmaNum = 0.0;
  private _stallEmaDen = 0.0;
  private _isStalled = false;
  private _smoothTEnd: number | null = null;

  constructor(total: number, options?: SmartETAOptions) {
    if (options !== undefined && (options === null || typeof options !== "object" || Array.isArray(options))) {
      throw new TypeError("options must be an object");
    }
    const opts = options ?? {};
    const sm = opts.smoothness ?? 0.0;
    const mui = opts.minUpdateInterval ?? 0.0;

    if (!Number.isFinite(sm)) {
      throw new RangeError("smoothness must be finite");
    }
    if (!Number.isFinite(mui) || mui < 0.0) {
      throw new RangeError("minUpdateInterval must be finite and >= 0");
    }

    this.smoothness = Math.min(Math.max(sm, 0.0), 1.0);
    this.minUpdateInterval = mui;
    this.reset(total, opts.startTime);
  }

  /** Initialize or reset estimator state for a new task (preserves smoothness & interval). */
  public reset(total?: number, startTime?: number): void {
    const tot = total === undefined ? this._total : total;
    if (!Number.isFinite(tot) || tot < 0.0) {
      throw new RangeError("total must be finite and >= 0");
    }

    const t0 = startTime === undefined ? nowSeconds() : startTime;
    if (!Number.isFinite(t0)) {
      throw new RangeError("startTime must be finite");
    }

    this._total = tot;
    this._startTime = t0;
    this._prevT = t0;
    this._prevC = 0.0;
    this._lastT = t0;
    this._baseEta = tot === 0.0 ? 0.0 : null;

    this._numF = 0.0;
    this._denF = 0.0;
    this._numM = 0.0;
    this._denM = 0.0;
    this._numS = 0.0;
    this._denS = 0.0;

    this._actNum = 0.0;
    this._actDen = 0.0;
    this._vActive = 0.0;

    this._volVar = 0.04;
    this._muLog = 0.0;
    this._xPrev = null;
    this._cov1 = 0.02;
    this._var1 = 0.05;
    this._nAct = 0.0;

    this._cusumPos = 0.0;
    this._cusumNeg = 0.0;

    this._stallDur = 0.0;
    this._stallEmaNum = 0.0;
    this._stallEmaDen = 0.0;
    this._isStalled = false;
    this._smoothTEnd = null;

    this._completed = 0.0;
    this._elapsed = 0.0;
    this._estimatedSpeed = null;
    this._etaSeconds = tot === 0.0 ? 0.0 : null;
  }

  public get total(): number {
    return this._total;
  }

  public get completed(): number {
    return this._completed;
  }

  public get elapsed(): number {
    return this._elapsed;
  }

  public get etaSeconds(): number | null {
    return this._etaSeconds;
  }

  public get estimatedSpeed(): number | null {
    return this._estimatedSpeed;
  }

  /** Remaining work units (>= 0.0). */
  public get remaining(): number {
    return Math.max(this._total - this._completed, 0.0);
  }

  /** Completion fraction in `[0.0, 1.0]`. */
  public get progress(): number {
    if (this._total <= 0.0) {
      return 1.0;
    }
    return Math.min(Math.max(this._completed / this._total, 0.0), 1.0);
  }

  /** Whether the transfer/task is currently stalled (near-zero throughput). */
  public get isStalled(): boolean {
    return this._isStalled;
  }

  /** Whether completed work has reached total work. */
  public get isFinished(): boolean {
    return this._total <= 0.0 || this._completed >= this._total;
  }

  public toString(): string {
    return `SmartETA(completed=${this._completed.toFixed(1)}, total=${this._total.toFixed(1)}, progress=${(this.progress * 100.0).toFixed(1)}%, eta=${this.formatEta()})`;
  }

  /** Clean JSON serialization (returns {@link ETASnapshot} instead of internal fields). */
  public toJSON(): ETASnapshot {
    return this.snapshot();
  }

  /** Increment completed units by `delta` and return estimated remaining seconds. */
  public advance(delta: number, timestamp?: number): number | null {
    if (!Number.isFinite(delta)) {
      return this._etaSeconds;
    }
    return this.update(this._completed + Math.max(delta, 0.0), timestamp);
  }

  private _applyDisplaySmoothing(rawEta: number, timestamp: number, dt: number): number {
    if (this.smoothness <= 0.0) {
      return rawEta;
    }
    const tEndRaw = timestamp + rawEta;
    if (this._smoothTEnd === null) {
      this._smoothTEnd = Math.max(tEndRaw, timestamp);
      return rawEta;
    }
    const tauDisp = 0.5 + 11.5 * (this.smoothness * this.smoothness);
    const alpha = 1.0 - Math.exp(-dt / tauDisp);
    this._smoothTEnd = Math.max((1.0 - alpha) * this._smoothTEnd + alpha * tEndRaw, timestamp);
    return this._smoothTEnd - timestamp;
  }

  /**
   * Update with latest cumulative completed units and return estimated remaining seconds.
   * Non-finite inputs (`NaN` / `Infinity`) are safely ignored without poisoning state.
   */
  public update(completed: number, timestamp?: number): number | null {
    const t = timestamp === undefined ? nowSeconds() : timestamp;
    if (!Number.isFinite(t) || !Number.isFinite(completed)) {
      return this._etaSeconds;
    }

    const c = Math.max(completed, this._completed);
    this._completed = c;

    if (this._total <= 0.0 || c >= this._total) {
      this._lastT = Math.max(t, this._lastT);
      this._prevT = Math.max(t, this._prevT);
      this._prevC = c;
      this._elapsed = Math.max(this._lastT - this._startTime, 0.0);
      this._isStalled = false;
      this._smoothTEnd = this._lastT;
      this._baseEta = 0.0;
      this._etaSeconds = 0.0;
      return 0.0;
    }

    if (t <= this._lastT) {
      return this._etaSeconds;
    }

    const dt = t - this._prevT;
    if (dt <= 0.0) {
      return this._etaSeconds;
    }

    if (this.minUpdateInterval > 0.0 && dt < this.minUpdateInterval && this._baseEta !== null) {
      this._lastT = t;
      this._elapsed = Math.max(t - this._startTime, 0.0);
      this._etaSeconds = Math.max(this._baseEta - dt, 0.0);
      return this._etaSeconds;
    }

    const dc = c - this._prevC;
    this._lastT = t;
    this._prevT = t;
    this._prevC = c;
    this._elapsed = t - this._startTime;
    const remaining = Math.max(this._total - c, 0.0);

    if (this._elapsed <= 0.0) {
      return this._etaSeconds;
    }

    const vInst = dc / dt;
    const vCum = c > 0.0 ? c / this._elapsed : 0.0;

    // Bias-corrected continuous-time multi-scale EMAs
    const df = Math.exp(-dt / TAU_FAST);
    const dm = Math.exp(-dt / TAU_MID);
    const ds = Math.exp(-dt / TAU_SLOW);

    this._numF = df * this._numF + dc;
    this._denF = df * this._denF + dt;
    this._numM = dm * this._numM + dc;
    this._denM = dm * this._denM + dt;
    this._numS = ds * this._numS + dc;
    this._denS = ds * this._denS + dt;

    const vfRaw = this._denF > EPS ? this._numF / this._denF : 0.0;
    const vmRaw = this._denM > EPS ? this._numM / this._denM : 0.0;
    const vsRaw = this._denS > EPS ? this._numS / this._denS : 0.0;

    // Detect temporary stall / disconnect
    const vRef = this._vActive > EPS ? this._vActive : Math.max(vCum, vmRaw, EPS);
    const stalled = dc <= 0.0 || vInst < 0.05 * vRef;
    this._isStalled = stalled;

    const dsEma = Math.exp(-dt / 50.0);
    this._stallEmaNum = dsEma * this._stallEmaNum + (stalled ? dt : 0.0);
    this._stallEmaDen = dsEma * this._stallEmaDen + dt;

    if (stalled) {
      this._stallDur += dt;
    } else {
      this._stallDur = 0.0;
      const da = Math.exp(-dt / 25.0);
      this._actNum = da * this._actNum + dc;
      this._actDen = da * this._actDen + dt;
      this._vActive = this._actNum / this._actDen;

      if (vInst > EPS && vsRaw > EPS && vCum > EPS) {
        const dev = Math.log(vInst / vsRaw);
        const cDec = Math.exp(-dt / 60.0);
        const aV = 1.0 - cDec;
        this._volVar = cDec * this._volVar + aV * Math.min(dev * dev, 4.0);

        const xInst = Math.log(vInst);
        if (this._xPrev === null) {
          this._muLog = xInst;
          this._xPrev = xInst;
        } else {
          const dPrev = this._xPrev - this._muLog;
          this._muLog = cDec * this._muLog + aV * xInst;
          const dCurr = xInst - this._muLog;
          this._var1 = cDec * this._var1 + aV * Math.min(dCurr * dCurr, 5.0);
          this._cov1 = cDec * this._cov1 + aV * Math.max(Math.min(dPrev * dCurr, 5.0), -2.0);
          this._xPrev = xInst;
          this._nAct += 1.0;
        }

        const diffCum = Math.max(Math.min(Math.log(vInst / vCum), 2.0), -2.0);
        this._cusumPos = Math.max(0.0, cDec * this._cusumPos + (diffCum - 0.15) * dt);
        this._cusumNeg = Math.max(0.0, cDec * this._cusumNeg + (-diffCum - 0.15) * dt);
      }
    }

    if (vCum <= EPS) {
      this._smoothTEnd = null;
      this._baseEta = null;
      this._etaSeconds = null;
      return null;
    }

    const floorV = vCum * 0.03;
    const vFast = Math.max(vfRaw, floorV);
    const vMid = Math.max(vmRaw, floorV);
    const vSlow = Math.max(vsRaw, floorV);

    // Online lag-1 autocorrelation persistence
    const shrink = this._nAct / (this._nAct + 12.0);
    const acf1 = Math.max(Math.min(this._cov1 / Math.max(this._var1, 0.02), 0.95), 0.0);
    const acfEff = (1.0 - shrink) * 0.55 + shrink * acf1;
    const acfTrust = Math.max(0.2, Math.min(1.0, (0.35 + ACF_GAIN * acfEff) / (0.35 + ACF_GAIN * 0.65)));

    // Remaining horizon gate
    const etaRough = remaining / Math.max(vMid, vCum * 0.25);
    const hShort = 1.0 / (1.0 + Math.pow(etaRough / HORIZON_SCALE, HORIZON_POWER));

    const vol = Math.sqrt(Math.max(this._volVar, 1e-4));
    const volTrust = 1.0 / (1.0 + VOL_DAMPING * vol);

    // Asymmetric regime-shift detector
    const logMidCum = Math.log(vMid / vCum);
    const zSigned = logMidCum / (vol + 0.08);
    const normT = Math.max(this._elapsed * 0.15 + 4.0, 1.0);
    let regScore: number;
    let regThresh: number;
    if (zSigned < 0.0) {
      regScore = Math.abs(zSigned) + 0.5 * (this._cusumNeg / normT);
      regThresh = REGIME_NEG_THRESH;
    } else {
      regScore = Math.abs(zSigned) + 0.5 * (this._cusumPos / normT);
      regThresh = REGIME_POS_THRESH;
    }

    const xReg = Math.max(Math.min((regScore - regThresh) * REGIME_SLOPE, 12.0), -12.0);
    const rShift = 1.0 / (1.0 + Math.exp(-xReg));

    // Physics-bounded early slow-start ramp gate
    const earlyDecay = Math.exp(-this._elapsed / RAMP_TAU);
    const rampRatio = Math.max(0.0, Math.log(vFast / vCum));
    const rampGate = 1.0 - Math.exp(-RAMP_GAIN * earlyDecay * rampRatio);

    const wFast =
      W_FAST_MAX *
        (0.2 + 0.8 * Math.max(hShort, rampGate)) *
        volTrust *
        acfTrust *
        (0.5 + 0.5 * rShift) +
      0.85 * rampGate;
    const wMid =
      W_MID_BASE *
      (0.35 + 0.65 * hShort + 0.9 * rShift) *
      (0.4 + 0.6 * volTrust) *
      (0.4 + 0.6 * acfTrust);
    const wSlow = W_SLOW_BASE * (1.0 - 0.5 * hShort) * (1.0 - 0.35 * rShift) * (1.0 - 0.7 * rampGate);
    const wCum = Math.max(
      0.02,
      (1.0 - hShort) *
        (1.0 - 0.85 * rShift) *
        (1.0 - 0.9 * rampGate) *
        (0.6 + 0.8 * (1.0 - acfTrust * volTrust)),
    );

    const wSum = wFast + wMid + wSlow + wCum;
    let vPred = (wFast * vFast + wMid * vMid + wSlow * vSlow + wCum * vCum) / wSum;
    vPred *= Math.exp(Math.min(JENSEN_BOOST * this._volVar, 0.3));

    let rawEta: number;
    if (stalled && this._vActive > EPS) {
      const stallFrac = this._stallEmaNum / Math.max(this._stallEmaDen, EPS);
      const vActEff = this._vActive * Math.max(1.0 - STALL_DUTY_WEIGHT * stallFrac, 0.2);
      const vEff = Math.max(0.5 * vPred + 0.5 * vActEff, floorV);
      const remStall = (STALL_ALPHA + this._stallDur) / Math.max(STALL_BETA - 1.0, 0.25);
      this._estimatedSpeed = vEff;
      rawEta = remaining / vEff + remStall;
    } else {
      if (vPred <= EPS) {
        this._smoothTEnd = null;
        this._baseEta = null;
        this._etaSeconds = null;
        this._estimatedSpeed = null;
        return null;
      }
      this._estimatedSpeed = vPred;
      rawEta = remaining / vPred;
    }

    if (!Number.isFinite(rawEta)) {
      this._smoothTEnd = null;
      this._baseEta = null;
      this._etaSeconds = null;
      return null;
    }

    const etaOut = this._applyDisplaySmoothing(rawEta, t, dt);
    this._baseEta = etaOut;
    this._etaSeconds = etaOut;
    return etaOut;
  }

  /** Return an immutable snapshot of all current progress & ETA metrics. */
  public snapshot(): ETASnapshot {
    return Object.freeze({
      completed: this._completed,
      total: this._total,
      remaining: this.remaining,
      progress: this.progress,
      elapsedSeconds: this._elapsed,
      etaSeconds: this._etaSeconds,
      speed: this._estimatedSpeed,
      isStalled: this._isStalled,
      isFinished: this.isFinished,
      etaFormatted: this.formatEta(),
    });
  }

  /** Format current ETA into a human-readable string (exact 1:1 parity with Python). */
  public formatEta(): string {
    return formatEta(this._etaSeconds);
  }

  /** Format estimated speed (e.g. `42.5 MB/s` for bytes or `120.0 items/s`). */
  public formatSpeed(unit = "B"): string {
    return formatSpeed(this._estimatedSpeed, unit);
  }
}
