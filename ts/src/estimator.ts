/**
 * Standalone, zero-dependency intelligent progress & ETA estimator (SmartETA).
 *
 * Works in Browser, Node.js, Deno, Bun, and Edge Workers. O(1) memory, zero
 * external dependencies, and mathematically identical (1:1 parity) to the Python,
 * Rust, C#, Go, C/C++, Java, and Kotlin implementations verified by `spec/test_vectors.json`.
 */

const EPS = 1e-9;
const MAX_FORMATTABLE_SECS = 9_007_199_254_740_992.0; // 2^53
const BYTE_SUFFIXES = ["B/s", "KB/s", "MB/s", "GB/s", "TB/s"] as const;

// Empirically tuned constants (exact 1:1 parity across all 8 language ports)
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
const UNC_Q_UP_INIT = 1.282 * 1.25;
const UNC_Q_LO_INIT = 1.282 * 2.00;
const UNC_ACI_GAMMA_S = 0.12;
const UNC_ACI_GAMMA_M = 0.15;
const LOMAX_P10_MULT = Math.pow(1.0 - 0.10, -1.0 / 2.1296) - 1.0;
const LOMAX_P90_MULT = Math.pow(1.0 - 0.90, -1.0 / 2.1296) - 1.0;

function ouPhi(x: number): number {
  if (x < 1e-3) {
    return 1.0 - 0.5 * x + (x * x) / 6.0;
  }
  if (x > 40.0) {
    return 1.0 / x;
  }
  return (1.0 - Math.exp(-x)) / x;
}

function ouG(x: number): number {
  if (x < 0.02) {
    return (2.0 / 3.0) * x - 0.5 * x * x + (7.0 / 30.0) * x * x * x;
  }
  if (x > 35.0) {
    return (2.0 * x - 3.0) / (x * x);
  }
  const ex = Math.exp(-x);
  return (2.0 * x - 3.0 + 4.0 * ex - ex * ex) / (x * x);
}

function nowSeconds(): number {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now() / 1000.0;
  }
  return Date.now() / 1000.0;
}

/**
 * Format a remaining-time duration (seconds) into a human-readable string
 * (exact 1:1 parity across all language ports).
 */
export function formatEta(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) {
    return "--:--";
  }
  const clamped = seconds <= 0.0 ? 0.0 : seconds;
  if (clamped >= MAX_FORMATTABLE_SECS) {
    return "--:--";
  }
  const sec = Math.floor(clamped + 0.5);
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

/** Format calibrated ETA bounds into a concise range string (e.g. `1m 15s - 2m 10s`). */
export function formatEtaRange(low: number | null, high: number | null): string {
  if (low === null || high === null || !Number.isFinite(low) || !Number.isFinite(high)) {
    return "--:--";
  }
  const sLo = formatEta(low);
  const sHi = formatEta(high);
  if (sLo === sHi) {
    return sLo;
  }
  return `${sLo} - ${sHi}`;
}

/** Format a throughput speed (e.g. `42.5 MB/s` for bytes or `120.0 items/s`). */
export function formatSpeed(speed: number | null, unit = "B"): string {
  const u = unit || "B";
  if (speed === null || !Number.isFinite(speed)) {
    return `-- ${u}/s`;
  }
  let v = speed <= 0.0 ? 0.0 : speed;
  if (u === "B") {
    for (const suffix of BYTE_SUFFIXES) {
      if (v < 1024.0 || suffix === "TB/s") {
        return `${v.toFixed(1)} ${suffix}`;
      }
      v /= 1024.0;
    }
  }
  return `${v.toFixed(1)} ${u}/s`;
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
  /**
   * Optional starting completed work offset (e.g. resuming a download at 6 GB).
   * Must be finite and >= 0. Defaults to `0.0`.
   */
  initial?: number;
}

/** Immutable snapshot of current progress and ETA estimates. */
export interface ETASnapshot {
  readonly completed: number;
  readonly total: number | null;
  readonly remaining: number;
  readonly progress: number;
  readonly elapsedSeconds: number;
  readonly etaSeconds: number | null;
  readonly speed: number | null;
  readonly isStalled: boolean;
  readonly isFinished: boolean;
  readonly isPaused: boolean;
  readonly etaFormatted: string;
  readonly etaP10: number | null;
  readonly etaP90: number | null;
}

/**
 * Intelligent, unit-agnostic ETA and speed estimator for progress bars & downloads.
 */
export class SmartETA {
  public readonly smoothness: number;
  public readonly minUpdateInterval: number;

  private _total: number | null = 0.0;
  private _initial = 0.0;
  private _completed = 0.0;
  private _elapsed = 0.0;
  private _estimatedSpeed: number | null = null;
  private _etaSeconds: number | null = null;
  private _etaP10: number | null = null;
  private _etaP90: number | null = null;

  private _startTime = 0.0;
  private _prevT = 0.0;
  private _prevC = 0.0;
  private _lastT = 0.0;
  private _baseEta: number | null = null;
  private _pausedAt: number | null = null;
  private _pausedTotal = 0.0;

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

  private _lastActiveT = 0.0;
  private _burstCount = 0.0;
  private _burstIntervalEma = 0.0;
  private _burstIntervalVar = 0.0;

  private _lowFlowDur = 0.0;
  private _lowFlowC0 = 0.0;
  private _lowFlowT0 = 0.0;
  private _lowFlowVEma = 0.0;
  private _lowFlowVVar = 0.0;

  private _uncBDc = 0.0;
  private _uncBDt = 0.0;
  private _uncMuX = 0.0;
  private _uncPrevXb = 0.0;
  private _uncHasXb = false;
  private _uncSigX2 = 0.12;
  private _uncSigDiff2 = 0.015;
  private _uncNB = 0.0;
  private _uncTheta = 0.05;
  private _uncQUp = UNC_Q_UP_INIT;
  private _uncQLo = UNC_Q_LO_INIT;
  private _uncSlotST: number | null = null;
  private _uncSlotSC = 0.0;
  private _uncSlotSV = 0.0;
  private _uncSlotSSig = 0.06;
  private _uncSlotMT: number | null = null;
  private _uncSlotMC = 0.0;
  private _uncSlotMV = 0.0;
  private _uncSlotMSig = 0.06;

  constructor(total: number | null, options: SmartETAOptions = {}) {
    if (typeof options !== "object" || options === null || Array.isArray(options)) {
      throw new TypeError("options must be a plain object");
    }
    const sm = options.smoothness ?? 0.0;
    const mui = options.minUpdateInterval ?? 0.0;
    if (!Number.isFinite(sm)) {
      throw new RangeError("smoothness must be finite");
    }
    if (!Number.isFinite(mui) || mui < 0.0) {
      throw new RangeError("minUpdateInterval must be finite and >= 0");
    }

    this.smoothness = sm <= 0.0 ? 0.0 : sm >= 1.0 ? 1.0 : sm;
    this.minUpdateInterval = mui === 0.0 ? 0.0 : mui;
    this.reset(total, options.startTime, options.initial ?? 0.0);
  }

  /** Atomically reset all internal state for a new transfer/task. */
  public reset(total?: number | null, startTime?: number, initial = 0.0): void {
    const rawTotal = total === undefined ? this._total : total;
    let tot: number | null = null;
    if (rawTotal !== null) {
      if (!Number.isFinite(rawTotal) || rawTotal < 0.0) {
        throw new RangeError("total must be finite and >= 0");
      }
      tot = rawTotal === 0.0 ? 0.0 : rawTotal;
    }

    if (!Number.isFinite(initial) || initial < 0.0) {
      throw new RangeError("initial must be finite and >= 0");
    }
    const initC = initial === 0.0 ? 0.0 : initial;

    const rawT0 = startTime === undefined ? nowSeconds() : startTime;
    if (!Number.isFinite(rawT0)) {
      throw new RangeError("startTime must be finite");
    }
    const t0 = rawT0 === 0.0 ? 0.0 : rawT0;

    const finishedOnStart = tot !== null && (tot <= 0.0 || initC >= tot);
    const initEta = finishedOnStart ? 0.0 : null;

    this._total = tot;
    this._initial = initC;
    this._startTime = t0;
    this._prevT = t0;
    this._prevC = initC;
    this._lastT = t0;
    this._baseEta = initEta;
    this._pausedAt = null;
    this._pausedTotal = 0.0;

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
    this._smoothTEnd = finishedOnStart ? t0 : null;

    this._lastActiveT = t0;
    this._burstCount = 0.0;
    this._burstIntervalEma = 0.0;
    this._burstIntervalVar = 0.0;

    this._lowFlowDur = 0.0;
    this._lowFlowC0 = initC;
    this._lowFlowT0 = t0;
    this._lowFlowVEma = 0.0;
    this._lowFlowVVar = 0.0;

    this._completed = initC;
    this._elapsed = 0.0;
    this._estimatedSpeed = null;
    this._etaSeconds = initEta;
    this._etaP10 = initEta;
    this._etaP90 = initEta;

    this._uncBDc = 0.0;
    this._uncBDt = 0.0;
    this._uncMuX = 0.0;
    this._uncPrevXb = 0.0;
    this._uncHasXb = false;
    this._uncSigX2 = 0.12;
    this._uncSigDiff2 = 0.015;
    this._uncNB = 0.0;
    this._uncTheta = 0.05;
    this._uncQUp = UNC_Q_UP_INIT;
    this._uncQLo = UNC_Q_LO_INIT;
    this._uncSlotST = null;
    this._uncSlotSC = 0.0;
    this._uncSlotSV = 0.0;
    this._uncSlotSSig = 0.06;
    this._uncSlotMT = null;
    this._uncSlotMC = 0.0;
    this._uncSlotMV = 0.0;
    this._uncSlotMSig = 0.06;
  }

  /** Dynamically update total work units mid-run without resetting learned speed. */
  public setTotal(total: number | null): number | null {
    if (total === null) {
      this._total = null;
      this._baseEta = null;
      this._smoothTEnd = null;
      this._etaSeconds = null;
      this._etaP10 = null;
      this._etaP90 = null;
      return null;
    }
    if (!Number.isFinite(total) || total < 0.0) {
      throw new RangeError("total must be finite and >= 0");
    }
    const tot = total === 0.0 ? 0.0 : total;
    this._total = tot;

    if (tot <= 0.0 || this._completed >= tot) {
      this._isStalled = false;
      this._baseEta = 0.0;
      this._smoothTEnd = this._lastT;
      this._etaSeconds = 0.0;
      this._etaP10 = 0.0;
      this._etaP90 = 0.0;
      return 0.0;
    }

    if (this._estimatedSpeed !== null && this._estimatedSpeed > EPS) {
      const eta = (tot - this._completed) / this._estimatedSpeed;
      if (Number.isFinite(eta)) {
        this._baseEta = eta;
        this._smoothTEnd = this._lastT + eta;
        this._etaSeconds = eta;
        this._computeUncertaintyBounds(eta);
        return eta;
      }
    }
    return this._etaSeconds;
  }

  /** Pause elapsed time and speed tracking (e.g. user pause, sleep, validation). */
  public pause(timestamp?: number): void {
    if (this._pausedAt !== null) return;
    const t = timestamp === undefined ? nowSeconds() : timestamp;
    if (!Number.isFinite(t)) return;
    this._pausedAt = t >= this._lastT ? t : this._lastT;
  }

  /** Resume tracking after `pause()`, excluding paused duration from EMAs and elapsed. */
  public resume(timestamp?: number): void {
    if (this._pausedAt === null) return;
    const t = timestamp === undefined ? nowSeconds() : timestamp;
    if (!Number.isFinite(t)) return;
    const pauseDur = Math.max(t - this._pausedAt, 0.0);
    this._pausedTotal += pauseDur;
    this._prevT += pauseDur;
    this._lastT += pauseDur;
    this._lastActiveT += pauseDur;
    this._lowFlowT0 += pauseDur;
    if (this._smoothTEnd !== null) {
      this._smoothTEnd += pauseDur;
    }
    if (this._uncSlotST !== null) {
      this._uncSlotST += pauseDur;
    }
    if (this._uncSlotMT !== null) {
      this._uncSlotMT += pauseDur;
    }
    this._pausedAt = null;
  }

  /** Side-effect-free ETA countdown for high-frequency UI rendering (e.g. 60 Hz). */
  public predict(timestamp?: number): number | null {
    if (this.isFinished) return 0.0;
    if (this._etaSeconds === null) return null;
    if (this._pausedAt !== null) return this._etaSeconds;
    const t = timestamp === undefined ? nowSeconds() : timestamp;
    if (!Number.isFinite(t)) return this._etaSeconds;
    const dtSince = t - this._lastT;
    if (dtSince <= 0.0) return this._etaSeconds;
    const out = this._etaSeconds - dtSince;
    return out > 0.0 ? out : 0.0;
  }

  public get total(): number | null {
    return this._total;
  }

  public get initial(): number {
    return this._initial;
  }

  public get completed(): number {
    return this._completed;
  }

  public get elapsed(): number {
    return this._elapsed;
  }

  public get estimatedSpeed(): number | null {
    return this._estimatedSpeed;
  }

  public get etaSeconds(): number | null {
    return this._etaSeconds;
  }

  public get etaP10(): number | null {
    return this._etaP10;
  }

  public get etaP90(): number | null {
    return this._etaP90;
  }

  /** Return calibrated [etaP10, etaP90] uncertainty interval in seconds, or null. */
  public etaBounds(): [number, number] | null {
    if (this._etaP10 === null || this._etaP90 === null) {
      return null;
    }
    return [this._etaP10, this._etaP90];
  }

  public get remaining(): number {
    if (this._total === null) return 0.0;
    const rem = this._total - this._completed;
    return rem > 0.0 ? rem : 0.0;
  }

  public get progress(): number {
    if (this._total === null) return 0.0;
    if (this._total <= 0.0) return 1.0;
    const p = this._completed / this._total;
    return p <= 0.0 ? 0.0 : p >= 1.0 ? 1.0 : p;
  }

  public get isStalled(): boolean {
    return this._isStalled;
  }

  public get isFinished(): boolean {
    return this._total !== null && (this._total <= 0.0 || this._completed >= this._total);
  }

  public get isPaused(): boolean {
    return this._pausedAt !== null;
  }

  private _applyDisplaySmoothing(rawEta: number, t: number, dt: number): number {
    if (this.smoothness <= 0.0) {
      return rawEta;
    }
    const tEndRaw = t + rawEta;
    if (this._smoothTEnd === null) {
      this._smoothTEnd = tEndRaw > t ? tEndRaw : t;
      return rawEta;
    }
    const tauDisp = 0.5 + 11.5 * (this.smoothness * this.smoothness);
    const alpha = 1.0 - Math.exp(-dt / tauDisp);
    const blended = (1.0 - alpha) * this._smoothTEnd + alpha * tEndRaw;
    const nextEnd = blended > t ? blended : t;
    this._smoothTEnd = nextEnd;
    return nextEnd - t;
  }

  /**
   * Update with cumulative `completed` units and return estimated remaining seconds.
   * Non-finite inputs (`NaN` / `Infinity`) are safely ignored without corrupting state.
   */
  public update(completed: number, timestamp?: number): number | null {
    if (this._pausedAt !== null) {
      return this._etaSeconds;
    }

    const t = timestamp === undefined ? nowSeconds() : timestamp;
    if (!Number.isFinite(completed) || !Number.isFinite(t)) {
      return this._etaSeconds;
    }

    const cRaw = completed > this._completed ? completed : this._completed;
    const c = cRaw === 0.0 ? 0.0 : cRaw;
    this._completed = c;

    if (this._total !== null && (this._total <= 0.0 || c >= this._total)) {
      if (t > this._lastT) this._lastT = t;
      if (t > this._prevT) this._prevT = t;
      this._prevC = c;
      const el = this._lastT - this._startTime - this._pausedTotal;
      this._elapsed = el > 0.0 ? el : 0.0;
      this._isStalled = false;
      this._smoothTEnd = this._lastT;
      this._baseEta = 0.0;
      this._etaSeconds = 0.0;
      this._etaP10 = 0.0;
      this._etaP90 = 0.0;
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
      const el = t - this._startTime - this._pausedTotal;
      this._elapsed = el > 0.0 ? el : 0.0;
      const fastEta = Math.max(this._baseEta - dt, 0.0);
      this._etaSeconds = fastEta;
      return fastEta;
    }

    const dc = c - this._prevC;
    this._lastT = t;
    this._prevT = t;
    this._prevC = c;
    const el = t - this._startTime - this._pausedTotal;
    this._elapsed = el > 0.0 ? el : 0.0;

    if (this._elapsed <= 0.0) {
      return this._etaSeconds;
    }

    const workDone = Math.max(c - this._initial, 0.0);
    const vInst = dc / dt;
    const vCum = workDone > 0.0 ? workDone / this._elapsed : 0.0;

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

    const vRef = this._vActive > EPS ? this._vActive : Math.max(vCum, vmRaw, EPS);
    let rawStalled = dc <= 0.0 || vInst < 0.05 * vRef;

    if (rawStalled && dc > 0.0) {
      if (this._lowFlowDur === 0.0) {
        this._lowFlowC0 = c - dc;
        this._lowFlowT0 = t - dt;
        this._lowFlowVEma = vInst;
        this._lowFlowVVar = 0.0;
      } else {
        const dvLf = Math.log(Math.max(vInst, EPS) / Math.max(this._lowFlowVEma, EPS));
        this._lowFlowVEma = 0.7 * this._lowFlowVEma + 0.3 * vInst;
        this._lowFlowVVar = 0.7 * this._lowFlowVVar + 0.3 * Math.min(dvLf * dvLf, 4.0);
      }
      this._lowFlowDur += dt;
      if (this._lowFlowDur >= 5.0 && Math.sqrt(Math.max(this._lowFlowVVar, 0.0)) <= 0.28) {
        rawStalled = false;
        const vTier = Math.max((c - this._lowFlowC0) / Math.max(t - this._lowFlowT0, dt), vInst);
        this._vActive = vTier;
        this._actDen = Math.min(this._actDen, this._lowFlowDur);
        this._actNum = vTier * this._actDen;
        this._lowFlowDur = 0.0;
      }
    } else {
      this._lowFlowDur = 0.0;
    }

    const stalled = rawStalled;
    this._isStalled = stalled;

    const dsEma = Math.exp(-dt / 50.0);
    this._stallEmaNum = dsEma * this._stallEmaNum + (stalled ? dt : 0.0);
    this._stallEmaDen = dsEma * this._stallEmaDen + dt;

    if (stalled) {
      this._stallDur += dt;
    } else {
      const gap = t - this._lastActiveT;
      if (this._stallDur > 0.0 && gap > dt * 1.5) {
        this._burstCount += 1.0;
        if (this._burstCount === 1.0) {
          this._burstIntervalEma = gap;
          this._burstIntervalVar = 0.0;
        } else {
          const diffG = gap - this._burstIntervalEma;
          this._burstIntervalEma = 0.7 * this._burstIntervalEma + 0.3 * gap;
          this._burstIntervalVar = 0.7 * this._burstIntervalVar + 0.3 * (diffG * diffG);
        }
      } else if (this._stallDur === 0.0) {
        this._burstCount = Math.max(0.0, this._burstCount - 0.5);
      }

      const cvGap = Math.sqrt(Math.max(this._burstIntervalVar, 0.0)) / Math.max(this._burstIntervalEma, EPS);
      const chunkedConfirmed = this._burstCount >= 3.0 && cvGap < 0.65;

      const effDtAct = chunkedConfirmed && this._stallDur > 0.0 ? gap : dt;
      this._lastActiveT = t;
      this._stallDur = 0.0;

      const da = Math.exp(-effDtAct / 25.0);
      this._actNum = da * this._actNum + dc;
      this._actDen = da * this._actDen + effDtAct;
      this._vActive = this._actNum / this._actDen;

      if (vInst > EPS && vsRaw > EPS && vCum > EPS) {
        const vObs = chunkedConfirmed ? dc / effDtAct : vInst;
        const vObsSafe = vObs > EPS ? vObs : EPS;
        const dev = Math.log(vObsSafe / vsRaw);
        const cDec = Math.exp(-dt / 60.0);
        const aV = 1.0 - cDec;
        this._volVar = cDec * this._volVar + aV * Math.min(dev * dev, 4.0);

        const xInst = Math.log(vObsSafe);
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

        const diffCum = Math.max(Math.min(Math.log(vObsSafe / vCum), 2.0), -2.0);
        this._cusumPos = Math.max(0.0, cDec * this._cusumPos + (diffCum - 0.15) * dt);
        this._cusumNeg = Math.max(0.0, cDec * this._cusumNeg + (-diffCum - 0.15) * dt);
      }
    }

    const cvGap = Math.sqrt(Math.max(this._burstIntervalVar, 0.0)) / Math.max(this._burstIntervalEma, EPS);
    const isChunkedMode =
      this._burstCount >= 3.0 &&
      cvGap < 0.65 &&
      this._stallDur <= 1.5 * Math.max(this._burstIntervalEma, 2.0);

    if (vCum <= EPS) {
      this._smoothTEnd = null;
      this._baseEta = null;
      this._etaSeconds = null;
      this._etaP10 = null;
      this._etaP90 = null;
      return null;
    }

    const floorV = vCum * 0.03;
    const vFast = vfRaw > floorV ? vfRaw : floorV;
    const vMid = vmRaw > floorV ? vmRaw : floorV;
    const vSlow = vsRaw > floorV ? vsRaw : floorV;

    const shrink = this._nAct / (this._nAct + 12.0);
    const acf1 = Math.max(Math.min(this._cov1 / Math.max(this._var1, 0.02), 0.95), 0.0);
    const acfEff = (1.0 - shrink) * 0.55 + shrink * acf1;
    const acfTrust = Math.max(Math.min((0.35 + ACF_GAIN * acfEff) / (0.35 + ACF_GAIN * 0.65), 1.0), 0.2);

    if (this._total === null) {
      this._estimatedSpeed = isChunkedMode ? Math.max(0.5 * vCum + 0.3 * vSlow + 0.2 * vMid, floorV) : vMid;
      this._baseEta = null;
      this._smoothTEnd = null;
      this._etaSeconds = null;
      this._etaP10 = null;
      this._etaP90 = null;
      return null;
    }

    const remaining = Math.max(this._total - c, 0.0);
    const etaRough = remaining / Math.max(vMid, vCum * 0.25);
    const hShort = 1.0 / (1.0 + Math.pow(etaRough / HORIZON_SCALE, HORIZON_POWER));

    const vol = Math.sqrt(Math.max(this._volVar, 1e-4));
    const volTrust = 1.0 / (1.0 + VOL_DAMPING * vol);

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

    const earlyDecay = Math.exp(-this._elapsed / RAMP_TAU);
    const rampRatio = Math.max(0.0, Math.log(vFast / vCum));
    const rampGate = 1.0 - Math.exp(-RAMP_GAIN * earlyDecay * rampRatio);

    const wFast =
      W_FAST_MAX *
        (0.20 + 0.80 * Math.max(hShort, rampGate)) *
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
        (1.0 - 0.90 * rampGate) *
        (0.6 + 0.8 * (1.0 - acfTrust * volTrust)),
    );

    const wSum = wFast + wMid + wSlow + wCum;
    let vPred = (wFast * vFast + wMid * vMid + wSlow * vSlow + wCum * vCum) / wSum;
    vPred *= Math.exp(Math.min(JENSEN_BOOST * this._volVar, 0.30));

    let rawEta: number;
    if (stalled && this._vActive > EPS && !isChunkedMode) {
      const stallFrac = this._stallEmaNum / Math.max(this._stallEmaDen, EPS);
      const vActEff = this._vActive * Math.max(1.0 - STALL_DUTY_WEIGHT * stallFrac, 0.20);
      const vEff = Math.max(0.5 * vPred + 0.5 * vActEff, floorV);
      const remStall = (STALL_ALPHA + this._stallDur) / Math.max(STALL_BETA - 1.0, 0.25);
      this._estimatedSpeed = vEff;
      rawEta = remaining / vEff + remStall;
    } else if (isChunkedMode) {
      const vChunk = Math.max(0.5 * vCum + 0.3 * vSlow + 0.2 * vMid, floorV);
      this._estimatedSpeed = vChunk;
      rawEta = remaining / vChunk;
    } else {
      if (vPred <= EPS) {
        this._smoothTEnd = null;
        this._baseEta = null;
        this._etaSeconds = null;
        this._etaP10 = null;
        this._etaP90 = null;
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
      this._etaP10 = null;
      this._etaP90 = null;
      return null;
    }

    const etaOut = this._applyDisplaySmoothing(rawEta, t, dt);
    this._baseEta = etaOut;
    this._etaSeconds = etaOut;
    this._updateUncertainty(t, c, dc, dt, remaining, etaOut);
    return etaOut;
  }

  private _computeUncertaintyBounds(etaVal: number): number {
    const el = this._elapsed > 0.5 ? this._elapsed : 0.5;
    const hVal = etaVal > 0.5 ? etaVal : 0.5;
    const sigCap = Math.min(Math.max(this._uncSigX2, 0.02), 2.0);
    const xH = this._uncTheta * hVal;
    const varPath = sigCap * ouG(xH);
    const phiH = ouPhi(xH);
    const oneMinusPhi = 1.0 - phiH;
    const varMean = oneMinusPhi * oneMinusPhi * ((2.0 * sigCap) / (this._uncTheta * el + 1.5));
    const varEarly = 0.08 * Math.exp(-el / 12.0);
    const sigEta = Math.sqrt(Math.max(varPath + varMean + varEarly, 0.0025));

    if (this._isStalled) {
      const stD = this._stallDur;
      const stP10 = (STALL_ALPHA + stD) * LOMAX_P10_MULT;
      const stP90 = (STALL_ALPHA + stD) * LOMAX_P90_MULT;
      const remStall = (STALL_ALPHA + stD) / Math.max(STALL_BETA - 1.0, 0.25);
      const baseTr = Math.max(etaVal - remStall, 0.0);
      this._etaP10 = baseTr * Math.exp(-this._uncQLo * sigEta) + stP10;
      this._etaP90 = baseTr * Math.exp(this._uncQUp * sigEta) + stP90;
    } else {
      this._etaP10 = etaVal * Math.exp(-this._uncQLo * sigEta);
      this._etaP90 = Math.min(etaVal * Math.exp(this._uncQUp * sigEta), 5.0 * etaVal + 60.0);
    }
    return sigEta;
  }

  private _updateUncertainty(
    t: number,
    c: number,
    dc: number,
    dt: number,
    remaining: number,
    etaOut: number,
  ): void {
    if (dt > 0.0 && dc > 0.0 && !this._isStalled) {
      this._uncBDc += dc;
      this._uncBDt += dt;
      if (this._uncBDt >= 1.0) {
        const vb = this._uncBDc / this._uncBDt;
        const xb = Math.log(vb > EPS ? vb : EPS);
        const aMu = 1.0 - Math.exp(-this._uncBDt / 60.0);
        if (!this._uncHasXb) {
          this._uncMuX = xb;
          this._uncHasXb = true;
        } else {
          const dx = xb - this._uncMuX;
          this._uncMuX += aMu * dx;
          this._uncSigX2 = (1.0 - aMu) * this._uncSigX2 + aMu * Math.min(dx * dx, 4.0);
          const ddx = xb - this._uncPrevXb;
          this._uncSigDiff2 =
            (1.0 - aMu) * this._uncSigDiff2 + aMu * Math.min((ddx * ddx) / this._uncBDt, 6.0);
          this._uncNB += 1.0;
          const thRaw = this._uncSigDiff2 / (2.0 * Math.max(this._uncSigX2, 0.02));
          this._uncTheta = Math.max(
            0.004,
            Math.min(0.80, (this._uncNB * thRaw + 8.0 * 0.05) / (this._uncNB + 8.0)),
          );
        }
        this._uncPrevXb = xb;
        this._uncBDc = 0.0;
        this._uncBDt = 0.0;
      }
    }

    const sigEta = this._computeUncertaintyBounds(etaOut);
    const vPred = Math.max(remaining / Math.max(etaOut, 1e-6), EPS);
    const sigSlot = sigEta > 0.06 ? sigEta : 0.06;

    // 2-slot O(1) Adaptive Conformal Inference (3s & 15s)
    if (this._uncSlotST === null) {
      this._uncSlotST = t;
      this._uncSlotSC = c;
      this._uncSlotSV = vPred;
      this._uncSlotSSig = sigSlot;
    } else if (t - this._uncSlotST >= 3.0) {
      const vReal = (c - this._uncSlotSC) / (t - this._uncSlotST);
      if (vReal > EPS) {
        const zS = Math.log(this._uncSlotSV / vReal) / this._uncSlotSSig;
        this._uncQUp = Math.max(
          0.70,
          Math.min(3.8, this._uncQUp + UNC_ACI_GAMMA_S * ((zS > this._uncQUp ? 1.0 : 0.0) - 0.10)),
        );
        this._uncQLo = Math.max(
          0.70,
          Math.min(3.8, this._uncQLo + UNC_ACI_GAMMA_S * ((-zS > this._uncQLo ? 1.0 : 0.0) - 0.10)),
        );
      }
      this._uncSlotST = t;
      this._uncSlotSC = c;
      this._uncSlotSV = vPred;
      this._uncSlotSSig = sigSlot;
    }

    if (this._uncSlotMT === null) {
      this._uncSlotMT = t;
      this._uncSlotMC = c;
      this._uncSlotMV = vPred;
      this._uncSlotMSig = sigSlot;
    } else if (t - this._uncSlotMT >= 15.0) {
      const vReal = (c - this._uncSlotMC) / (t - this._uncSlotMT);
      if (vReal > EPS) {
        const zM = Math.log(this._uncSlotMV / vReal) / this._uncSlotMSig;
        this._uncQUp = Math.max(
          0.70,
          Math.min(3.8, this._uncQUp + UNC_ACI_GAMMA_M * ((zM > this._uncQUp ? 1.0 : 0.0) - 0.10)),
        );
        this._uncQLo = Math.max(
          0.70,
          Math.min(3.8, this._uncQLo + UNC_ACI_GAMMA_M * ((-zM > this._uncQLo ? 1.0 : 0.0) - 0.10)),
        );
      }
      this._uncSlotMT = t;
      this._uncSlotMC = c;
      this._uncSlotMV = vPred;
      this._uncSlotMSig = sigSlot;
    }
  }

  /** Increment completed units by `delta` and return estimated remaining seconds. */
  public advance(delta: number, timestamp?: number): number | null {
    if (!Number.isFinite(delta)) {
      return this._etaSeconds;
    }
    return this.update(this._completed + (delta > 0.0 ? delta : 0.0), timestamp);
  }

  /** Return an immutable snapshot of current progress & ETA metrics. */
  public snapshot(timestamp?: number): ETASnapshot {
    const eta = timestamp === undefined ? this._etaSeconds : this.predict(timestamp);
    return Object.freeze({
      completed: this._completed,
      total: this._total,
      remaining: this.remaining,
      progress: this.progress,
      elapsedSeconds: this._elapsed,
      etaSeconds: eta,
      speed: this._estimatedSpeed,
      isStalled: this._isStalled,
      isFinished: this.isFinished,
      isPaused: this.isPaused,
      etaFormatted: formatEta(eta),
      etaP10: this._etaP10,
      etaP90: this._etaP90,
    });
  }

  /** JSON serialization helper (`JSON.stringify(eta)`). */
  public toJSON(): ETASnapshot {
    return this.snapshot();
  }

  /** Human-readable debug summary. */
  public toString(): string {
    const pct = this._total === null ? "?%" : `${(this.progress * 100.0).toFixed(1)}%`;
    return `SmartETA(${pct}, eta=${this.formatEta()})`;
  }

  /** Format current ETA into a human-readable string. */
  public formatEta(): string {
    return formatEta(this._etaSeconds);
  }

  /** Format calibrated (etaP10, etaP90) interval (e.g. `1m 15s - 2m 10s`). */
  public formatEtaRange(): string {
    return formatEtaRange(this._etaP10, this._etaP90);
  }

  /** Format current estimated speed (e.g. `42.5 MB/s`). */
  public formatSpeed(unit = "B"): string {
    return formatSpeed(this._estimatedSpeed, unit);
  }
}
