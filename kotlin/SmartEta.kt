package io.smarteta

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.time.Duration
import kotlin.time.Duration.Companion.seconds
import kotlin.time.DurationUnit
import kotlin.time.TimeSource

/**
 * Immutable point-in-time summary of progress and ETA.
 */
data class EtaSnapshot(
    val completed: Double,
    val total: Double,
    val remaining: Double,
    val progress: Double,
    val elapsedSeconds: Double,
    val etaSeconds: Double?,
    val speed: Double?,
    val isStalled: Boolean,
    val isFinished: Boolean,
    val etaFormatted: String
)

/**
 * Standalone, zero-dependency, empirically tuned progress & ETA estimator (SmartETA)
 * for Kotlin (Android, JVM, Compose Multiplatform, Kotlin/Native iOS, Kotlin/JS).
 *
 * Uses only the Kotlin standard library (`kotlin.math`, `kotlin.time`), locale-independent
 * formatting, O(1) memory, and exact 1:1 numerical parity with Python, TypeScript, Rust,
 * C#, Go, C/C++, and Java verified against `spec/test_vectors.json`.
 *
 * **Thread safety:** A single [SmartEta] instance is not thread-safe. Synchronize
 * concurrent access externally (e.g. via a Mutex or synchronized block).
 */
class SmartEta(
    total: Double,
    startTime: Double? = null,
    smoothness: Double = 0.0,
    minUpdateInterval: Double = 0.0,
    initial: Double = 0.0
) {
    /** Configured UI display smoothing in `[0.0, 1.0]`. */
    val smoothness: Double

    /** Configured minimum interval (seconds) between full recalculations. */
    val minUpdateInterval: Double

    /** Total work units. */
    var total: Double = 0.0
        private set

    /** Cumulative completed work units. */
    var completed: Double = 0.0
        private set

    /** Elapsed seconds since start. */
    var elapsedSeconds: Double = 0.0
        private set

    /** Estimated remaining seconds, or `null` if not yet available. */
    val etaSeconds: Double?
        get() = if (_etaSeconds.isNaN()) null else _etaSeconds

    /** Estimated effective speed (units/sec), or `null` if not yet available. */
    val estimatedSpeed: Double?
        get() = if (_estimatedSpeed.isNaN()) null else _estimatedSpeed

    /** Whether the task is currently stalled (near-zero throughput). */
    var isStalled: Boolean = false
        private set

    /** Remaining work units (`>= 0.0`). */
    val remaining: Double
        get() = max(total - completed, 0.0)

    /** Completion fraction in `[0.0, 1.0]`. */
    val progress: Double
        get() = if (total <= 0.0) 1.0 else (completed / total).coerceIn(0.0, 1.0)

    /** Whether completed work has reached total work. */
    val isFinished: Boolean
        get() = total <= 0.0 || completed >= total

    /** Current ETA as a [Duration], or `null` if unavailable or out of finite Duration range. */
    val etaDuration: Duration?
        get() {
            val s = _etaSeconds
            if (!s.isFinite() || s < 0.0) return null
            val d = s.seconds
            return if (d.isInfinite()) null else d
        }

    /** Whether the estimator is currently paused. */
    val isPaused: Boolean
        get() = !pausedAt.isNaN()

    private var _etaSeconds: Double = Double.NaN
    private var _estimatedSpeed: Double = Double.NaN

    private var originMark = TimeSource.Monotonic.markNow()
    private var initial: Double = 0.0
    private var startTime: Double = 0.0
    private var prevT: Double = 0.0
    private var prevC: Double = 0.0
    private var lastT: Double = 0.0
    private var baseEta: Double = Double.NaN
    private var pausedAt: Double = Double.NaN
    private var pausedTotal: Double = 0.0

    private var numF: Double = 0.0
    private var denF: Double = 0.0
    private var numM: Double = 0.0
    private var denM: Double = 0.0
    private var numS: Double = 0.0
    private var denS: Double = 0.0

    private var actNum: Double = 0.0
    private var actDen: Double = 0.0
    private var vActive: Double = 0.0

    private var volVar: Double = 0.04
    private var muLog: Double = 0.0
    private var xPrev: Double = Double.NaN
    private var cov1: Double = 0.02
    private var var1: Double = 0.05
    private var nAct: Double = 0.0

    private var cusumPos: Double = 0.0
    private var cusumNeg: Double = 0.0

    private var stallDur: Double = 0.0
    private var stallEmaNum: Double = 0.0
    private var stallEmaDen: Double = 0.0

    private var smoothTEnd: Double = Double.NaN

    private var lastActiveT: Double = 0.0
    private var burstCount: Double = 0.0
    private var burstIntervalEma: Double = 0.0
    private var burstIntervalVar: Double = 0.0

    private var lowFlowDur: Double = 0.0
    private var lowFlowC0: Double = 0.0
    private var lowFlowT0: Double = 0.0
    private var lowFlowVEma: Double = 0.0
    private var lowFlowVVar: Double = 0.0

    init {
        require(total.isFinite() && total >= 0.0) { "total must be finite and >= 0" }
        require(startTime == null || startTime.isFinite()) { "startTime must be finite" }
        require(smoothness.isFinite()) { "smoothness must be finite" }
        require(minUpdateInterval.isFinite() && minUpdateInterval >= 0.0) {
            "minUpdateInterval must be finite and >= 0"
        }
        require(initial.isFinite() && initial >= 0.0) { "initial must be finite and >= 0" }

        this.smoothness = normalizeZero(smoothness.coerceIn(0.0, 1.0))
        this.minUpdateInterval = normalizeZero(minUpdateInterval)
        initState(total, startTime ?: 0.0, initial)
    }

    /**
     * Atomically reset for a new task, preserving [smoothness] and [minUpdateInterval].
     * Throws [IllegalArgumentException] without mutating state if arguments are invalid.
     */
    fun reset(total: Double = this.total, startTime: Double? = null, initial: Double = 0.0) {
        require(total.isFinite() && total >= 0.0) { "total must be finite and >= 0" }
        require(startTime == null || startTime.isFinite()) { "startTime must be finite" }
        require(initial.isFinite() && initial >= 0.0) { "initial must be finite and >= 0" }
        initState(total, startTime ?: 0.0, initial)
    }

    private fun initState(total: Double, startTime: Double, initial: Double) {
        val tot = normalizeZero(total)
        val st = normalizeZero(startTime)
        val initC = normalizeZero(initial)

        this.originMark = TimeSource.Monotonic.markNow()
        this.total = tot
        this.initial = initC
        this.startTime = st
        this.prevT = st
        this.prevC = initC
        this.lastT = st
        this.pausedAt = Double.NaN
        this.pausedTotal = 0.0

        val finished = tot <= 0.0 || initC >= tot
        val initEta = if (finished) 0.0 else Double.NaN
        this.baseEta = initEta
        this._etaSeconds = initEta

        this.numF = 0.0; this.denF = 0.0
        this.numM = 0.0; this.denM = 0.0
        this.numS = 0.0; this.denS = 0.0

        this.actNum = 0.0; this.actDen = 0.0; this.vActive = 0.0

        this.volVar = 0.04
        this.muLog = 0.0
        this.xPrev = Double.NaN
        this.cov1 = 0.02
        this.var1 = 0.05
        this.nAct = 0.0

        this.cusumPos = 0.0; this.cusumNeg = 0.0

        this.stallDur = 0.0; this.stallEmaNum = 0.0; this.stallEmaDen = 0.0
        this.isStalled = false
        this.smoothTEnd = if (finished) st else Double.NaN

        this.lastActiveT = st
        this.burstCount = 0.0
        this.burstIntervalEma = 0.0
        this.burstIntervalVar = 0.0

        this.lowFlowDur = 0.0
        this.lowFlowC0 = initC
        this.lowFlowT0 = st
        this.lowFlowVEma = 0.0
        this.lowFlowVVar = 0.0

        this.completed = initC
        this.elapsedSeconds = 0.0
        this._estimatedSpeed = Double.NaN
    }

    /** Dynamically update [total] mid-run without resetting learned speed. */
    fun setTotal(total: Double): Double? {
        require(total.isFinite() && total >= 0.0) { "total must be finite and >= 0" }
        val tot = normalizeZero(total)
        this.total = tot

        if (tot <= 0.0 || completed >= tot) {
            isStalled = false
            baseEta = 0.0
            smoothTEnd = lastT
            _etaSeconds = 0.0
            return 0.0
        }

        if (!_estimatedSpeed.isNaN() && _estimatedSpeed > EPS) {
            val eta = (tot - completed) / _estimatedSpeed
            if (eta.isFinite()) {
                baseEta = eta
                smoothTEnd = lastT + eta
                _etaSeconds = eta
                return eta
            }
        }
        return etaSeconds
    }

    fun pause(timestamp: Double? = null) {
        if (!pausedAt.isNaN()) return
        val t = timestamp ?: nowSeconds()
        if (!t.isFinite()) return
        pausedAt = if (t >= lastT) t else lastT
    }

    fun resume(timestamp: Double? = null) {
        if (pausedAt.isNaN()) return
        val t = timestamp ?: nowSeconds()
        if (!t.isFinite()) return
        val pauseDur = max(t - pausedAt, 0.0)
        pausedTotal += pauseDur
        prevT += pauseDur
        lastT += pauseDur
        lastActiveT += pauseDur
        lowFlowT0 += pauseDur
        if (!smoothTEnd.isNaN()) smoothTEnd += pauseDur
        pausedAt = Double.NaN
    }

    fun predict(timestamp: Double? = null): Double? {
        if (isFinished) return 0.0
        if (_etaSeconds.isNaN()) return null
        if (!pausedAt.isNaN()) return _etaSeconds
        val t = timestamp ?: nowSeconds()
        if (!t.isFinite()) return _etaSeconds
        val dtSince = t - lastT
        return if (dtSince <= 0.0) _etaSeconds else max(_etaSeconds - dtSince, 0.0)
    }

    private fun nowSeconds(): Double =
        startTime + originMark.elapsedNow().toDouble(DurationUnit.SECONDS)

    /** Increment completed units by [delta] and return estimated remaining seconds. */
    fun advance(delta: Double, timestamp: Double? = null): Double? {
        if (!delta.isFinite()) return etaSeconds
        val d = if (delta > 0.0) delta else 0.0
        return update(completed + d, timestamp)
    }

    private fun applyDisplaySmoothing(rawEta: Double, timestamp: Double, dt: Double): Double {
        if (smoothness <= 0.0) return rawEta
        val tEndRaw = timestamp + rawEta
        if (smoothTEnd.isNaN()) {
            smoothTEnd = max(tEndRaw, timestamp)
            return rawEta
        }
        val tauDisp = 0.5 + 11.5 * (smoothness * smoothness)
        val alpha = 1.0 - exp(-dt / tauDisp)
        val nextEnd = max((1.0 - alpha) * smoothTEnd + alpha * tEndRaw, timestamp)
        smoothTEnd = nextEnd
        return nextEnd - timestamp
    }

    /**
     * Update with cumulative [completed] units and optional monotonic [timestamp] (seconds).
     * Non-finite inputs (`NaN` / `Infinity`) are safely ignored without corrupting state.
     */
    fun update(completed: Double, timestamp: Double? = null): Double? {
        if (!pausedAt.isNaN()) return etaSeconds
        val t = timestamp ?: nowSeconds()
        if (!completed.isFinite() || !t.isFinite()) return etaSeconds

        val c = normalizeZero(if (completed > this.completed) completed else this.completed)
        this.completed = c

        if (total <= 0.0 || c >= total) {
            if (t > lastT) lastT = t
            if (t > prevT) prevT = t
            prevC = c
            elapsedSeconds = max(lastT - startTime - pausedTotal, 0.0)
            isStalled = false
            smoothTEnd = lastT
            baseEta = 0.0
            _etaSeconds = 0.0
            return 0.0
        }

        if (t <= lastT) return etaSeconds

        val dt = t - prevT
        if (dt <= 0.0) return etaSeconds

        if (minUpdateInterval > 0.0 && dt < minUpdateInterval && !baseEta.isNaN()) {
            lastT = t
            elapsedSeconds = max(t - startTime - pausedTotal, 0.0)
            val fastEta = max(baseEta - dt, 0.0)
            _etaSeconds = fastEta
            return fastEta
        }

        val dc = c - prevC
        lastT = t
        prevT = t
        prevC = c
        elapsedSeconds = max(t - startTime - pausedTotal, 0.0)
        val rem = max(total - c, 0.0)

        if (elapsedSeconds <= 0.0) return etaSeconds

        val workDone = max(c - initial, 0.0)
        val vInst = dc / dt
        val vCum = if (workDone > 0.0) workDone / elapsedSeconds else 0.0

        // Bias-corrected continuous-time multi-scale EMAs.
        val df = exp(-dt / TAU_FAST)
        val dm = exp(-dt / TAU_MID)
        val ds = exp(-dt / TAU_SLOW)

        numF = df * numF + dc
        denF = df * denF + dt
        numM = dm * numM + dc
        denM = dm * denM + dt
        numS = ds * numS + dc
        denS = ds * denS + dt

        val vfRaw = if (denF > EPS) numF / denF else 0.0
        val vmRaw = if (denM > EPS) numM / denM else 0.0
        val vsRaw = if (denS > EPS) numS / denS else 0.0

        // Detect temporary stall / disconnect.
        val vRef = if (vActive > EPS) vActive else max(max(vCum, vmRaw), EPS)
        var rawStalled = dc <= 0.0 || vInst < 0.05 * vRef

        if (rawStalled && dc > 0.0) {
            if (lowFlowDur == 0.0) {
                lowFlowC0 = c - dc
                lowFlowT0 = t - dt
                lowFlowVEma = vInst
                lowFlowVVar = 0.0
            } else {
                val dvLf = ln(max(vInst, EPS) / max(lowFlowVEma, EPS))
                lowFlowVEma = 0.7 * lowFlowVEma + 0.3 * vInst
                lowFlowVVar = 0.7 * lowFlowVVar + 0.3 * min(dvLf * dvLf, 4.0)
            }
            lowFlowDur += dt
            if (lowFlowDur >= 5.0 && sqrt(max(lowFlowVVar, 0.0)) <= 0.28) {
                rawStalled = false
                val vTier = max((c - lowFlowC0) / max(t - lowFlowT0, dt), vInst)
                vActive = vTier
                actDen = min(actDen, lowFlowDur)
                actNum = vTier * actDen
                lowFlowDur = 0.0
            }
        } else {
            lowFlowDur = 0.0
        }

        val stalled = rawStalled
        isStalled = stalled

        val dsEma = exp(-dt / 50.0)
        stallEmaNum = dsEma * stallEmaNum + if (stalled) dt else 0.0
        stallEmaDen = dsEma * stallEmaDen + dt

        if (stalled) {
            stallDur += dt
        } else {
            val gap = t - lastActiveT
            if (stallDur > 0.0 && gap > dt * 1.5) {
                burstCount += 1.0
                if (burstCount == 1.0) {
                    burstIntervalEma = gap
                    burstIntervalVar = 0.0
                } else {
                    val diffG = gap - burstIntervalEma
                    burstIntervalEma = 0.7 * burstIntervalEma + 0.3 * gap
                    burstIntervalVar = 0.7 * burstIntervalVar + 0.3 * (diffG * diffG)
                }
            } else if (stallDur == 0.0) {
                burstCount = max(0.0, burstCount - 0.5)
            }

            val cvGapAct = sqrt(max(burstIntervalVar, 0.0)) / max(burstIntervalEma, EPS)
            val chunkedConfirmed = burstCount >= 3.0 && cvGapAct < 0.65

            val effDtAct = if (chunkedConfirmed && stallDur > 0.0) gap else dt
            lastActiveT = t
            stallDur = 0.0

            val da = exp(-effDtAct / 25.0)
            actNum = da * actNum + dc
            actDen = da * actDen + effDtAct
            vActive = actNum / actDen

            if (vInst > EPS && vsRaw > EPS && vCum > EPS) {
                val vObs = max(if (chunkedConfirmed) dc / effDtAct else vInst, EPS)
                val dev = ln(vObs / vsRaw)
                val cDec = exp(-dt / 60.0)
                val aV = 1.0 - cDec
                volVar = cDec * volVar + aV * min(dev * dev, 4.0)

                val xInst = ln(vObs)
                if (xPrev.isNaN()) {
                    muLog = xInst
                    xPrev = xInst
                } else {
                    val dPrev = xPrev - muLog
                    muLog = cDec * muLog + aV * xInst
                    val dCurr = xInst - muLog
                    var1 = cDec * var1 + aV * min(dCurr * dCurr, 5.0)
                    cov1 = cDec * cov1 + aV * (dPrev * dCurr).coerceIn(-2.0, 5.0)
                    xPrev = xInst
                    nAct += 1.0
                }

                val diffCum = ln(vObs / vCum).coerceIn(-2.0, 2.0)
                cusumPos = max(0.0, cDec * cusumPos + (diffCum - 0.15) * dt)
                cusumNeg = max(0.0, cDec * cusumNeg + (-diffCum - 0.15) * dt)
            }
        }

        val cvGap = sqrt(max(burstIntervalVar, 0.0)) / max(burstIntervalEma, EPS)
        val isChunkedMode = burstCount >= 3.0 &&
            cvGap < 0.65 &&
            stallDur <= 1.5 * max(burstIntervalEma, 2.0)

        if (vCum <= EPS) {
            smoothTEnd = Double.NaN
            baseEta = Double.NaN
            _etaSeconds = Double.NaN
            return null
        }

        val floorV = vCum * 0.03
        val vFast = max(vfRaw, floorV)
        val vMid = max(vmRaw, floorV)
        val vSlow = max(vsRaw, floorV)

        // Online lag-1 autocorrelation persistence.
        val shrink = nAct / (nAct + 12.0)
        val acf1 = (cov1 / max(var1, 0.02)).coerceIn(0.0, 0.95)
        val acfEff = (1.0 - shrink) * 0.55 + shrink * acf1
        val acfTrust = ((0.35 + ACF_GAIN * acfEff) / (0.35 + ACF_GAIN * 0.65)).coerceIn(0.2, 1.0)

        // Remaining horizon gate.
        val etaRough = rem / max(vMid, vCum * 0.25)
        val hShort = 1.0 / (1.0 + (etaRough / HORIZON_SCALE).pow(HORIZON_POWER))

        val vol = sqrt(max(volVar, 1e-4))
        val volTrust = 1.0 / (1.0 + VOL_DAMPING * vol)

        // Asymmetric regime-shift detector.
        val logMidCum = ln(vMid / vCum)
        val zSigned = logMidCum / (vol + 0.08)
        val normT = max(elapsedSeconds * 0.15 + 4.0, 1.0)
        val regScore: Double
        val regThresh: Double
        if (zSigned < 0.0) {
            regScore = abs(zSigned) + 0.5 * (cusumNeg / normT)
            regThresh = REGIME_NEG_THRESH
        } else {
            regScore = abs(zSigned) + 0.5 * (cusumPos / normT)
            regThresh = REGIME_POS_THRESH
        }

        val xReg = ((regScore - regThresh) * REGIME_SLOPE).coerceIn(-12.0, 12.0)
        val rShift = 1.0 / (1.0 + exp(-xReg))

        // Physics-bounded early slow-start ramp gate.
        val earlyDecay = exp(-elapsedSeconds / RAMP_TAU)
        val rampRatio = max(0.0, ln(vFast / vCum))
        val rampGate = 1.0 - exp(-RAMP_GAIN * earlyDecay * rampRatio)

        val wFast = W_FAST_MAX *
            (0.20 + 0.80 * max(hShort, rampGate)) *
            volTrust *
            acfTrust *
            (0.5 + 0.5 * rShift) +
            0.85 * rampGate
        val wMid = W_MID_BASE *
            (0.35 + 0.65 * hShort + 0.9 * rShift) *
            (0.4 + 0.6 * volTrust) *
            (0.4 + 0.6 * acfTrust)
        val wSlow = W_SLOW_BASE * (1.0 - 0.5 * hShort) * (1.0 - 0.35 * rShift) * (1.0 - 0.7 * rampGate)
        val wCum = max(
            0.02,
            (1.0 - hShort) *
                (1.0 - 0.85 * rShift) *
                (1.0 - 0.90 * rampGate) *
                (0.6 + 0.8 * (1.0 - acfTrust * volTrust))
        )

        val wSum = wFast + wMid + wSlow + wCum
        var vPred = (wFast * vFast + wMid * vMid + wSlow * vSlow + wCum * vCum) / wSum
        vPred *= exp(min(JENSEN_BOOST * volVar, 0.30))

        val rawEta: Double
        if (stalled && vActive > EPS && !isChunkedMode) {
            val stallFrac = stallEmaNum / max(stallEmaDen, EPS)
            val vActEff = vActive * max(1.0 - STALL_DUTY_WEIGHT * stallFrac, 0.20)
            val vEff = max(0.5 * vPred + 0.5 * vActEff, floorV)
            val remStall = (STALL_ALPHA + stallDur) / max(STALL_BETA - 1.0, 0.25)
            _estimatedSpeed = vEff
            rawEta = (rem / vEff) + remStall
        } else if (isChunkedMode) {
            val vChunk = max(0.5 * vCum + 0.3 * vSlow + 0.2 * vMid, floorV)
            _estimatedSpeed = vChunk
            rawEta = rem / vChunk
        } else {
            if (vPred <= EPS) {
                smoothTEnd = Double.NaN
                baseEta = Double.NaN
                _etaSeconds = Double.NaN
                _estimatedSpeed = Double.NaN
                return null
            }
            _estimatedSpeed = vPred
            rawEta = rem / vPred
        }

        if (!rawEta.isFinite()) {
            smoothTEnd = Double.NaN
            baseEta = Double.NaN
            _etaSeconds = Double.NaN
            return null
        }

        val etaOut = applyDisplaySmoothing(rawEta, t, dt)
        baseEta = etaOut
        _etaSeconds = etaOut
        return etaOut
    }

    /** Return an immutable [EtaSnapshot] of current progress & ETA. */
    fun snapshot(): EtaSnapshot = EtaSnapshot(
        completed = completed,
        total = total,
        remaining = remaining,
        progress = progress,
        elapsedSeconds = elapsedSeconds,
        etaSeconds = etaSeconds,
        speed = estimatedSpeed,
        isStalled = isStalled,
        isFinished = isFinished,
        etaFormatted = formatEta()
    )

    /** Format current ETA (locale-independent, exact 1:1 parity across all languages). */
    fun formatEta(): String = formatEta(etaSeconds)

    /** Format current estimated speed (locale-independent, e.g. `"42.5 MB/s"`). */
    fun formatSpeed(unit: String = "B"): String = formatSpeed(estimatedSpeed, unit)

    override fun toString(): String = "SmartEta(${formatOneDecimal(progress * 100.0)}%, eta=${formatEta()})"

    companion object {
        private const val EPS = 1e-9
        private const val MAX_FORMATTABLE_SECS = 9007199254740992.0 // 2^53
        private val BYTE_SUFFIXES = arrayOf("B/s", "KB/s", "MB/s", "GB/s", "TB/s")

        // Empirically tuned constants (exact 1:1 parity across all languages).
        private const val TAU_FAST = 0.8093
        private const val TAU_MID = 21.8106
        private const val TAU_SLOW = 45.0
        private const val HORIZON_SCALE = 52.0505
        private const val HORIZON_POWER = 1.4178
        private const val RAMP_TAU = 22.9202
        private const val RAMP_GAIN = 4.0
        private const val VOL_DAMPING = 0.6897
        private const val ACF_GAIN = 1.2597
        private const val REGIME_NEG_THRESH = 1.6761
        private const val REGIME_POS_THRESH = 1.3201
        private const val REGIME_SLOPE = 1.2563
        private const val W_FAST_MAX = 0.9167
        private const val W_MID_BASE = 0.1446
        private const val W_SLOW_BASE = 0.2148
        private const val STALL_ALPHA = 3.0545
        private const val STALL_BETA = 2.1296
        private const val STALL_DUTY_WEIGHT = 0.2832
        private const val JENSEN_BOOST = 0.0384

        /** Format a remaining-time duration (seconds) into a human-readable string. */
        fun formatEta(seconds: Double?): String {
            if (seconds == null || !seconds.isFinite()) return "--:--"
            val clamped = if (seconds <= 0.0) 0.0 else seconds
            if (clamped >= MAX_FORMATTABLE_SECS) return "--:--"
            val sec = floor(clamped + 0.5).toLong()
            if (sec < 60L) return "${sec}s"
            val mins = sec / 60L
            val remS = sec % 60L
            if (mins < 60L) return "${mins}m ${pad2(remS)}s"
            val hrs = mins / 60L
            val remM = mins % 60L
            if (hrs < 24L) return "${hrs}h ${pad2(remM)}m"
            val days = hrs / 24L
            val remH = hrs % 24L
            return "${days}d ${pad2(remH)}h"
        }

        /** Format a speed value into a human-readable, locale-independent string. */
        fun formatSpeed(speed: Double?, unit: String = "B"): String {
            val u = if (unit.isEmpty()) "B" else unit
            if (speed == null || !speed.isFinite()) return "-- $u/s"
            var value = if (speed <= 0.0) 0.0 else speed
            if (u == "B") {
                var idx = 0
                while (value >= 1024.0 && idx < BYTE_SUFFIXES.lastIndex) {
                    value /= 1024.0
                    idx++
                }
                return "${formatOneDecimal(value)} ${BYTE_SUFFIXES[idx]}"
            }
            return "${formatOneDecimal(value)} $u/s"
        }

        private fun pad2(v: Long): String = if (v < 10L) "0$v" else v.toString()

        private fun formatOneDecimal(value: Double): String {
            val clamped = if (value <= 0.0) 0.0 else value
            if (clamped < 1e17) {
                val tenths = floor(clamped * 10.0 + 0.5).toLong()
                return "${tenths / 10L}.${tenths % 10L}"
            }
            return clamped.toString()
        }

        private fun normalizeZero(x: Double): Double = if (x == 0.0) 0.0 else x
    }
}
