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

private fun formatPctOneDecimal(fraction: Double): String {
    val pct = fraction * 100.0
    val clamped = if (pct <= 0.0) 0.0 else pct
    if (clamped < 1e17) {
        val tenths = floor(clamped * 10.0 + 0.5).toLong()
        return "${tenths / 10L}.${tenths % 10L}"
    }
    return clamped.toString()
}

/**
 * Zero-dependency O(K) online ETA estimator for K simultaneous cost factors.
 *
 * Designed for transfers and workloads driven by K simultaneous cost factors,
 * such as `[bytes, files]` or `[textBytes, binaryBytes, mediaBytes]`, where 1D
 * estimators fail when the workload mix changes mid-flight.
 *
 * Algorithm: Streak-CUSUM Adaptive Exponentiated Gradient in O(K) time and memory
 * with zero matrices, zero linear solvers, and built-in stall/regime-shift handling.
 * Pure Kotlin Multiplatform (uses only `kotlin.math` and `kotlin.time`).
 *
 * **Thread safety:** A single [MultiFactorEta] instance is not thread-safe. Synchronize
 * concurrent access externally if shared across threads.
 */
class MultiFactorEta(
    totals: DoubleArray,
    val smoothness: Double = 0.0,
    initial: DoubleArray? = null,
    startTime: Double? = null
) {
    private var _totals: DoubleArray = DoubleArray(0)
    private var k: Int = 0
    private var originMark = TimeSource.Monotonic.markNow()
    private var startTimeSec: Double = 0.0
    private var lastT: Double = 0.0
    private var _completed: DoubleArray = DoubleArray(0)
    private var prevU: DoubleArray = DoubleArray(0)
    private var alpha: DoubleArray = DoubleArray(0)
    private var dimObs: DoubleArray = DoubleArray(0)
    private var initialized: Boolean = false
    private var activeTime: Double = 0.0
    private var stallTime: Double = 0.0
    private var cusumPos: Double = 0.0
    private var cusumNeg: Double = 0.0
    private var dispEta: Double = Double.NaN
    private var rawEta: Double = Double.NaN
    private var _isDone: Boolean = false
    private var _isStalled: Boolean = false
    private var pausedAt: Double = Double.NaN
    private var pausedTotal: Double = 0.0

    /** Estimated remaining seconds, or `null` if not yet available. */
    val etaSeconds: Double?
        get() = if (dispEta.isNaN()) null else dispEta

    /** Mean completion fraction across all dimensions in `[0.0, 1.0]`. */
    val progress: Double
        get() {
            var sum = 0.0
            for (j in 0 until k) {
                sum += _completed[j] / _totals[j]
            }
            return sum / k
        }

    /** Whether all dimensions have reached their totals. */
    val isDone: Boolean
        get() = _isDone

    /** Whether the estimator clock is currently paused. */
    val isPaused: Boolean
        get() = !pausedAt.isNaN()

    /** Whether throughput has been near-zero past the stall threshold. */
    val isStalled: Boolean
        get() = _isStalled

    /** Active elapsed seconds since start. */
    val elapsed: Double
        get() = max(lastT - startTimeSec, 0.0)

    /** Number of tracked cost dimensions K. */
    val dimensionCount: Int
        get() = k

    /** Current estimated total seconds per full dimension (alpha vector). */
    val weights: DoubleArray
        get() = alpha.copyOf()

    /** Current completed values per dimension. */
    val completed: DoubleArray
        get() = _completed.copyOf()

    /** Current total values per dimension. */
    val totals: DoubleArray
        get() = _totals.copyOf()

    init {
        val parsedTotals = validateTotals(totals)
        require(smoothness.isFinite() && smoothness in 0.0..1.0) {
            "smoothness must be in [0.0, 1.0], got $smoothness"
        }
        val initVals = validateInitial(initial, parsedTotals.size)
        require(startTime == null || startTime.isFinite()) {
            "startTime must be finite, got $startTime"
        }
        _totals = parsedTotals
        k = parsedTotals.size
        initState(initVals, startTime ?: 0.0)
    }

    private fun initState(initVals: DoubleArray, now: Double) {
        originMark = TimeSource.Monotonic.markNow()
        startTimeSec = now
        lastT = now
        _completed = DoubleArray(k)
        prevU = DoubleArray(k)
        alpha = DoubleArray(k)
        dimObs = DoubleArray(k)
        var allDone = true
        for (j in 0 until k) {
            _completed[j] = min(initVals[j], _totals[j])
            prevU[j] = _completed[j] / _totals[j]
            alpha[j] = 10.0
            dimObs[j] = 0.0
            if (_completed[j] < _totals[j]) {
                allDone = false
            }
        }
        initialized = false
        activeTime = 0.0
        stallTime = 0.0
        cusumPos = 0.0
        cusumNeg = 0.0
        _isDone = allDone
        dispEta = if (allDone) 0.0 else Double.NaN
        rawEta = if (allDone) 0.0 else Double.NaN
        _isStalled = false
        pausedAt = Double.NaN
        pausedTotal = 0.0
    }

    private fun nowSeconds(): Double =
        startTimeSec + originMark.elapsedNow().toDouble(DurationUnit.SECONDS)

    private fun effectiveTime(timestamp: Double?): Double {
        val rawT = timestamp ?: nowSeconds()
        require(rawT.isFinite()) { "timestamp must be finite, got $timestamp" }
        return if (!pausedAt.isNaN()) pausedAt - pausedTotal else rawT - pausedTotal
    }

    /** Pause the estimator clock without inflating ETA. */
    fun pause(timestamp: Double? = null) {
        if (!pausedAt.isNaN()) return
        val rawT = timestamp ?: nowSeconds()
        require(rawT.isFinite()) { "timestamp must be finite, got $timestamp" }
        pausedAt = rawT
    }

    /** Resume the estimator clock after [pause]. */
    fun resume(timestamp: Double? = null) {
        if (pausedAt.isNaN()) return
        val rawT = timestamp ?: nowSeconds()
        require(rawT.isFinite()) { "timestamp must be finite, got $timestamp" }
        if (rawT > pausedAt) {
            pausedTotal += rawT - pausedAt
        }
        pausedAt = Double.NaN
    }

    /** Update per-dimension totals dynamically mid-flight. */
    fun setTotals(totals: DoubleArray) {
        require(totals.size == k) {
            "totals length (${totals.size}) must match dimension count ($k)"
        }
        val parsed = DoubleArray(k)
        for (j in 0 until k) {
            parsed[j] = validateFinitePos(totals[j], "total")
        }
        var allDone = true
        for (j in 0 until k) {
            val scaleRatio = parsed[j] / _totals[j]
            alpha[j] = min(max(alpha[j] * scaleRatio, MIN_ALPHA), MAX_ALPHA)
            _totals[j] = parsed[j]
            prevU[j] = min(_completed[j] / _totals[j], 1.0)
            if (_completed[j] < _totals[j]) {
                allDone = false
            }
        }
        _isDone = allDone
        if (_isDone) {
            rawEta = 0.0
            dispEta = 0.0
        }
    }

    /** Reset estimator state for a fresh run. */
    fun reset(
        totals: DoubleArray? = null,
        initial: DoubleArray? = null,
        startTime: Double? = null
    ) {
        val nextTotals = if (totals != null) validateTotals(totals) else _totals
        val initVals = validateInitial(initial, nextTotals.size)
        require(startTime == null || startTime.isFinite()) {
            "startTime must be finite, got $startTime"
        }
        _totals = nextTotals
        k = nextTotals.size
        initState(initVals, startTime ?: 0.0)
    }

    /** Update with cumulative completed amounts for each dimension and return ETA in seconds. */
    fun update(completed: DoubleArray, timestamp: Double? = null): Double? {
        require(completed.size == k) {
            "completed length (${completed.size}) must match dimension count ($k)"
        }
        val vals = DoubleArray(k)
        for (j in 0 until k) {
            vals[j] = validateFiniteNonNeg(completed[j], "completed")
        }
        val t = effectiveTime(timestamp)

        var allDone = true
        val u = DoubleArray(k)
        for (j in 0 until k) {
            if (vals[j] > _completed[j]) {
                _completed[j] = min(vals[j], _totals[j])
            }
            u[j] = min(_completed[j] / _totals[j], 1.0)
            if (_completed[j] < _totals[j]) {
                allDone = false
            }
        }

        if (allDone) {
            prevU = u
            lastT = max(lastT, t)
            _isDone = true
            _isStalled = false
            rawEta = 0.0
            dispEta = 0.0
            return 0.0
        }

        val dt = t - lastT
        if (dt <= 0.0) {
            prevU = u
            return etaSeconds
        }

        val du = DoubleArray(k)
        var duSum = 0.0
        for (j in 0 until k) {
            du[j] = max(u[j] - prevU[j], 0.0)
            duSum += du[j]
        }
        lastT = t
        prevU = u

        if (duSum <= 1e-12) {
            stallTime += dt
            _isStalled = stallTime >= STALL_THRESHOLD
        } else {
            activeTime += dt
            stallTime = 0.0
            _isStalled = false
            if (!initialized) {
                val initA = min(max(dt / duSum, MIN_ALPHA), MAX_ALPHA)
                for (j in 0 until k) {
                    alpha[j] = initA
                }
                initialized = true
            }

            var predSum = 0.0
            for (j in 0 until k) {
                predSum += alpha[j] * du[j]
            }
            val predDt = max(predSum, 1e-9)
            val rawLogErr = ln(dt / predDt)

            val clippedLr = max(-RAW_LR_CLIP, min(RAW_LR_CLIP, rawLogErr))
            if (clippedLr > CUSUM_THRESH) {
                cusumPos = min(CUSUM_CAP, cusumPos + clippedLr - CUSUM_DRIFT)
                cusumNeg *= STREAK_DECAY
            } else if (clippedLr < -CUSUM_THRESH) {
                cusumNeg = min(CUSUM_CAP, cusumNeg - clippedLr - CUSUM_DRIFT)
                cusumPos *= STREAK_DECAY
            } else {
                cusumPos *= STREAK_DECAY
                cusumNeg *= STREAK_DECAY
            }

            val shift = min(1.0, max(cusumPos, cusumNeg) / CUSUM_SCALE)
            val clipVal = BASE_ERR_CLIP + SHIFT_ERR_CLIP * shift
            val logErr = max(-clipVal, min(clipVal, rawLogErr))
            val lr = BASE_LR + (MAX_LR - BASE_LR) * shift

            for (j in 0 until k) {
                val predShare = (alpha[j] * du[j]) / predDt
                val duShare = du[j] / duSum
                val share = PRED_SHARE_W * predShare + DU_SHARE_W * duShare
                val freshMult = 1.0 + (FRESH_BOOST - 1.0) / (1.0 + dimObs[j] * FRESH_DECAY)
                val step = max(-STEP_CLIP, min(STEP_CLIP, lr * logErr * share * freshMult))
                alpha[j] = min(max(alpha[j] * exp(step), MIN_ALPHA), MAX_ALPHA)
                dimObs[j] += du[j]
            }
        }

        if (!initialized) return null

        var raw = 0.0
        for (j in 0 until k) {
            raw += alpha[j] * max(1.0 - u[j], 0.0)
        }
        val elapsedNow = t - startTimeSec
        if (stallTime > 0.0 && activeTime > 0.5 && elapsedNow > 0.0) {
            val duty = max(activeTime / elapsedNow, MIN_DUTY)
            raw /= duty
        }

        rawEta = raw
        if (smoothness > 0.0 && !dispEta.isNaN()) {
            val expected = max(dispEta - dt, 0.0)
            val tauDisp = 1.5 + 8.0 * smoothness
            val aDisp = 1.0 - exp(-dt / tauDisp)
            dispEta = expected + aDisp * (raw - expected)
        } else {
            dispEta = raw
        }

        return dispEta
    }

    /** Advance each dimension by delta amounts and return ETA in seconds. */
    fun advance(deltas: DoubleArray, timestamp: Double? = null): Double? {
        require(deltas.size == k) {
            "deltas length (${deltas.size}) must match dimension count ($k)"
        }
        val next = DoubleArray(k)
        for (j in 0 until k) {
            next[j] = _completed[j] + validateFiniteNonNeg(deltas[j], "delta")
        }
        return update(next, timestamp)
    }

    /** Side-effect-free ETA query for high-frequency UI render loops. */
    fun predict(timestamp: Double? = null): Double? {
        if (_isDone) return 0.0
        if (!initialized || dispEta.isNaN()) return null
        val t = effectiveTime(timestamp)
        val dt = max(t - lastT, 0.0)
        return max(dispEta - dt, 0.0)
    }

    /** Format current ETA using the standard smart-eta formatter. */
    fun formatEta(): String = SmartEta.formatEta(etaSeconds)

    override fun toString(): String =
        "MultiFactorEta(${formatPctOneDecimal(progress)}%, eta=${formatEta()})"

    companion object {
        // Core tuned constants (exact 1:1 parity across all language ports).
        private const val BASE_LR = 0.35
        private const val MAX_LR = 0.85
        private const val FRESH_BOOST = 2.2
        private const val FRESH_DECAY = 25.0
        private const val STREAK_DECAY = 0.45
        private const val CUSUM_THRESH = 0.20
        private const val CUSUM_DRIFT = 0.18
        private const val CUSUM_SCALE = 1.4
        private const val CUSUM_CAP = 4.0
        private const val RAW_LR_CLIP = 1.2
        private const val BASE_ERR_CLIP = 0.45
        private const val SHIFT_ERR_CLIP = 0.95
        private const val STEP_CLIP = 1.2
        private const val PRED_SHARE_W = 0.65
        private const val DU_SHARE_W = 0.35
        private const val MIN_ALPHA = 1e-6
        private const val MAX_ALPHA = 1e8
        private const val STALL_THRESHOLD = 2.0
        private const val MIN_DUTY = 0.25

        private fun validateFinitePos(v: Double, name: String): Double {
            require(v.isFinite() && v > 0.0) { "$name must be finite and > 0, got $v" }
            return v
        }

        private fun validateFiniteNonNeg(v: Double, name: String): Double {
            require(v.isFinite() && v >= 0.0) { "$name must be finite and >= 0, got $v" }
            return v
        }

        private fun validateTotals(totals: DoubleArray): DoubleArray {
            require(totals.isNotEmpty()) { "totals must contain at least one dimension" }
            val out = DoubleArray(totals.size)
            for (j in totals.indices) {
                out[j] = validateFinitePos(totals[j], "total")
            }
            return out
        }

        private fun validateInitial(initial: DoubleArray?, dim: Int): DoubleArray {
            val out = DoubleArray(dim)
            if (initial != null) {
                require(initial.size == dim) {
                    "initial length (${initial.size}) must match totals length ($dim)"
                }
                for (j in 0 until dim) {
                    out[j] = validateFiniteNonNeg(initial[j], "initial")
                }
            }
            return out
        }
    }
}

/**
 * Zero-dependency ETA estimator for multi-stage pipelines and ML epochs
 * (Consistency-Gated Empirical Bayes).
 *
 * Combines per-stage [SmartEta] (handling stalls, bursts, and speed drops inside
 * the active stage) with consistency-gated Empirical Bayes scaling for future stages:
 * - When priors are estimated seconds (`priorsAreSeconds = true`), scales future
 *   stages by the observed hardware speed factor when completed stages agree, and
 *   automatically shrinks back toward stage priors when stages have uncorrelated
 *   bottlenecks.
 * - When priors are relative weights (`priorsAreSeconds = false`, e.g. ML epochs),
 *   detects slow stage-0 JIT/cache warmup (>1.5x slower than stage 1) and adapts
 *   via recency-weighted EMA.
 *
 * Pure Kotlin Multiplatform (uses only `kotlin.math` and `kotlin.time`).
 *
 * **Thread safety:** A single [StageEta] instance is not thread-safe. Synchronize
 * concurrent access externally if shared across threads.
 */
class StageEta(
    priors: DoubleArray,
    val priorsAreSeconds: Boolean = false,
    val smoothness: Double = 0.0,
    startTime: Double? = null
) {
    private val _priors: DoubleArray
    private val m: Int
    private val originMark = TimeSource.Monotonic.markNow()
    private val clockBase: Double

    private var activeIdx: Int = -1
    private var activeEta: SmartEta? = null
    private var activeStartT: Double = 0.0
    private val stageCompleted: BooleanArray
    private val _stageDurations: Array<Double?>
    private val completedRatios: DoubleArray
    private var completedRatioCount: Int = 0
    private var dispEta: Double = Double.NaN
    private var lastT: Double
    private var pausedAt: Double = Double.NaN
    private var pausedTotal: Double = 0.0

    /** Estimated total remaining pipeline seconds, or `null` if not yet available. */
    val etaSeconds: Double?
        get() = if (dispEta.isNaN()) null else dispEta

    /** Estimated remaining seconds for the currently active stage, or `null`. */
    val stageEtaSeconds: Double?
        get() = activeEta?.etaSeconds

    /** Currently active stage index, or `-1` if none is active. */
    val stageIndex: Int
        get() = activeIdx

    /** Total number of stages in this pipeline. */
    val stageCount: Int
        get() = m

    /** Prior-weighted pipeline completion fraction in `[0.0, 1.0]`. */
    val progress: Double
        get() {
            var totalW = 0.0
            var doneW = 0.0
            for (j in 0 until m) {
                totalW += _priors[j]
                if (stageCompleted[j]) {
                    doneW += _priors[j]
                } else if (j == activeIdx) {
                    val cur = activeEta
                    if (cur != null) {
                        doneW += _priors[j] * cur.progress
                    }
                }
            }
            return (doneW / totalW).coerceIn(0.0, 1.0)
        }

    /** Whether all stages have completed. */
    val isDone: Boolean
        get() {
            for (j in 0 until m) {
                if (!stageCompleted[j]) return false
            }
            return true
        }

    /** Whether the pipeline clock is currently paused. */
    val isPaused: Boolean
        get() = !pausedAt.isNaN()

    /** Recorded actual duration (seconds) of each completed stage, or `null` if unfinished. */
    val stageDurations: List<Double?>
        get() = _stageDurations.toList()

    init {
        require(priors.isNotEmpty()) { "priors must contain at least one stage" }
        val parsed = DoubleArray(priors.size)
        for (j in priors.indices) {
            val v = priors[j]
            require(v.isFinite() && v > 0.0) { "each prior must be finite and > 0, got $v" }
            parsed[j] = v
        }
        require(smoothness.isFinite() && smoothness in 0.0..1.0) {
            "smoothness must be in [0.0, 1.0], got $smoothness"
        }
        require(startTime == null || startTime.isFinite()) {
            "startTime must be finite, got $startTime"
        }

        _priors = parsed
        m = parsed.size
        clockBase = startTime ?: 0.0
        stageCompleted = BooleanArray(m)
        _stageDurations = arrayOfNulls(m)
        completedRatios = DoubleArray(m)
        lastT = startTime ?: Double.NaN
    }

    private fun nowSeconds(): Double =
        clockBase + originMark.elapsedNow().toDouble(DurationUnit.SECONDS)

    private fun effectiveTime(timestamp: Double?): Double {
        val rawT = timestamp ?: nowSeconds()
        require(rawT.isFinite()) { "timestamp must be finite, got $timestamp" }
        return if (!pausedAt.isNaN()) pausedAt - pausedTotal else rawT - pausedTotal
    }

    /** Pause the pipeline clock without inflating ETA. */
    fun pause(timestamp: Double? = null) {
        if (!pausedAt.isNaN()) return
        val rawT = timestamp ?: nowSeconds()
        require(rawT.isFinite()) { "timestamp must be finite, got $timestamp" }
        pausedAt = rawT
    }

    /** Resume the pipeline clock after [pause]. */
    fun resume(timestamp: Double? = null) {
        if (pausedAt.isNaN()) return
        val rawT = timestamp ?: nowSeconds()
        require(rawT.isFinite()) { "timestamp must be finite, got $timestamp" }
        if (rawT > pausedAt) {
            pausedTotal += rawT - pausedAt
        }
        pausedAt = Double.NaN
    }

    /** Mark the currently active stage as complete and record its duration. */
    fun finishStage(timestamp: Double? = null) {
        if (activeIdx < 0 || activeEta == null) return
        finishStageAtEffectiveTime(effectiveTime(timestamp))
    }

    private fun finishStageAtEffectiveTime(t: Double) {
        val dur = max(t - activeStartT, 0.0)
        val idx = activeIdx
        if (!stageCompleted[idx]) {
            stageCompleted[idx] = true
            _stageDurations[idx] = dur
            if (dur > 0.0) {
                completedRatios[completedRatioCount++] = dur / _priors[idx]
            }
        }
        activeEta = null
        activeIdx = -1
        lastT = t
        if (isDone) {
            dispEta = 0.0
        }
    }

    /** Start stage [index] with its work [total] (auto-finishes previous active stage). */
    fun startStage(
        index: Int,
        total: Double,
        initial: Double = 0.0,
        timestamp: Double? = null
    ) {
        require(index in 0 until m) { "stage index must be in [0, ${m - 1}], got $index" }
        val t = effectiveTime(timestamp)
        val nextEta = SmartEta(
            total = total,
            startTime = t,
            smoothness = 0.0,
            initial = initial
        )
        if (activeIdx >= 0 && activeEta != null) {
            finishStageAtEffectiveTime(t)
        }
        activeIdx = index
        activeStartT = t
        activeEta = nextEta
        lastT = t
    }

    /** Dynamically update total work of the currently active stage. */
    fun setStageTotal(total: Double) {
        val cur = activeEta ?: throw IllegalStateException("no active stage; call startStage() first")
        cur.setTotal(total)
    }

    private fun computeFutureEta(curEl: Double, curFrac: Double, curRem: Double): Double {
        var remPriors = 0.0
        for (j in 0 until m) {
            if (j != activeIdx && !stageCompleted[j]) {
                remPriors += _priors[j]
            }
        }
        if (remPriors <= 0.0) return 0.0

        val curP = _priors[activeIdx]
        val curRatio = (curEl + curRem) / curP

        if (priorsAreSeconds) {
            val n = completedRatioCount
            val includeCur = curFrac > CUR_STAGE_FRAC_SEC
            val totalN = n + if (includeCur) 1 else 0
            val scale = if (totalN == 0) {
                1.0
            } else {
                val logVals = DoubleArray(totalN)
                val weights = DoubleArray(totalN)
                var wTot = 0.0
                var wLogSum = 0.0
                for (j in 0 until n) {
                    val lv = ln(max(completedRatios[j], MIN_RATIO))
                    logVals[j] = lv
                    weights[j] = 1.0
                    wTot += 1.0
                    wLogSum += lv
                }
                if (includeCur) {
                    val lv = ln(max(curRatio, MIN_RATIO))
                    val w = min(1.0, curFrac * CUR_STAGE_WEIGHT_MULT)
                    logVals[n] = lv
                    weights[n] = w
                    wTot += w
                    wLogSum += w * lv
                }
                val logMean = wLogSum / wTot
                val effKappa = if (totalN >= 2) {
                    var varSum = 0.0
                    for (j in 0 until totalN) {
                        val diff = logVals[j] - logMean
                        varSum += weights[j] * diff * diff
                    }
                    val variance = varSum / wTot
                    MULTI_KAPPA_BASE + MULTI_KAPPA_VAR_MULT * variance
                } else {
                    SINGLE_KAPPA_BASE + SINGLE_KAPPA_LOG_MULT * abs(logMean)
                }
                exp((wTot * logMean) / (wTot + effKappa))
            }
            return remPriors * scale
        }

        // Relative weights mode (no prior seconds, e.g. ML epochs).
        val scale = if (completedRatioCount == 0) {
            curRatio
        } else {
            var emaR = completedRatios[0]
            for (j in 1 until completedRatioCount) {
                val r = completedRatios[j]
                emaR = if (j == 1 && completedRatios[0] > WARMUP_RATIO * r) {
                    r
                } else {
                    (1.0 - EMA_ALPHA) * emaR + EMA_ALPHA * r
                }
            }

            if (completedRatioCount == 1 &&
                curFrac > WARMUP_LIVE_FRAC &&
                completedRatios[0] > WARMUP_RATIO * curRatio
            ) {
                val wCur = min(WARMUP_LIVE_CAP, curFrac * WARMUP_LIVE_MULT)
                (1.0 - wCur) * emaR + wCur * curRatio
            } else if (curFrac > WEIGHT_CUR_FRAC) {
                val wCur = WEIGHT_CUR_MULT * curFrac
                (1.0 - wCur) * emaR + wCur * curRatio
            } else {
                emaR
            }
        }
        return remPriors * scale
    }

    /** Update active stage progress and return total pipeline ETA in seconds. */
    fun update(completed: Double, timestamp: Double? = null): Double? {
        val cur = activeEta
        if (cur == null || activeIdx < 0) {
            throw IllegalStateException("no active stage; call startStage() first")
        }
        val t = effectiveTime(timestamp)
        val dt = if (lastT.isNaN()) 0.0 else t - lastT
        lastT = t

        val curRem = cur.update(completed, t) ?: return etaSeconds
        val curEl = max(t - activeStartT, 0.0)
        val curFrac = cur.progress
        val futureEta = computeFutureEta(curEl, curFrac, curRem)
        val rawEta = curRem + futureEta

        if (smoothness > 0.0 && !dispEta.isNaN() && dt > 0.0) {
            val expected = max(dispEta - dt, 0.0)
            val tauDisp = 1.0 + 6.0 * smoothness
            val aDisp = 1.0 - exp(-dt / tauDisp)
            dispEta = expected + aDisp * (rawEta - expected)
        } else {
            dispEta = rawEta
        }

        return dispEta
    }

    /** Advance active stage progress by [delta] and return total pipeline ETA. */
    fun advance(delta: Double, timestamp: Double? = null): Double? {
        val cur = activeEta ?: throw IllegalStateException("no active stage; call startStage() first")
        return update(cur.completed + delta, timestamp)
    }

    /** Side-effect-free pipeline ETA query for high-frequency UI render loops. */
    fun predict(timestamp: Double? = null): Double? {
        if (isDone) return 0.0
        val cur = activeEta
        if (cur == null || activeIdx < 0) return etaSeconds
        val t = effectiveTime(timestamp)
        val curRem = cur.predict(t) ?: return etaSeconds
        val curEl = max(t - activeStartT, 0.0)
        val curFrac = cur.progress
        return curRem + computeFutureEta(curEl, curFrac, curRem)
    }

    /** Format current total pipeline ETA using the standard smart-eta formatter. */
    fun formatEta(): String = SmartEta.formatEta(etaSeconds)

    override fun toString(): String =
        "StageEta(stage=$activeIdx/$m, ${formatPctOneDecimal(progress)}%, eta=${formatEta()})"

    companion object {
        // Core tuned constants (exact 1:1 parity across all language ports).
        private const val MIN_RATIO = 1e-4
        private const val CUR_STAGE_FRAC_SEC = 0.12
        private const val CUR_STAGE_WEIGHT_MULT = 1.15
        private const val MULTI_KAPPA_BASE = 0.12
        private const val MULTI_KAPPA_VAR_MULT = 3.5
        private const val SINGLE_KAPPA_BASE = 0.45
        private const val SINGLE_KAPPA_LOG_MULT = 0.35
        private const val WARMUP_RATIO = 1.5
        private const val EMA_ALPHA = 0.45
        private const val WARMUP_LIVE_FRAC = 0.25
        private const val WARMUP_LIVE_MULT = 1.2
        private const val WARMUP_LIVE_CAP = 0.85
        private const val WEIGHT_CUR_FRAC = 0.20
        private const val WEIGHT_CUR_MULT = 0.30
    }
}
