package io.smarteta;

import java.util.Locale;
import java.util.Objects;

/**
 * Standalone, zero-dependency, empirically tuned progress and ETA estimator (SmartETA)
 * for Java 8+ and Android (API 21+, no core library desugaring required).
 *
 * <p>Maintains O(1) memory, sub-microsecond updates, locale-independent formatting
 * (always using {@link Locale#ROOT} with '.' decimal separator), and exact 1:1 numerical
 * parity with the Python, TypeScript, Rust, C#, Go, and C/C++ implementations verified
 * against {@code spec/test_vectors.json}.
 *
 * <p><strong>Thread safety:</strong> A single {@code SmartEta} instance is not thread-safe.
 * Synchronize concurrent access externally if shared across threads.
 */
public final class SmartEta {

    private static final double EPS = 1e-9;
    private static final double MAX_FORMATTABLE_SECS = 9007199254740992.0; // 2^53 (~285M years)
    private static final String[] BYTE_SUFFIXES = {"B/s", "KB/s", "MB/s", "GB/s", "TB/s"};

    // Empirically tuned constants (exact 1:1 parity across all languages).
    private static final double TAU_FAST = 0.8093;
    private static final double TAU_MID = 21.8106;
    private static final double TAU_SLOW = 45.0;
    private static final double HORIZON_SCALE = 52.0505;
    private static final double HORIZON_POWER = 1.4178;
    private static final double RAMP_TAU = 22.9202;
    private static final double RAMP_GAIN = 4.0;
    private static final double VOL_DAMPING = 0.6897;
    private static final double ACF_GAIN = 1.2597;
    private static final double REGIME_NEG_THRESH = 1.6761;
    private static final double REGIME_POS_THRESH = 1.3201;
    private static final double REGIME_SLOPE = 1.2563;
    private static final double W_FAST_MAX = 0.9167;
    private static final double W_MID_BASE = 0.1446;
    private static final double W_SLOW_BASE = 0.2148;
    private static final double STALL_ALPHA = 3.0545;
    private static final double STALL_BETA = 2.1296;
    private static final double STALL_DUTY_WEIGHT = 0.2832;
    private static final double JENSEN_BOOST = 0.0384;

    /** Optional configuration for {@link SmartEta}. */
    public static final class Options {
        private Double startTime;
        private double smoothness;
        private double minUpdateInterval;

        public Options() {}

        public Options startTime(double startTime) {
            this.startTime = startTime;
            return this;
        }

        public Options smoothness(double smoothness) {
            this.smoothness = smoothness;
            return this;
        }

        public Options minUpdateInterval(double seconds) {
            this.minUpdateInterval = seconds;
            return this;
        }

        public Double getStartTime() { return startTime; }
        public double getSmoothness() { return smoothness; }
        public double getMinUpdateInterval() { return minUpdateInterval; }
    }

    /** Immutable point-in-time summary of progress and ETA. */
    public static final class Snapshot {
        public final double completed;
        public final double total;
        public final double remaining;
        public final double progress;
        public final double elapsedSeconds;
        public final Double etaSeconds;
        public final Double speed;
        public final boolean stalled;
        public final boolean finished;
        public final String etaFormatted;

        public Snapshot(
                double completed,
                double total,
                double remaining,
                double progress,
                double elapsedSeconds,
                Double etaSeconds,
                Double speed,
                boolean stalled,
                boolean finished,
                String etaFormatted) {
            this.completed = completed;
            this.total = total;
            this.remaining = remaining;
            this.progress = progress;
            this.elapsedSeconds = elapsedSeconds;
            this.etaSeconds = etaSeconds;
            this.speed = speed;
            this.stalled = stalled;
            this.finished = finished;
            this.etaFormatted = etaFormatted != null ? etaFormatted : "--:--";
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) return true;
            if (!(o instanceof Snapshot)) return false;
            Snapshot s = (Snapshot) o;
            return Double.compare(s.completed, completed) == 0
                    && Double.compare(s.total, total) == 0
                    && Double.compare(s.remaining, remaining) == 0
                    && Double.compare(s.progress, progress) == 0
                    && Double.compare(s.elapsedSeconds, elapsedSeconds) == 0
                    && stalled == s.stalled
                    && finished == s.finished
                    && Objects.equals(etaSeconds, s.etaSeconds)
                    && Objects.equals(speed, s.speed)
                    && Objects.equals(etaFormatted, s.etaFormatted);
        }

        @Override
        public int hashCode() {
            return Objects.hash(
                    completed, total, remaining, progress, elapsedSeconds,
                    etaSeconds, speed, stalled, finished, etaFormatted);
        }

        @Override
        public String toString() {
            return String.format(
                    Locale.ROOT,
                    "Snapshot(%.1f%%, eta=%s, stalled=%s)",
                    progress * 100.0,
                    etaFormatted,
                    stalled);
        }
    }

    private final double smoothness;
    private final double minUpdateInterval;

    private double total;
    private double completed;
    private double elapsedSeconds;
    private double etaSeconds = Double.NaN;
    private double estimatedSpeed = Double.NaN;
    private boolean stalled;

    private long originNanos;
    private double startTime;
    private double prevT;
    private double prevC;
    private double lastT;
    private double baseEta = Double.NaN;

    private double numF, denF;
    private double numM, denM;
    private double numS, denS;

    private double actNum, actDen, vActive;

    private double volVar;
    private double muLog;
    private double xPrev = Double.NaN;
    private double cov1;
    private double var1;
    private double nAct;

    private double cusumPos, cusumNeg;

    private double stallDur;
    private double stallEmaNum;
    private double stallEmaDen;

    private double smoothTEnd = Double.NaN;

    /** Create a new estimator with default options (maximum accuracy, smoothness = 0). */
    public SmartEta(double total) {
        this(total, null);
    }

    /** Create a new estimator with explicit options. */
    public SmartEta(double total, Options options) {
        double sm = options != null ? options.smoothness : 0.0;
        double mi = options != null ? options.minUpdateInterval : 0.0;
        Double st = options != null ? options.startTime : null;

        if (!Double.isFinite(total) || total < 0.0) {
            throw new IllegalArgumentException("total must be finite and >= 0");
        }
        if (st != null && !Double.isFinite(st)) {
            throw new IllegalArgumentException("startTime must be finite");
        }
        if (!Double.isFinite(sm)) {
            throw new IllegalArgumentException("smoothness must be finite");
        }
        if (!Double.isFinite(mi) || mi < 0.0) {
            throw new IllegalArgumentException("minUpdateInterval must be finite and >= 0");
        }

        this.smoothness = normalizeZero(clamp(sm, 0.0, 1.0));
        this.minUpdateInterval = normalizeZero(mi);
        initState(total, st != null ? st : 0.0);
    }

    /** Atomically reset for a new run with the same total, preserving smoothness and minUpdateInterval. */
    public void reset() {
        reset(this.total, 0.0);
    }

    /** Atomically reset for a new task, preserving smoothness and minUpdateInterval. */
    public void reset(double total) {
        reset(total, 0.0);
    }

    /** Atomically reset for a new task with an explicit startTime (seconds). */
    public void reset(double total, double startTime) {
        if (!Double.isFinite(total) || total < 0.0) {
            throw new IllegalArgumentException("total must be finite and >= 0");
        }
        if (!Double.isFinite(startTime)) {
            throw new IllegalArgumentException("startTime must be finite");
        }
        initState(total, startTime);
    }

    private void initState(double total, double startTime) {
        double tot = normalizeZero(total);
        double st = normalizeZero(startTime);

        this.originNanos = System.nanoTime();
        this.total = tot;
        this.startTime = st;
        this.prevT = st;
        this.prevC = 0.0;
        this.lastT = st;

        double initEta = tot <= 0.0 ? 0.0 : Double.NaN;
        this.baseEta = initEta;
        this.etaSeconds = initEta;

        this.numF = this.denF = 0.0;
        this.numM = this.denM = 0.0;
        this.numS = this.denS = 0.0;

        this.actNum = this.actDen = this.vActive = 0.0;

        this.volVar = 0.04;
        this.muLog = 0.0;
        this.xPrev = Double.NaN;
        this.cov1 = 0.02;
        this.var1 = 0.05;
        this.nAct = 0.0;

        this.cusumPos = this.cusumNeg = 0.0;

        this.stallDur = this.stallEmaNum = this.stallEmaDen = 0.0;
        this.stalled = false;
        this.smoothTEnd = Double.NaN;

        this.completed = 0.0;
        this.elapsedSeconds = 0.0;
        this.estimatedSpeed = Double.NaN;
    }

    private double nowSeconds() {
        return startTime + (System.nanoTime() - originNanos) * 1e-9;
    }

    /** Update with cumulative completed units using the internal monotonic clock. */
    public Double update(double completed) {
        return update(completed, nowSeconds());
    }

    /** Increment completed units by delta using the internal monotonic clock. */
    public Double advance(double delta) {
        return advance(delta, nowSeconds());
    }

    /** Increment completed units by delta at an explicit timestamp (seconds). */
    public Double advance(double delta, double timestamp) {
        if (!Double.isFinite(delta)) {
            return getEtaSeconds();
        }
        return update(completed + (delta > 0.0 ? delta : 0.0), timestamp);
    }

    private double applyDisplaySmoothing(double rawEta, double timestamp, double dt) {
        if (smoothness <= 0.0) {
            return rawEta;
        }
        double tEndRaw = timestamp + rawEta;
        if (Double.isNaN(smoothTEnd)) {
            smoothTEnd = Math.max(tEndRaw, timestamp);
            return rawEta;
        }
        double tauDisp = 0.5 + 11.5 * (smoothness * smoothness);
        double alpha = 1.0 - Math.exp(-dt / tauDisp);
        double nextEnd = Math.max((1.0 - alpha) * smoothTEnd + alpha * tEndRaw, timestamp);
        smoothTEnd = nextEnd;
        return nextEnd - timestamp;
    }

    /**
     * Update with cumulative completed units at an explicit monotonic timestamp (seconds).
     * Non-finite inputs (NaN / Infinity) are safely ignored without corrupting state.
     *
     * @return estimated remaining seconds, or {@code null} if not yet available.
     */
    public Double update(double completed, double timestamp) {
        double res = updatePrimitive(completed, timestamp);
        return Double.isNaN(res) ? null : res;
    }

    /**
     * Zero-allocation primitive variant of {@link #update(double, double)}.
     * Returns {@link Double#NaN} if an estimate is not yet available.
     */
    public double updatePrimitive(double completed, double timestamp) {
        if (!Double.isFinite(completed) || !Double.isFinite(timestamp)) {
            return etaSeconds;
        }

        double c = completed > this.completed ? completed : this.completed;
        c = normalizeZero(c);
        this.completed = c;

        if (total <= 0.0 || c >= total) {
            if (timestamp > lastT) lastT = timestamp;
            if (timestamp > prevT) prevT = timestamp;
            prevC = c;
            elapsedSeconds = Math.max(lastT - startTime, 0.0);
            stalled = false;
            smoothTEnd = lastT;
            baseEta = 0.0;
            etaSeconds = 0.0;
            return 0.0;
        }

        if (timestamp <= lastT) {
            return etaSeconds;
        }

        double dt = timestamp - prevT;
        if (dt <= 0.0) {
            return etaSeconds;
        }

        if (minUpdateInterval > 0.0 && dt < minUpdateInterval && !Double.isNaN(baseEta)) {
            lastT = timestamp;
            elapsedSeconds = Math.max(timestamp - startTime, 0.0);
            double fastEta = Math.max(baseEta - dt, 0.0);
            etaSeconds = fastEta;
            return fastEta;
        }

        double dc = c - prevC;
        lastT = timestamp;
        prevT = timestamp;
        prevC = c;
        elapsedSeconds = timestamp - startTime;
        double remaining = Math.max(total - c, 0.0);

        if (elapsedSeconds <= 0.0) {
            return etaSeconds;
        }

        double vInst = dc / dt;
        double vCum = c > 0.0 ? c / elapsedSeconds : 0.0;

        // Bias-corrected continuous-time multi-scale EMAs.
        double df = Math.exp(-dt / TAU_FAST);
        double dm = Math.exp(-dt / TAU_MID);
        double ds = Math.exp(-dt / TAU_SLOW);

        numF = df * numF + dc;
        denF = df * denF + dt;
        numM = dm * numM + dc;
        denM = dm * denM + dt;
        numS = ds * numS + dc;
        denS = ds * denS + dt;

        double vfRaw = denF > EPS ? numF / denF : 0.0;
        double vmRaw = denM > EPS ? numM / denM : 0.0;
        double vsRaw = denS > EPS ? numS / denS : 0.0;

        // Detect temporary stall / disconnect.
        double vRef = vActive > EPS ? vActive : Math.max(Math.max(vCum, vmRaw), EPS);
        boolean isNowStalled = dc <= 0.0 || vInst < 0.05 * vRef;
        stalled = isNowStalled;

        double dsEma = Math.exp(-dt / 50.0);
        stallEmaNum = dsEma * stallEmaNum + (isNowStalled ? dt : 0.0);
        stallEmaDen = dsEma * stallEmaDen + dt;

        if (isNowStalled) {
            stallDur += dt;
        } else {
            stallDur = 0.0;
            double da = Math.exp(-dt / 25.0);
            actNum = da * actNum + dc;
            actDen = da * actDen + dt;
            vActive = actNum / actDen;

            if (vInst > EPS && vsRaw > EPS && vCum > EPS) {
                double dev = Math.log(vInst / vsRaw);
                double cDec = Math.exp(-dt / 60.0);
                double aV = 1.0 - cDec;
                volVar = cDec * volVar + aV * Math.min(dev * dev, 4.0);

                double xInst = Math.log(vInst);
                if (Double.isNaN(xPrev)) {
                    muLog = xInst;
                    xPrev = xInst;
                } else {
                    double dPrev = xPrev - muLog;
                    muLog = cDec * muLog + aV * xInst;
                    double dCurr = xInst - muLog;
                    var1 = cDec * var1 + aV * Math.min(dCurr * dCurr, 5.0);
                    cov1 = cDec * cov1 + aV * clamp(dPrev * dCurr, -2.0, 5.0);
                    xPrev = xInst;
                    nAct += 1.0;
                }

                double diffCum = clamp(Math.log(vInst / vCum), -2.0, 2.0);
                cusumPos = Math.max(0.0, cDec * cusumPos + (diffCum - 0.15) * dt);
                cusumNeg = Math.max(0.0, cDec * cusumNeg + (-diffCum - 0.15) * dt);
            }
        }

        if (vCum <= EPS) {
            smoothTEnd = Double.NaN;
            baseEta = Double.NaN;
            etaSeconds = Double.NaN;
            return Double.NaN;
        }

        double floorV = vCum * 0.03;
        double vFast = Math.max(vfRaw, floorV);
        double vMid = Math.max(vmRaw, floorV);
        double vSlow = Math.max(vsRaw, floorV);

        // Online lag-1 autocorrelation persistence.
        double shrink = nAct / (nAct + 12.0);
        double acf1 = clamp(cov1 / Math.max(var1, 0.02), 0.0, 0.95);
        double acfEff = (1.0 - shrink) * 0.55 + shrink * acf1;
        double acfTrust = clamp((0.35 + ACF_GAIN * acfEff) / (0.35 + ACF_GAIN * 0.65), 0.2, 1.0);

        // Remaining horizon gate.
        double etaRough = remaining / Math.max(vMid, vCum * 0.25);
        double hShort = 1.0 / (1.0 + Math.pow(etaRough / HORIZON_SCALE, HORIZON_POWER));

        double vol = Math.sqrt(Math.max(volVar, 1e-4));
        double volTrust = 1.0 / (1.0 + VOL_DAMPING * vol);

        // Asymmetric regime-shift detector.
        double logMidCum = Math.log(vMid / vCum);
        double zSigned = logMidCum / (vol + 0.08);
        double normT = Math.max(elapsedSeconds * 0.15 + 4.0, 1.0);
        double regScore;
        double regThresh;
        if (zSigned < 0.0) {
            regScore = Math.abs(zSigned) + 0.5 * (cusumNeg / normT);
            regThresh = REGIME_NEG_THRESH;
        } else {
            regScore = Math.abs(zSigned) + 0.5 * (cusumPos / normT);
            regThresh = REGIME_POS_THRESH;
        }

        double xReg = clamp((regScore - regThresh) * REGIME_SLOPE, -12.0, 12.0);
        double rShift = 1.0 / (1.0 + Math.exp(-xReg));

        // Physics-bounded early slow-start ramp gate.
        double earlyDecay = Math.exp(-elapsedSeconds / RAMP_TAU);
        double rampRatio = Math.max(0.0, Math.log(vFast / vCum));
        double rampGate = 1.0 - Math.exp(-RAMP_GAIN * earlyDecay * rampRatio);

        double wFast = W_FAST_MAX
                * (0.20 + 0.80 * Math.max(hShort, rampGate))
                * volTrust
                * acfTrust
                * (0.5 + 0.5 * rShift)
                + 0.85 * rampGate;
        double wMid = W_MID_BASE
                * (0.35 + 0.65 * hShort + 0.9 * rShift)
                * (0.4 + 0.6 * volTrust)
                * (0.4 + 0.6 * acfTrust);
        double wSlow = W_SLOW_BASE
                * (1.0 - 0.5 * hShort)
                * (1.0 - 0.35 * rShift)
                * (1.0 - 0.7 * rampGate);
        double wCum = Math.max(
                0.02,
                (1.0 - hShort)
                        * (1.0 - 0.85 * rShift)
                        * (1.0 - 0.90 * rampGate)
                        * (0.6 + 0.8 * (1.0 - acfTrust * volTrust)));

        double wSum = wFast + wMid + wSlow + wCum;
        double vPred = (wFast * vFast + wMid * vMid + wSlow * vSlow + wCum * vCum) / wSum;
        vPred *= Math.exp(Math.min(JENSEN_BOOST * volVar, 0.30));

        double rawEta;
        if (isNowStalled && vActive > EPS) {
            double stallFrac = stallEmaNum / Math.max(stallEmaDen, EPS);
            double vActEff = vActive * Math.max(1.0 - STALL_DUTY_WEIGHT * stallFrac, 0.20);
            double vEff = Math.max(0.5 * vPred + 0.5 * vActEff, floorV);
            double remStall = (STALL_ALPHA + stallDur) / Math.max(STALL_BETA - 1.0, 0.25);
            estimatedSpeed = vEff;
            rawEta = (remaining / vEff) + remStall;
        } else {
            if (vPred <= EPS) {
                smoothTEnd = Double.NaN;
                baseEta = Double.NaN;
                etaSeconds = Double.NaN;
                estimatedSpeed = Double.NaN;
                return Double.NaN;
            }
            estimatedSpeed = vPred;
            rawEta = remaining / vPred;
        }

        if (!Double.isFinite(rawEta)) {
            smoothTEnd = Double.NaN;
            baseEta = Double.NaN;
            etaSeconds = Double.NaN;
            return Double.NaN;
        }

        double etaOut = applyDisplaySmoothing(rawEta, timestamp, dt);
        baseEta = etaOut;
        etaSeconds = etaOut;
        return etaOut;
    }

    public double getTotal() { return total; }
    public double getCompleted() { return completed; }
    public double getRemaining() { return Math.max(total - completed, 0.0); }
    public double getProgress() { return total <= 0.0 ? 1.0 : clamp(completed / total, 0.0, 1.0); }
    public double getElapsedSeconds() { return elapsedSeconds; }
    public Double getEtaSeconds() { return Double.isNaN(etaSeconds) ? null : etaSeconds; }
    public Double getEstimatedSpeed() { return Double.isNaN(estimatedSpeed) ? null : estimatedSpeed; }
    public boolean isStalled() { return stalled; }
    public boolean isFinished() { return total <= 0.0 || completed >= total; }
    public double getSmoothness() { return smoothness; }
    public double getMinUpdateInterval() { return minUpdateInterval; }

    /** Current ETA in milliseconds (Android API 21+ friendly, zero java.time dependency). */
    public Long getEtaMillis() {
        if (!Double.isFinite(etaSeconds) || etaSeconds < 0.0) {
            return null;
        }
        double ms = etaSeconds * 1000.0;
        if (ms >= (double) Long.MAX_VALUE) {
            return null;
        }
        return (long) Math.floor(ms + 0.5);
    }

    /** Return an immutable {@link Snapshot} of the current progress and ETA. */
    public Snapshot snapshot() {
        return new Snapshot(
                completed,
                total,
                getRemaining(),
                getProgress(),
                elapsedSeconds,
                getEtaSeconds(),
                getEstimatedSpeed(),
                stalled,
                isFinished(),
                formatEta());
    }

    /** Format current ETA (locale-independent, exact 1:1 parity across all languages). */
    public String formatEta() {
        return formatEta(getEtaSeconds());
    }

    /** Format current estimated speed (locale-independent, e.g. {@code "42.5 MB/s"}). */
    public String formatSpeed() {
        return formatSpeed(getEstimatedSpeed(), "B");
    }

    /** Format current estimated speed with a custom unit (e.g. {@code "items"}). */
    public String formatSpeed(String unit) {
        return formatSpeed(getEstimatedSpeed(), unit);
    }

    @Override
    public String toString() {
        return String.format(Locale.ROOT, "SmartEta(%.1f%%, eta=%s)", getProgress() * 100.0, formatEta());
    }

    /** Format a remaining-time duration (seconds) into a human-readable string. */
    public static String formatEta(Double seconds) {
        if (seconds == null || !Double.isFinite(seconds)) {
            return "--:--";
        }
        double clamped = seconds <= 0.0 ? 0.0 : seconds;
        if (clamped >= MAX_FORMATTABLE_SECS) {
            return "--:--";
        }
        long sec = (long) Math.floor(clamped + 0.5);
        if (sec < 60L) {
            return sec + "s";
        }
        long mins = sec / 60L;
        long remS = sec % 60L;
        if (mins < 60L) {
            return String.format(Locale.ROOT, "%dm %02ds", mins, remS);
        }
        long hrs = mins / 60L;
        long remM = mins % 60L;
        if (hrs < 24L) {
            return String.format(Locale.ROOT, "%dh %02dm", hrs, remM);
        }
        long days = hrs / 24L;
        long remH = hrs % 24L;
        return String.format(Locale.ROOT, "%dd %02dh", days, remH);
    }

    /** Format a speed value (units/sec) into a human-readable locale-independent string. */
    public static String formatSpeed(Double speed, String unit) {
        String u = (unit == null || unit.isEmpty()) ? "B" : unit;
        if (speed == null || !Double.isFinite(speed)) {
            return "-- " + u + "/s";
        }
        double val = speed <= 0.0 ? 0.0 : speed;
        if ("B".equals(u)) {
            int idx = 0;
            while (val >= 1024.0 && idx < BYTE_SUFFIXES.length - 1) {
                val /= 1024.0;
                idx++;
            }
            return String.format(Locale.ROOT, "%.1f %s", val, BYTE_SUFFIXES[idx]);
        }
        return String.format(Locale.ROOT, "%.1f %s/s", val, u);
    }

    private static double clamp(double x, double lo, double hi) {
        return x < lo ? lo : (x > hi ? hi : x);
    }

    private static double normalizeZero(double x) {
        return x == 0.0 ? 0.0 : x;
    }
}
