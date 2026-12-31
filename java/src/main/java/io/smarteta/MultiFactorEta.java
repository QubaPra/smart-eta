package io.smarteta;

import java.util.Arrays;
import java.util.Locale;

/**
 * Zero-dependency O(K) online ETA estimator for K simultaneous cost factors.
 *
 * <p>Designed for transfers and workloads driven by K simultaneous cost factors,
 * such as {@code [bytes, files]} or {@code [textBytes, binaryBytes, mediaBytes]},
 * where 1D estimators fail when the workload mix changes mid-flight.
 *
 * <p>Algorithm: Streak-CUSUM Adaptive Exponentiated Gradient in O(K) time and memory
 * with zero matrices, zero linear solvers, and built-in stall/regime-shift handling.
 * Java 8+ and Android API 21+ safe (no {@code java.time} dependency).
 *
 * <p><strong>Thread safety:</strong> A single {@code MultiFactorEta} instance is not
 * thread-safe. Synchronize concurrent access externally if shared across threads.
 */
public final class MultiFactorEta {

    // Core tuned constants (exact 1:1 parity across all language ports).
    private static final double BASE_LR = 0.35;
    private static final double MAX_LR = 0.85;
    private static final double FRESH_BOOST = 2.2;
    private static final double FRESH_DECAY = 25.0;
    private static final double STREAK_DECAY = 0.45;
    private static final double CUSUM_THRESH = 0.20;
    private static final double CUSUM_DRIFT = 0.18;
    private static final double CUSUM_SCALE = 1.4;
    private static final double CUSUM_CAP = 4.0;
    private static final double RAW_LR_CLIP = 1.2;
    private static final double BASE_ERR_CLIP = 0.45;
    private static final double SHIFT_ERR_CLIP = 0.95;
    private static final double STEP_CLIP = 1.2;
    private static final double PRED_SHARE_W = 0.65;
    private static final double DU_SHARE_W = 0.35;
    private static final double MIN_ALPHA = 1e-6;
    private static final double MAX_ALPHA = 1e8;
    private static final double STALL_THRESHOLD = 2.0;
    private static final double MIN_DUTY = 0.25;

    /** Optional configuration for {@link MultiFactorEta}. */
    public static final class Options {
        private double smoothness;
        private double[] initial;
        private Double startTime;

        public Options() {}

        public Options smoothness(double smoothness) {
            this.smoothness = smoothness;
            return this;
        }

        public Options initial(double[] initial) {
            this.initial = initial != null ? Arrays.copyOf(initial, initial.length) : null;
            return this;
        }

        public Options startTime(double startTime) {
            this.startTime = startTime;
            return this;
        }

        public double getSmoothness() { return smoothness; }
        public double[] getInitial() { return initial != null ? Arrays.copyOf(initial, initial.length) : null; }
        public Double getStartTime() { return startTime; }
    }

    private final double smoothness;

    private double[] totals;
    private int k;
    private long originNanos;
    private double startTime;
    private double lastT;
    private double[] completed;
    private double[] prevU;
    private double[] alpha;
    private double[] dimObs;
    private boolean initialized;
    private double activeTime;
    private double stallTime;
    private double cusumPos;
    private double cusumNeg;
    private double dispEta = Double.NaN;
    private double rawEta = Double.NaN;
    private boolean done;
    private boolean stalled;
    private double pausedAt = Double.NaN;
    private double pausedTotal;

    /** Create a new multi-factor estimator with default options (smoothness = 0.0). */
    public MultiFactorEta(double[] totals) {
        this(totals, null);
    }

    /** Create a new multi-factor estimator with explicit options. */
    public MultiFactorEta(double[] totals, Options options) {
        double[] parsedTotals = validateTotals(totals);
        double sm = options != null ? options.smoothness : 0.0;
        if (!Double.isFinite(sm) || sm < 0.0 || sm > 1.0) {
            throw new IllegalArgumentException("smoothness must be in [0.0, 1.0], got " + sm);
        }
        double[] initVals = validateInitial(options != null ? options.initial : null, parsedTotals.length);
        Double st = options != null ? options.startTime : null;
        if (st != null && !Double.isFinite(st)) {
            throw new IllegalArgumentException("startTime must be finite, got " + st);
        }

        this.smoothness = sm;
        this.totals = parsedTotals;
        this.k = parsedTotals.length;
        initState(initVals, st != null ? st : 0.0);
    }

    private static double validateFinitePos(double val, String name) {
        if (!Double.isFinite(val) || val <= 0.0) {
            throw new IllegalArgumentException(name + " must be finite and > 0, got " + val);
        }
        return val;
    }

    private static double validateFiniteNonNeg(double val, String name) {
        if (!Double.isFinite(val) || val < 0.0) {
            throw new IllegalArgumentException(name + " must be finite and >= 0, got " + val);
        }
        return val;
    }

    private static double[] validateTotals(double[] totals) {
        if (totals == null || totals.length == 0) {
            throw new IllegalArgumentException("totals must contain at least one dimension");
        }
        double[] out = new double[totals.length];
        for (int j = 0; j < totals.length; j++) {
            out[j] = validateFinitePos(totals[j], "total");
        }
        return out;
    }

    private static double[] validateInitial(double[] initial, int dim) {
        double[] out = new double[dim];
        if (initial != null) {
            if (initial.length != dim) {
                throw new IllegalArgumentException(
                        "initial length (" + initial.length + ") must match totals length (" + dim + ")");
            }
            for (int j = 0; j < dim; j++) {
                out[j] = validateFiniteNonNeg(initial[j], "initial");
            }
        }
        return out;
    }

    private void initState(double[] initVals, double now) {
        this.originNanos = System.nanoTime();
        this.startTime = now;
        this.lastT = now;
        this.completed = new double[k];
        this.prevU = new double[k];
        this.alpha = new double[k];
        this.dimObs = new double[k];
        boolean allDone = true;
        for (int j = 0; j < k; j++) {
            this.completed[j] = Math.min(initVals[j], totals[j]);
            this.prevU[j] = this.completed[j] / totals[j];
            this.alpha[j] = 10.0;
            this.dimObs[j] = 0.0;
            if (this.completed[j] < totals[j]) {
                allDone = false;
            }
        }
        this.initialized = false;
        this.activeTime = 0.0;
        this.stallTime = 0.0;
        this.cusumPos = 0.0;
        this.cusumNeg = 0.0;
        this.done = allDone;
        this.dispEta = allDone ? 0.0 : Double.NaN;
        this.rawEta = allDone ? 0.0 : Double.NaN;
        this.stalled = false;
        this.pausedAt = Double.NaN;
        this.pausedTotal = 0.0;
    }

    private double nowSeconds() {
        return startTime + (System.nanoTime() - originNanos) * 1e-9;
    }

    private double effectiveTime(double rawT) {
        if (!Double.isFinite(rawT)) {
            throw new IllegalArgumentException("timestamp must be finite, got " + rawT);
        }
        if (!Double.isNaN(pausedAt)) {
            return pausedAt - pausedTotal;
        }
        return rawT - pausedTotal;
    }

    /** Pause the estimator clock using the internal monotonic clock. */
    public void pause() {
        pause(nowSeconds());
    }

    /** Pause the estimator clock without inflating ETA. */
    public void pause(double timestamp) {
        if (!Double.isNaN(pausedAt)) {
            return;
        }
        if (!Double.isFinite(timestamp)) {
            throw new IllegalArgumentException("timestamp must be finite, got " + timestamp);
        }
        pausedAt = timestamp;
    }

    /** Resume the estimator clock using the internal monotonic clock. */
    public void resume() {
        resume(nowSeconds());
    }

    /** Resume the estimator clock after {@link #pause(double)}. */
    public void resume(double timestamp) {
        if (Double.isNaN(pausedAt)) {
            return;
        }
        if (!Double.isFinite(timestamp)) {
            throw new IllegalArgumentException("timestamp must be finite, got " + timestamp);
        }
        if (timestamp > pausedAt) {
            pausedTotal += timestamp - pausedAt;
        }
        pausedAt = Double.NaN;
    }

    /** Update per-dimension totals dynamically mid-flight. */
    public void setTotals(double[] newTotals) {
        if (newTotals == null || newTotals.length != k) {
            int len = newTotals == null ? 0 : newTotals.length;
            throw new IllegalArgumentException(
                    "totals length (" + len + ") must match dimension count (" + k + ")");
        }
        double[] parsed = new double[k];
        for (int j = 0; j < k; j++) {
            parsed[j] = validateFinitePos(newTotals[j], "total");
        }
        boolean allDone = true;
        for (int j = 0; j < k; j++) {
            double scaleRatio = parsed[j] / totals[j];
            alpha[j] = Math.min(Math.max(alpha[j] * scaleRatio, MIN_ALPHA), MAX_ALPHA);
            totals[j] = parsed[j];
            prevU[j] = Math.min(completed[j] / totals[j], 1.0);
            if (completed[j] < totals[j]) {
                allDone = false;
            }
        }
        done = allDone;
        if (done) {
            rawEta = 0.0;
            dispEta = 0.0;
        }
    }

    /** Reset estimator state for a fresh run with the same totals. */
    public void reset() {
        reset(null, null, null);
    }

    /** Reset estimator state with new totals (or {@code null} to keep existing totals). */
    public void reset(double[] totals) {
        reset(totals, null, null);
    }

    /** Reset estimator state with optional new totals, initial values, and startTime. */
    public void reset(double[] totals, double[] initial, Double startTime) {
        double[] nextTotals = totals != null ? validateTotals(totals) : this.totals;
        double[] initVals = validateInitial(initial, nextTotals.length);
        if (startTime != null && !Double.isFinite(startTime)) {
            throw new IllegalArgumentException("startTime must be finite, got " + startTime);
        }
        this.totals = nextTotals;
        this.k = nextTotals.length;
        initState(initVals, startTime != null ? startTime : 0.0);
    }

    /** Update with cumulative completed amounts using the internal monotonic clock. */
    public Double update(double[] completed) {
        return update(completed, nowSeconds());
    }

    /** Update with cumulative completed amounts for each dimension and return ETA in seconds. */
    public Double update(double[] completed, double timestamp) {
        if (completed == null || completed.length != k) {
            int len = completed == null ? 0 : completed.length;
            throw new IllegalArgumentException(
                    "completed length (" + len + ") must match dimension count (" + k + ")");
        }
        double[] vals = new double[k];
        for (int j = 0; j < k; j++) {
            vals[j] = validateFiniteNonNeg(completed[j], "completed");
        }
        double t = effectiveTime(timestamp);

        boolean allDone = true;
        double[] u = new double[k];
        for (int j = 0; j < k; j++) {
            if (vals[j] > this.completed[j]) {
                this.completed[j] = Math.min(vals[j], totals[j]);
            }
            u[j] = Math.min(this.completed[j] / totals[j], 1.0);
            if (this.completed[j] < totals[j]) {
                allDone = false;
            }
        }

        if (allDone) {
            prevU = u;
            lastT = Math.max(lastT, t);
            done = true;
            stalled = false;
            rawEta = 0.0;
            dispEta = 0.0;
            return 0.0;
        }

        double dt = t - lastT;
        if (dt <= 0.0) {
            prevU = u;
            return getEtaSeconds();
        }

        double[] du = new double[k];
        double duSum = 0.0;
        for (int j = 0; j < k; j++) {
            du[j] = Math.max(u[j] - prevU[j], 0.0);
            duSum += du[j];
        }
        lastT = t;
        prevU = u;

        if (duSum <= 1e-12) {
            stallTime += dt;
            stalled = stallTime >= STALL_THRESHOLD;
        } else {
            activeTime += dt;
            stallTime = 0.0;
            stalled = false;
            if (!initialized) {
                double initA = Math.min(Math.max(dt / duSum, MIN_ALPHA), MAX_ALPHA);
                Arrays.fill(alpha, initA);
                initialized = true;
            }

            double predSum = 0.0;
            for (int j = 0; j < k; j++) {
                predSum += alpha[j] * du[j];
            }
            double predDt = Math.max(predSum, 1e-9);
            double rawLogErr = Math.log(dt / predDt);

            double clippedLr = Math.max(-RAW_LR_CLIP, Math.min(RAW_LR_CLIP, rawLogErr));
            if (clippedLr > CUSUM_THRESH) {
                cusumPos = Math.min(CUSUM_CAP, cusumPos + clippedLr - CUSUM_DRIFT);
                cusumNeg *= STREAK_DECAY;
            } else if (clippedLr < -CUSUM_THRESH) {
                cusumNeg = Math.min(CUSUM_CAP, cusumNeg - clippedLr - CUSUM_DRIFT);
                cusumPos *= STREAK_DECAY;
            } else {
                cusumPos *= STREAK_DECAY;
                cusumNeg *= STREAK_DECAY;
            }

            double shift = Math.min(1.0, Math.max(cusumPos, cusumNeg) / CUSUM_SCALE);
            double clipVal = BASE_ERR_CLIP + SHIFT_ERR_CLIP * shift;
            double logErr = Math.max(-clipVal, Math.min(clipVal, rawLogErr));
            double lr = BASE_LR + (MAX_LR - BASE_LR) * shift;

            for (int j = 0; j < k; j++) {
                double predShare = (alpha[j] * du[j]) / predDt;
                double duShare = du[j] / duSum;
                double share = PRED_SHARE_W * predShare + DU_SHARE_W * duShare;
                double freshMult = 1.0 + (FRESH_BOOST - 1.0) / (1.0 + dimObs[j] * FRESH_DECAY);
                double step = Math.max(-STEP_CLIP, Math.min(STEP_CLIP, lr * logErr * share * freshMult));
                alpha[j] = Math.min(Math.max(alpha[j] * Math.exp(step), MIN_ALPHA), MAX_ALPHA);
                dimObs[j] += du[j];
            }
        }

        if (!initialized) {
            return null;
        }

        double raw = 0.0;
        for (int j = 0; j < k; j++) {
            raw += alpha[j] * Math.max(1.0 - u[j], 0.0);
        }
        double elapsedNow = t - startTime;
        if (stallTime > 0.0 && activeTime > 0.5 && elapsedNow > 0.0) {
            double duty = Math.max(activeTime / elapsedNow, MIN_DUTY);
            raw = raw / duty;
        }

        rawEta = raw;
        if (smoothness > 0.0 && !Double.isNaN(dispEta)) {
            double expected = Math.max(dispEta - dt, 0.0);
            double tauDisp = 1.5 + 8.0 * smoothness;
            double aDisp = 1.0 - Math.exp(-dt / tauDisp);
            dispEta = expected + aDisp * (raw - expected);
        } else {
            dispEta = raw;
        }

        return dispEta;
    }

    /** Advance each dimension by delta amounts using the internal monotonic clock. */
    public Double advance(double[] deltas) {
        return advance(deltas, nowSeconds());
    }

    /** Advance each dimension by delta amounts and return ETA in seconds. */
    public Double advance(double[] deltas, double timestamp) {
        if (deltas == null || deltas.length != k) {
            int len = deltas == null ? 0 : deltas.length;
            throw new IllegalArgumentException(
                    "deltas length (" + len + ") must match dimension count (" + k + ")");
        }
        double[] next = new double[k];
        for (int j = 0; j < k; j++) {
            next[j] = completed[j] + validateFiniteNonNeg(deltas[j], "delta");
        }
        return update(next, timestamp);
    }

    /** Side-effect-free ETA query using the internal monotonic clock. */
    public Double predict() {
        return predict(nowSeconds());
    }

    /** Side-effect-free ETA query for high-frequency UI render loops. */
    public Double predict(double timestamp) {
        if (done) {
            return 0.0;
        }
        if (!initialized || Double.isNaN(dispEta)) {
            return null;
        }
        double t = effectiveTime(timestamp);
        double dt = Math.max(t - lastT, 0.0);
        return Math.max(dispEta - dt, 0.0);
    }

    /** Format current ETA using the standard smart-eta formatter. */
    public String formatEta() {
        return SmartEta.formatEta(getEtaSeconds());
    }

    public Double getEtaSeconds() { return Double.isNaN(dispEta) ? null : dispEta; }

    public double getProgress() {
        double sum = 0.0;
        for (int j = 0; j < k; j++) {
            sum += completed[j] / totals[j];
        }
        return sum / k;
    }

    public boolean isDone() { return done; }
    public boolean isPaused() { return !Double.isNaN(pausedAt); }
    public boolean isStalled() { return stalled; }
    public double getElapsed() { return Math.max(lastT - startTime, 0.0); }
    public double getSmoothness() { return smoothness; }
    public int getDimensionCount() { return k; }

    /** Current estimated total seconds per full dimension (alpha vector). */
    public double[] getWeights() { return Arrays.copyOf(alpha, k); }

    /** Current completed values per dimension. */
    public double[] getCompleted() { return Arrays.copyOf(completed, k); }

    /** Current total values per dimension. */
    public double[] getTotals() { return Arrays.copyOf(totals, k); }

    @Override
    public String toString() {
        return String.format(Locale.ROOT, "MultiFactorEta(%.1f%%, eta=%s)", getProgress() * 100.0, formatEta());
    }
}
