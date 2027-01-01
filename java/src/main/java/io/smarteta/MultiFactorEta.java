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
 * <p>Algorithm (v1.3.0): 2-Streak Student-t Log-Space EKF in O(K) time and memory
 * with zero matrices, zero linear solvers, strictly positive log-parameterized
 * costs {@code alpha_j = exp(theta_j)}, Student-t redescending outlier suppression,
 * and 2-streak CUSUM regime-shift gating.
 * Java 8+ and Android API 21+ safe (no {@code java.time} dependency).
 *
 * <p><strong>Thread safety:</strong> A single {@code MultiFactorEta} instance is not
 * thread-safe. Synchronize concurrent access externally if shared across threads.
 */
public final class MultiFactorEta {

    // Core tuned constants (exact 1:1 parity across all language ports).
    private static final double R0 = 0.04;
    private static final double NU = 3.0;
    private static final double Q_BASE = 0.0012;
    private static final double Q_SHIFT = 0.30;
    private static final double V_INIT = 1.8;
    private static final double V_MIN = 0.008;
    private static final double V_MAX = 4.0;
    private static final double EPS_MIX = 0.06;
    private static final double CUSUM_CLIP = 0.70;
    private static final double CUSUM_THRESH = 0.20;
    private static final double CUSUM_DRIFT = 0.18;
    private static final double CUSUM_DECAY = 0.35;
    private static final double CUSUM_DEADZONE = 0.72;
    private static final double CUSUM_SCALE = 1.15;
    private static final double CUSUM_CAP = 4.0;
    private static final double STEP_CLIP = 1.2;
    private static final double MIN_ALPHA = 1e-6;
    private static final double MAX_ALPHA = 1e8;
    private static final double LO_THETA = Math.log(MIN_ALPHA);
    private static final double HI_THETA = Math.log(MAX_ALPHA);
    private static final double DUTY_TAU = 40.0;
    private static final double MIN_DUTY = 0.25;
    private static final double STALL_THRESHOLD = 2.0;
    private static final double LOMAX_ALPHA = 2.5;
    private static final double LOMAX_DENOM = 2.5;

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
    private double[] theta;
    private double[] vDiag;
    private boolean initialized;
    private double activeTime;
    private double stallTime;
    private double dutyEma;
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
        this.theta = new double[k];
        this.vDiag = new double[k];
        double initTheta = Math.log(10.0);
        boolean allDone = true;
        for (int j = 0; j < k; j++) {
            this.completed[j] = Math.min(initVals[j], totals[j]);
            this.prevU[j] = this.completed[j] / totals[j];
            this.theta[j] = initTheta;
            this.vDiag[j] = V_INIT;
            if (this.completed[j] < totals[j]) {
                allDone = false;
            }
        }
        this.initialized = false;
        this.activeTime = 0.0;
        this.stallTime = 0.0;
        this.dutyEma = 1.0;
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
            theta[j] = Math.min(Math.max(theta[j] + Math.log(scaleRatio), LO_THETA), HI_THETA);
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

        double aDuty = 1.0 - Math.exp(-dt / DUTY_TAU);
        if (duSum <= 1e-12) {
            stallTime += dt;
            dutyEma = (1.0 - aDuty) * dutyEma;
            stalled = stallTime >= STALL_THRESHOLD;
        } else {
            activeTime += dt;
            stallTime = 0.0;
            dutyEma = (1.0 - aDuty) * dutyEma + aDuty;
            stalled = false;

            if (!initialized) {
                double initA = Math.min(Math.max(dt / duSum, MIN_ALPHA), MAX_ALPHA);
                double initTh = Math.log(initA);
                Arrays.fill(theta, initTh);
                initialized = true;
            }

            double[] alphas = new double[k];
            double predSum = 0.0;
            for (int j = 0; j < k; j++) {
                alphas[j] = Math.exp(theta[j]);
                predSum += alphas[j] * du[j];
            }
            double predDt = Math.max(predSum, 1e-9);
            double eT = Math.log(dt / predDt);

            // 2-Streak CUSUM gate: single outlier stays below deadzone -> shift = 0.0
            double cLr = Math.max(-CUSUM_CLIP, Math.min(CUSUM_CLIP, eT));
            if (cLr > CUSUM_THRESH) {
                cusumPos = Math.min(CUSUM_CAP, cusumPos + cLr - CUSUM_DRIFT);
                cusumNeg *= CUSUM_DECAY;
            } else if (cLr < -CUSUM_THRESH) {
                cusumNeg = Math.min(CUSUM_CAP, cusumNeg - cLr - CUSUM_DRIFT);
                cusumPos *= CUSUM_DECAY;
            } else {
                cusumPos *= CUSUM_DECAY;
                cusumNeg *= CUSUM_DECAY;
            }

            double peakC = Math.max(cusumPos, cusumNeg);
            double shift = Math.min(1.0, Math.max(0.0, (peakC - CUSUM_DEADZONE) / CUSUM_SCALE));

            double[] h = new double[k];
            double[] qVec = new double[k];
            double hq = 0.0;
            for (int j = 0; j < k; j++) {
                double hj = (1.0 - EPS_MIX) * ((alphas[j] * du[j]) / predDt) + EPS_MIX * (du[j] / duSum);
                h[j] = hj;
                double vj = Math.min(V_MAX, vDiag[j] + Q_BASE * hj + Q_SHIFT * shift);
                vDiag[j] = vj;
                double qj = vj * hj;
                qVec[j] = qj;
                hq += hj * qj;
            }

            double s0 = hq + R0;
            double wRob = Math.pow((NU + 1.0) / (NU + (eT * eT) / Math.max(s0, 1e-9)), 1.0 - shift);
            double rEff = R0 / Math.max(wRob, 0.015);

            double sTot = hq + rEff;
            if (sTot > 1e-12) {
                for (int j = 0; j < k; j++) {
                    double kGain = qVec[j] / sTot;
                    double step = Math.max(-STEP_CLIP, Math.min(STEP_CLIP, kGain * eT));
                    theta[j] = Math.min(Math.max(theta[j] + step, LO_THETA), HI_THETA);
                    vDiag[j] = Math.min(V_MAX, Math.max(V_MIN, vDiag[j] - (qVec[j] * qVec[j]) / sTot));
                }
            }
        }

        if (!initialized) {
            return null;
        }

        double raw = 0.0;
        for (int j = 0; j < k; j++) {
            raw += Math.exp(theta[j]) * Math.max(1.0 - u[j], 0.0);
        }
        raw = raw / Math.max(dutyEma, MIN_DUTY);
        if (stallTime >= STALL_THRESHOLD) {
            raw += (LOMAX_ALPHA + stallTime) / LOMAX_DENOM;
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

    /** Current estimated total seconds per full dimension (alpha = exp(theta) vector). */
    public double[] getWeights() {
        double[] out = new double[k];
        for (int j = 0; j < k; j++) {
            out[j] = Math.exp(theta[j]);
        }
        return out;
    }

    /** Current completed values per dimension. */
    public double[] getCompleted() { return Arrays.copyOf(completed, k); }

    /** Current total values per dimension. */
    public double[] getTotals() { return Arrays.copyOf(totals, k); }

    @Override
    public String toString() {
        return String.format(Locale.ROOT, "MultiFactorEta(%.1f%%, eta=%s)", getProgress() * 100.0, formatEta());
    }
}
