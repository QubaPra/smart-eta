package io.smarteta;

import java.util.Arrays;
import java.util.Locale;

/**
 * Zero-dependency ETA estimator for multi-stage pipelines and ML epochs
 * (Consistency-Gated Empirical Bayes).
 *
 * <p>Combines per-stage {@link SmartEta} (handling stalls, bursts, and speed drops
 * inside the active stage) with consistency-gated Empirical Bayes scaling for future stages:
 * <ul>
 *   <li>When priors are estimated seconds ({@code priorsAreSeconds = true}), scales future
 *       stages by the observed hardware speed factor when completed stages agree, and
 *       automatically shrinks back toward stage priors when stages have uncorrelated
 *       bottlenecks.</li>
 *   <li>When priors are relative weights ({@code priorsAreSeconds = false}, e.g. ML epochs),
 *       detects slow stage-0 JIT/cache warmup (&gt;1.5x slower than stage 1) and adapts via
 *       recency-weighted EMA.</li>
 * </ul>
 *
 * <p>Java 8+ and Android API 21+ safe (no {@code java.time} dependency).
 *
 * <p><strong>Thread safety:</strong> A single {@code StageEta} instance is not thread-safe.
 * Synchronize concurrent access externally if shared across threads.
 */
public final class StageEta {

    // Core tuned constants (exact 1:1 parity across all language ports).
    private static final double MIN_RATIO = 1e-4;
    private static final double CUR_STAGE_FRAC_SEC = 0.12;
    private static final double CUR_STAGE_WEIGHT_MULT = 1.15;
    private static final double MULTI_KAPPA_BASE = 0.12;
    private static final double MULTI_KAPPA_VAR_MULT = 3.5;
    private static final double SINGLE_KAPPA_BASE = 0.45;
    private static final double SINGLE_KAPPA_LOG_MULT = 0.35;
    private static final double WARMUP_RATIO = 1.5;
    private static final double EMA_ALPHA = 0.45;
    private static final double WARMUP_LIVE_FRAC = 0.25;
    private static final double WARMUP_LIVE_MULT = 1.2;
    private static final double WARMUP_LIVE_CAP = 0.85;
    private static final double WEIGHT_CUR_FRAC = 0.20;
    private static final double WEIGHT_CUR_MULT = 0.30;

    /** Optional configuration for {@link StageEta}. */
    public static final class Options {
        private boolean priorsAreSeconds;
        private double smoothness;
        private Double startTime;

        public Options() {}

        public Options priorsAreSeconds(boolean priorsAreSeconds) {
            this.priorsAreSeconds = priorsAreSeconds;
            return this;
        }

        public Options smoothness(double smoothness) {
            this.smoothness = smoothness;
            return this;
        }

        public Options startTime(double startTime) {
            this.startTime = startTime;
            return this;
        }

        public boolean isPriorsAreSeconds() { return priorsAreSeconds; }
        public double getSmoothness() { return smoothness; }
        public Double getStartTime() { return startTime; }
    }

    private final double[] priors;
    private final int m;
    private final boolean priorsAreSeconds;
    private final double smoothness;

    private final long originNanos;
    private final double clockBase;

    private int activeIdx = -1;
    private SmartEta activeEta;
    private double activeStartT;
    private final boolean[] stageCompleted;
    private final Double[] stageDurations;
    private final double[] completedRatios;
    private int completedRatioCount;
    private double dispEta = Double.NaN;
    private double lastT;
    private double pausedAt = Double.NaN;
    private double pausedTotal;

    /** Create a new stage estimator with relative weight priors and smoothness = 0.0. */
    public StageEta(double[] priors) {
        this(priors, null);
    }

    /** Create a new stage estimator with explicit options. */
    public StageEta(double[] priors, Options options) {
        if (priors == null || priors.length == 0) {
            throw new IllegalArgumentException("priors must contain at least one stage");
        }
        double[] parsed = new double[priors.length];
        for (int j = 0; j < priors.length; j++) {
            double v = priors[j];
            if (!Double.isFinite(v) || v <= 0.0) {
                throw new IllegalArgumentException("each prior must be finite and > 0, got " + v);
            }
            parsed[j] = v;
        }

        double sm = options != null ? options.smoothness : 0.0;
        if (!Double.isFinite(sm) || sm < 0.0 || sm > 1.0) {
            throw new IllegalArgumentException("smoothness must be in [0.0, 1.0], got " + sm);
        }

        Double st = options != null ? options.startTime : null;
        if (st != null && !Double.isFinite(st)) {
            throw new IllegalArgumentException("startTime must be finite, got " + st);
        }

        this.priors = parsed;
        this.m = parsed.length;
        this.priorsAreSeconds = options != null && options.priorsAreSeconds;
        this.smoothness = sm;
        this.originNanos = System.nanoTime();
        this.clockBase = st != null ? st : 0.0;
        this.stageCompleted = new boolean[m];
        this.stageDurations = new Double[m];
        this.completedRatios = new double[m];
        this.completedRatioCount = 0;
        this.lastT = st != null ? st : Double.NaN;
    }

    private double nowSeconds() {
        return clockBase + (System.nanoTime() - originNanos) * 1e-9;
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

    /** Pause the pipeline clock using the internal monotonic clock. */
    public void pause() {
        pause(nowSeconds());
    }

    /** Pause the pipeline clock without inflating ETA. */
    public void pause(double timestamp) {
        if (!Double.isNaN(pausedAt)) {
            return;
        }
        if (!Double.isFinite(timestamp)) {
            throw new IllegalArgumentException("timestamp must be finite, got " + timestamp);
        }
        pausedAt = timestamp;
    }

    /** Resume the pipeline clock using the internal monotonic clock. */
    public void resume() {
        resume(nowSeconds());
    }

    /** Resume the pipeline clock after {@link #pause(double)}. */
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

    /** Mark the currently active stage as complete using the internal monotonic clock. */
    public void finishStage() {
        finishStage(nowSeconds());
    }

    /** Mark the currently active stage as complete and record its duration. */
    public void finishStage(double timestamp) {
        if (activeIdx < 0 || activeEta == null) {
            return;
        }
        finishStageAtEffectiveTime(effectiveTime(timestamp));
    }

    private void finishStageAtEffectiveTime(double t) {
        double dur = Math.max(t - activeStartT, 0.0);
        int idx = activeIdx;
        if (!stageCompleted[idx]) {
            stageCompleted[idx] = true;
            stageDurations[idx] = dur;
            if (dur > 0.0) {
                completedRatios[completedRatioCount++] = dur / priors[idx];
            }
        }
        activeEta = null;
        activeIdx = -1;
        lastT = t;
        if (isDone()) {
            dispEta = 0.0;
        }
    }

    /** Start stage {@code index} with work {@code total} using the internal monotonic clock. */
    public void startStage(int index, double total) {
        startStage(index, total, 0.0, nowSeconds());
    }

    /** Start stage {@code index} with work {@code total} at an explicit timestamp. */
    public void startStage(int index, double total, double timestamp) {
        startStage(index, total, 0.0, timestamp);
    }

    /** Start stage {@code index} with work {@code total}, {@code initial} offset, and timestamp. */
    public void startStage(int index, double total, double initial, double timestamp) {
        if (index < 0 || index >= m) {
            throw new IllegalArgumentException(
                    "stage index must be in [0, " + (m - 1) + "], got " + index);
        }
        double t = effectiveTime(timestamp);
        SmartEta nextEta = new SmartEta(
                total,
                new SmartEta.Options()
                        .smoothness(0.0)
                        .initial(initial)
                        .startTime(t));
        if (activeIdx >= 0 && activeEta != null) {
            finishStageAtEffectiveTime(t);
        }
        activeIdx = index;
        activeStartT = t;
        activeEta = nextEta;
        lastT = t;
    }

    /** Dynamically update total work of the currently active stage. */
    public void setStageTotal(double total) {
        if (activeEta == null) {
            throw new IllegalStateException("no active stage; call startStage() first");
        }
        activeEta.setTotal(total);
    }

    private double computeFutureEta(double curEl, double curFrac, double curRem) {
        double remPriors = 0.0;
        for (int j = 0; j < m; j++) {
            if (j != activeIdx && !stageCompleted[j]) {
                remPriors += priors[j];
            }
        }
        if (remPriors <= 0.0) {
            return 0.0;
        }

        double curP = priors[activeIdx];
        double curRatio = (curEl + curRem) / curP;

        if (priorsAreSeconds) {
            int n = completedRatioCount;
            boolean includeCur = curFrac > CUR_STAGE_FRAC_SEC;
            int totalN = n + (includeCur ? 1 : 0);
            double scale;
            if (totalN == 0) {
                scale = 1.0;
            } else {
                double[] logVals = new double[totalN];
                double[] weights = new double[totalN];
                double wTot = 0.0;
                double wLogSum = 0.0;
                for (int j = 0; j < n; j++) {
                    double lv = Math.log(Math.max(completedRatios[j], MIN_RATIO));
                    logVals[j] = lv;
                    weights[j] = 1.0;
                    wTot += 1.0;
                    wLogSum += lv;
                }
                if (includeCur) {
                    double lv = Math.log(Math.max(curRatio, MIN_RATIO));
                    double w = Math.min(1.0, curFrac * CUR_STAGE_WEIGHT_MULT);
                    logVals[n] = lv;
                    weights[n] = w;
                    wTot += w;
                    wLogSum += w * lv;
                }
                double logMean = wLogSum / wTot;
                double effKappa;
                if (totalN >= 2) {
                    double varSum = 0.0;
                    for (int j = 0; j < totalN; j++) {
                        double diff = logVals[j] - logMean;
                        varSum += weights[j] * diff * diff;
                    }
                    double var = varSum / wTot;
                    effKappa = MULTI_KAPPA_BASE + MULTI_KAPPA_VAR_MULT * var;
                } else {
                    effKappa = SINGLE_KAPPA_BASE + SINGLE_KAPPA_LOG_MULT * Math.abs(logMean);
                }
                scale = Math.exp((wTot * logMean) / (wTot + effKappa));
            }
            return remPriors * scale;
        }

        // Relative weights mode (no prior seconds, e.g. ML epochs).
        double scale;
        if (completedRatioCount == 0) {
            scale = curRatio;
        } else {
            double emaR = completedRatios[0];
            for (int j = 1; j < completedRatioCount; j++) {
                double r = completedRatios[j];
                if (j == 1 && completedRatios[0] > WARMUP_RATIO * r) {
                    emaR = r;
                } else {
                    emaR = (1.0 - EMA_ALPHA) * emaR + EMA_ALPHA * r;
                }
            }

            if (completedRatioCount == 1
                    && curFrac > WARMUP_LIVE_FRAC
                    && completedRatios[0] > WARMUP_RATIO * curRatio) {
                double wCur = Math.min(WARMUP_LIVE_CAP, curFrac * WARMUP_LIVE_MULT);
                scale = (1.0 - wCur) * emaR + wCur * curRatio;
            } else if (curFrac > WEIGHT_CUR_FRAC) {
                double wCur = WEIGHT_CUR_MULT * curFrac;
                scale = (1.0 - wCur) * emaR + wCur * curRatio;
            } else {
                scale = emaR;
            }
        }
        return remPriors * scale;
    }

    /** Update active stage progress using the internal monotonic clock. */
    public Double update(double completed) {
        return update(completed, nowSeconds());
    }

    /** Update active stage progress and return total pipeline ETA in seconds. */
    public Double update(double completed, double timestamp) {
        if (activeEta == null || activeIdx < 0) {
            throw new IllegalStateException("no active stage; call startStage() first");
        }
        double t = effectiveTime(timestamp);
        double dt = Double.isNaN(lastT) ? 0.0 : (t - lastT);
        lastT = t;

        Double curRem = activeEta.update(completed, t);
        if (curRem == null) {
            return getEtaSeconds();
        }

        double curEl = Math.max(t - activeStartT, 0.0);
        double curFrac = activeEta.getProgress();
        double futureEta = computeFutureEta(curEl, curFrac, curRem);
        double rawEta = curRem + futureEta;

        if (smoothness > 0.0 && !Double.isNaN(dispEta) && dt > 0.0) {
            double expected = Math.max(dispEta - dt, 0.0);
            double tauDisp = 1.0 + 6.0 * smoothness;
            double aDisp = 1.0 - Math.exp(-dt / tauDisp);
            dispEta = expected + aDisp * (rawEta - expected);
        } else {
            dispEta = rawEta;
        }

        return dispEta;
    }

    /** Advance active stage progress by delta using the internal monotonic clock. */
    public Double advance(double delta) {
        return advance(delta, nowSeconds());
    }

    /** Advance active stage progress by delta and return total pipeline ETA. */
    public Double advance(double delta, double timestamp) {
        if (activeEta == null) {
            throw new IllegalStateException("no active stage; call startStage() first");
        }
        return update(activeEta.getCompleted() + delta, timestamp);
    }

    /** Side-effect-free pipeline ETA query using the internal monotonic clock. */
    public Double predict() {
        return predict(nowSeconds());
    }

    /** Side-effect-free pipeline ETA query for high-frequency UI render loops. */
    public Double predict(double timestamp) {
        if (isDone()) {
            return 0.0;
        }
        if (activeEta == null || activeIdx < 0) {
            return getEtaSeconds();
        }
        double t = effectiveTime(timestamp);
        Double curRem = activeEta.predict(t);
        if (curRem == null) {
            return getEtaSeconds();
        }
        double curEl = Math.max(t - activeStartT, 0.0);
        double curFrac = activeEta.getProgress();
        return curRem + computeFutureEta(curEl, curFrac, curRem);
    }

    /** Format current total pipeline ETA using the standard smart-eta formatter. */
    public String formatEta() {
        return SmartEta.formatEta(getEtaSeconds());
    }

    public Double getEtaSeconds() { return Double.isNaN(dispEta) ? null : dispEta; }

    public Double getStageEtaSeconds() {
        return activeEta != null ? activeEta.getEtaSeconds() : null;
    }

    public int getStageIndex() { return activeIdx; }
    public int getStageCount() { return m; }

    public double getProgress() {
        double totalW = 0.0;
        double doneW = 0.0;
        for (int j = 0; j < m; j++) {
            totalW += priors[j];
            if (stageCompleted[j]) {
                doneW += priors[j];
            } else if (j == activeIdx && activeEta != null) {
                doneW += priors[j] * activeEta.getProgress();
            }
        }
        double ratio = doneW / totalW;
        return Math.min(Math.max(ratio, 0.0), 1.0);
    }

    public boolean isDone() {
        for (int j = 0; j < m; j++) {
            if (!stageCompleted[j]) {
                return false;
            }
        }
        return true;
    }

    public boolean isPaused() { return !Double.isNaN(pausedAt); }

    /** Recorded actual duration (seconds) of each completed stage, or {@code null} if unfinished. */
    public Double[] getStageDurations() { return Arrays.copyOf(stageDurations, m); }

    @Override
    public String toString() {
        return String.format(
                Locale.ROOT,
                "StageEta(stage=%d/%d, %.1f%%, eta=%s)",
                activeIdx,
                m,
                getProgress() * 100.0,
                formatEta());
    }
}
