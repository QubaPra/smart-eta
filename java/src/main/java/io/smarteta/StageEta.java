package io.smarteta;

import java.util.Arrays;
import java.util.Locale;

/**
 * Zero-dependency ETA estimator for multi-stage pipelines and ML epochs
 * (Pure James-Stein + Fenton-Wilkinson).
 *
 * <p>Combines per-stage {@link SmartEta} (handling stalls, bursts, and speed drops
 * inside the active stage) with:
 * <ul>
 *   <li>When priors are estimated seconds ({@code priorsAreSeconds = true}): Pure
 *       James-Stein SNR Empirical Bayes shrinkage, Fenton-Wilkinson multi-stage sum
 *       correction, stall-discounted stage reliability weights, and smooth cold-start
 *       boundary prior.</li>
 *   <li>When priors are relative weights ({@code priorsAreSeconds = false}, e.g. ML
 *       epochs): stage-0 JIT/cache warmup detection (&gt;1.5x slower than stage 1),
 *       recency-weighted EMA, and shrunken linear drift tracking for thermal throttling.</li>
 * </ul>
 *
 * <p>Java 8+ and Android API 21+ safe (no {@code java.time} dependency).
 *
 * <p><strong>Thread safety:</strong> A single {@code StageEta} instance is not
 * thread-safe. Synchronize concurrent access externally if shared across threads.
 */
public final class StageEta {

    // Core tuned constants (exact 1:1 parity across all language ports).
    private static final double MIN_RATIO = 1e-4;
    private static final double COLD_PRIOR_FRAC = 0.20;
    private static final double COLD_PRIOR_TAU = 0.05;
    private static final double CUR_WEIGHT_HALF = 0.08;
    private static final double MIN_STALL_WEIGHT = 0.25;
    private static final double SEC_CUR_FRAC = 0.06;
    private static final double SEC_WARMUP_RATIO = 1.6;
    private static final double SEC_WARMUP_WEIGHT = 0.20;
    private static final double SINGLE_SIGMA_BASE = 0.50;
    private static final double SINGLE_SIGMA_LOG_MULT = 0.40;
    private static final double FW_SCALE = 0.40;
    private static final double FW_SIG_CAP = 0.60;
    private static final double WARMUP_RATIO = 1.5;
    private static final double EMA_ALPHA = 0.45;
    private static final double WARMUP_LIVE_FRAC = 0.25;
    private static final double WARMUP_LIVE_MULT = 1.2;
    private static final double WARMUP_LIVE_CAP = 0.85;
    private static final double WEIGHT_CUR_FRAC = 0.20;
    private static final double WEIGHT_CUR_MULT = 0.30;
    private static final double DRIFT_SHRINK_C = 2.5;
    private static final double DRIFT_MIN = -0.04;
    private static final double DRIFT_MAX = 0.05;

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
    private int activeStalledTicks;
    private int activeTotalTicks;
    private final boolean[] stageCompleted;
    private final Double[] stageDurations;
    private final double[] completedRatios;
    private final double[] completedLogRatios;
    private final double[] completedWeights;
    private final int[] completedIndices;
    private int completedRatioCount;
    private double lastScale = 1.0;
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
        this.completedLogRatios = new double[m];
        this.completedWeights = new double[m];
        this.completedIndices = new int[m];
        this.completedRatioCount = 0;
        this.lastScale = 1.0;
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
                double rDone = dur / priors[idx];
                double rho = 1.0 - ((double) activeStalledTicks / Math.max(activeTotalTicks, 1));
                int pos = completedRatioCount++;
                completedRatios[pos] = rDone;
                completedLogRatios[pos] = Math.log(Math.max(rDone, MIN_RATIO));
                completedWeights[pos] = Math.max(MIN_STALL_WEIGHT, rho * rho);
                completedIndices[pos] = idx;
            }
        }
        activeEta = null;
        activeIdx = -1;
        activeStalledTicks = 0;
        activeTotalTicks = 0;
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
        activeStalledTicks = 0;
        activeTotalTicks = 0;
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

    private double computeTotalEta(double curEl, double curFrac, double curRem, boolean mutateScale) {
        double curP = priors[activeIdx];

        // Cold-start prior ONLY when priorsAreSeconds = true
        double curRemEff;
        if (priorsAreSeconds && curFrac < COLD_PRIOR_FRAC) {
            double priorCurRem = Math.max(curP * lastScale - curEl, 0.0);
            double lamCold = Math.exp(-curFrac / COLD_PRIOR_TAU);
            curRemEff = (1.0 - lamCold) * curRem + lamCold * priorCurRem;
        } else {
            curRemEff = curRem;
        }

        double[] remList = new double[m];
        int remCount = 0;
        double pRem = 0.0;
        for (int j = 0; j < m; j++) {
            if (j != activeIdx && !stageCompleted[j]) {
                remList[remCount++] = priors[j];
                pRem += priors[j];
            }
        }
        if (pRem <= 0.0) {
            return curRemEff;
        }

        double curRatio = Math.max((curEl + curRemEff) / curP, MIN_RATIO);
        double curRho = 1.0 - ((double) activeStalledTicks / Math.max(activeTotalTicks, 1));
        double wCurBase = (curFrac * curFrac) / (curFrac * curFrac + CUR_WEIGHT_HALF);
        double wCur = wCurBase * Math.max(MIN_STALL_WEIGHT, curRho * curRho);

        if (priorsAreSeconds) {
            int n = completedRatioCount;
            boolean includeCur = curFrac > SEC_CUR_FRAC;
            int totalN = n + (includeCur ? 1 : 0);
            double[] ys = new double[totalN];
            double[] ws = new double[totalN];
            for (int j = 0; j < n; j++) {
                ys[j] = completedLogRatios[j];
                ws[j] = completedWeights[j];
            }
            if (n >= 2 && completedRatios[0] > SEC_WARMUP_RATIO * completedRatios[1]) {
                ws[0] = Math.min(ws[0], SEC_WARMUP_WEIGHT);
            }
            if (includeCur) {
                ys[n] = Math.log(curRatio);
                ws[n] = wCur;
            }

            double wSum = 0.0;
            for (int j = 0; j < totalN; j++) {
                wSum += ws[j];
            }

            double scale;
            if (wSum <= 1e-6) {
                scale = 1.0;
            } else {
                double wySum = 0.0;
                double wSq = 0.0;
                for (int j = 0; j < totalN; j++) {
                    wySum += ws[j] * ys[j];
                    wSq += ws[j] * ws[j];
                }
                double yBar = wySum / wSum;
                double nEff = (wSum * wSum) / Math.max(wSq, 1e-9);
                double sY2;
                double sigmaBar2;
                if (nEff >= 1.5 && totalN >= 2) {
                    double denom = Math.max(wSum - wSq / wSum, 0.5);
                    double varSum = 0.0;
                    for (int j = 0; j < totalN; j++) {
                        double diff = ys[j] - yBar;
                        varSum += ws[j] * diff * diff;
                    }
                    sY2 = varSum / denom;
                    sigmaBar2 = sY2 / wSum;
                } else {
                    sY2 = 0.15;
                    sigmaBar2 = SINGLE_SIGMA_BASE + SINGLE_SIGMA_LOG_MULT * Math.abs(yBar);
                }

                double tau2 = Math.max(0.0, yBar * yBar - sigmaBar2);
                double muEb = (tau2 + sigmaBar2) > 1e-9 ? (tau2 / (tau2 + sigmaBar2)) * yBar : 0.0;

                double deltaFw = 0.0;
                if (remCount >= 2 && sY2 > 1e-4 && nEff >= 1.5) {
                    double remSq = 0.0;
                    for (int j = 0; j < remCount; j++) {
                        remSq += remList[j] * remList[j];
                    }
                    double hRem = remSq / (pRem * pRem);
                    double sigCap = Math.min(sY2, FW_SIG_CAP);
                    deltaFw = FW_SCALE * (0.5 * sigCap - 0.5 * Math.log(1.0 + hRem * (Math.exp(sigCap) - 1.0)));
                }
                scale = Math.exp(muEb + deltaFw);
            }

            if (mutateScale) {
                lastScale = scale;
            }
            return curRemEff + pRem * scale;
        }

        // Relative weights mode (ML epochs / equal weights)
        if (completedRatioCount == 0) {
            double scale = curRatio;
            if (mutateScale) {
                lastScale = scale;
            }
            return curRemEff + pRem * scale;
        }

        int startK = (completedRatioCount >= 2 && completedRatios[0] > WARMUP_RATIO * completedRatios[1]) ? 1 : 0;
        int nEffY = completedRatioCount - startK;

        double emaR = completedRatios[startK];
        for (int j = startK + 1; j < completedRatioCount; j++) {
            emaR = (1.0 - EMA_ALPHA) * emaR + EMA_ALPHA * completedRatios[j];
        }

        double baseR;
        if (completedRatioCount == 1
                && curFrac > WARMUP_LIVE_FRAC
                && completedRatios[0] > WARMUP_RATIO * curRatio) {
            double wB = Math.min(WARMUP_LIVE_CAP, curFrac * WARMUP_LIVE_MULT);
            baseR = (1.0 - wB) * emaR + wB * curRatio;
        } else if (curFrac > WEIGHT_CUR_FRAC) {
            double wB = WEIGHT_CUR_MULT * curFrac;
            baseR = (1.0 - wB) * emaR + wB * curRatio;
        } else {
            baseR = emaR;
        }

        // Shrunken linear drift for thermal throttling in ML epochs
        double bEff = 0.0;
        if (nEffY >= 3) {
            double sumX = 0.0;
            double sumY = 0.0;
            for (int j = startK; j < completedRatioCount; j++) {
                sumX += completedIndices[j];
                sumY += completedLogRatios[j];
            }
            double xm = sumX / nEffY;
            double ym = sumY / nEffY;
            double sxx = 0.0;
            for (int j = startK; j < completedRatioCount; j++) {
                double dx = completedIndices[j] - xm;
                sxx += dx * dx;
            }
            if (sxx > 0.5) {
                double sxy = 0.0;
                for (int j = startK; j < completedRatioCount; j++) {
                    sxy += (completedIndices[j] - xm) * (completedLogRatios[j] - ym);
                }
                double bHat = sxy / sxx;
                double sse = 0.0;
                for (int j = startK; j < completedRatioCount; j++) {
                    double resid = completedLogRatios[j] - (ym + bHat * (completedIndices[j] - xm));
                    sse += resid * resid;
                }
                double s2 = sse / Math.max(nEffY - 2, 1);
                double seB = Math.sqrt(Math.max(s2 / sxx, 1e-8));
                double tStat = Math.abs(bHat) / Math.max(seB, 1e-3);
                double shrink = Math.max(0.0, 1.0 - DRIFT_SHRINK_C / Math.max(tStat * tStat, 1e-6));
                bEff = Math.max(DRIFT_MIN, Math.min(DRIFT_MAX, bHat * shrink));
            }
        }

        if (mutateScale) {
            lastScale = baseR;
        }

        double futureEta;
        if (Math.abs(bEff) > 1e-4) {
            futureEta = 0.0;
            for (int i = 0; i < remCount; i++) {
                int stepI = i + 1;
                futureEta += remList[i] * baseR * Math.exp(bEff * Math.min(stepI, 10));
            }
        } else {
            futureEta = pRem * baseR;
        }
        return curRemEff + futureEta;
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
        activeTotalTicks++;
        if (activeEta.isStalled()) {
            activeStalledTicks++;
        }
        if (curRem == null) {
            return getEtaSeconds();
        }

        double curEl = Math.max(t - activeStartT, 0.0);
        double curFrac = activeEta.getProgress();
        double rawEta = computeTotalEta(curEl, curFrac, curRem, true);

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
        return computeTotalEta(curEl, curFrac, curRem, false);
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
