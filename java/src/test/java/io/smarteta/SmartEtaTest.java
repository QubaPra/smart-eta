package io.smarteta;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Locale;

public final class SmartEtaTest {

    private static int passed = 0;

    private static void check(boolean cond, String msg) {
        if (!cond) {
            throw new AssertionError("FAIL: " + msg);
        }
    }

    private static int findKey(String s, int from, int end, String key) {
        String pat = "\"" + key + "\"";
        int idx = s.indexOf(pat, from);
        if (idx < 0 || idx >= end) return -1;
        int colon = s.indexOf(':', idx + pat.length());
        if (colon < 0 || colon >= end) return -1;
        int p = colon + 1;
        while (p < end && Character.isWhitespace(s.charAt(p))) p++;
        return p;
    }

    private static double parseDouble(String s, int pos) {
        int p = pos;
        while (p < s.length()) {
            char c = s.charAt(p);
            if ((c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E') {
                p++;
            } else {
                break;
            }
        }
        return Double.parseDouble(s.substring(pos, p));
    }

    private static String parseString(String s, int pos) {
        check(s.charAt(pos) == '"', "expected quote");
        int end = s.indexOf('"', pos + 1);
        check(end > pos, "unterminated string");
        return s.substring(pos + 1, end);
    }

    private static boolean parseBoolean(String s, int pos) {
        if (s.startsWith("true", pos)) return true;
        if (s.startsWith("false", pos)) return false;
        throw new AssertionError("FAIL: expected boolean at " + pos);
    }

    private static int findMatchingBracket(String s, int openPos, char openCh, char closeCh) {
        check(s.charAt(openPos) == openCh, "expected " + openCh);
        int depth = 0;
        boolean inStr = false;
        for (int i = openPos; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '"' && (i == 0 || s.charAt(i - 1) != '\\')) {
                inStr = !inStr;
            } else if (!inStr) {
                if (c == openCh) depth++;
                else if (c == closeCh) {
                    depth--;
                    if (depth == 0) return i;
                }
            }
        }
        throw new AssertionError("FAIL: unmatched " + openCh);
    }

    private static double[] parseDoubleArray(String s, int openPos) {
        int closePos = findMatchingBracket(s, openPos, '[', ']');
        String inner = s.substring(openPos + 1, closePos).trim();
        if (inner.isEmpty()) return new double[0];
        String[] parts = inner.split(",");
        double[] out = new double[parts.length];
        for (int i = 0; i < parts.length; i++) {
            out[i] = Double.parseDouble(parts[i].trim());
        }
        return out;
    }

    private static void testParitySpecVectors() throws Exception {
        String json = new String(
                Files.readAllBytes(Paths.get("../spec/test_vectors.json")),
                StandardCharsets.UTF_8);
        int casesStart = findKey(json, 0, json.length(), "cases");
        check(casesStart >= 0, "cases key");
        int end = findMatchingBracket(json, casesStart, '[', ']');
        int cur = casesStart + 1;
        int cases = 0;
        int steps = 0;

        while (cur < end) {
            int nameP = findKey(json, cur, end, "name");
            if (nameP < 0) break;
            String name = parseString(json, nameP);

            int totP = findKey(json, nameP, end, "total");
            int stP = findKey(json, totP, end, "start_time");
            int smP = findKey(json, stP, end, "smoothness");
            int miP = findKey(json, smP, end, "min_update_interval");
            int stepsP = findKey(json, miP, end, "steps");
            int arrEnd = findMatchingBracket(json, stepsP, '[', ']');
            check(arrEnd > stepsP, "steps array end");

            SmartEta.Options opts = new SmartEta.Options()
                    .startTime(parseDouble(json, stP))
                    .smoothness(parseDouble(json, smP))
                    .minUpdateInterval(parseDouble(json, miP));
            SmartEta eta = new SmartEta(parseDouble(json, totP), opts);

            int sc = stepsP + 1;
            while (sc < arrEnd) {
                int objStart = json.indexOf('{', sc);
                if (objStart < 0 || objStart >= arrEnd) break;
                int objEnd = findMatchingBracket(json, objStart, '{', '}');

                int compP = findKey(json, objStart, objEnd, "completed");
                int tsP = findKey(json, objStart, objEnd, "timestamp");
                int expP = findKey(json, objStart, objEnd, "expected_eta");
                int fmtP = findKey(json, objStart, objEnd, "expected_formatted");
                int p10P = findKey(json, objStart, objEnd, "expected_p10");
                int p90P = findKey(json, objStart, objEnd, "expected_p90");
                int rngP = findKey(json, objStart, objEnd, "expected_range");

                double completed = parseDouble(json, compP);
                double ts = parseDouble(json, tsP);
                String wantFmt = parseString(json, fmtP);
                String wantRange = parseString(json, rngP);

                Double gotEta = eta.update(completed, ts);
                if (json.startsWith("null", expP)) {
                    check(gotEta == null, name + " t=" + ts + " expected null");
                } else {
                    double wantEta = parseDouble(json, expP);
                    check(gotEta != null && Math.abs(gotEta - wantEta) <= 1e-6,
                            name + " t=" + ts + " got=" + gotEta + " want=" + wantEta);
                }

                String gotFmt = eta.formatEta();
                check(wantFmt.equals(gotFmt),
                        name + " t=" + ts + " fmt got=" + gotFmt + " want=" + wantFmt);

                Double gotP10 = eta.getEtaP10();
                Double gotP90 = eta.getEtaP90();
                double[] bounds = eta.getEtaBounds();
                if (json.startsWith("null", p10P)) {
                    check(gotP10 == null && gotP90 == null && bounds == null,
                            name + " t=" + ts + " expected null bounds");
                } else {
                    double wantP10 = parseDouble(json, p10P);
                    double wantP90 = parseDouble(json, p90P);
                    check(gotP10 != null && Math.abs(gotP10 - wantP10) <= 1e-6,
                            name + " t=" + ts + " p10 got=" + gotP10 + " want=" + wantP10);
                    check(gotP90 != null && Math.abs(gotP90 - wantP90) <= 1e-6,
                            name + " t=" + ts + " p90 got=" + gotP90 + " want=" + wantP90);
                    check(bounds != null && bounds.length == 2
                            && Math.abs(bounds[0] - wantP10) <= 1e-6
                            && Math.abs(bounds[1] - wantP90) <= 1e-6,
                            name + " t=" + ts + " getEtaBounds mismatch");
                }

                String gotRange = eta.formatEtaRange();
                check(wantRange.equals(gotRange),
                        name + " t=" + ts + " range got=" + gotRange + " want=" + wantRange);

                steps++;
                sc = objEnd + 1;
            }
            cases++;
            cur = arrEnd + 1;
        }
        check(cases == 6 && steps > 50, "all 6 spec cases parsed");
        System.out.printf(Locale.ROOT, "  [PASS] java_exact_1_to_1_parity (%d cases, %d steps)%n", cases, steps);
        passed++;
    }

    private static void testMultiFactorParitySpecVectors() throws Exception {
        String json = new String(
                Files.readAllBytes(Paths.get("../spec/test_vectors.json")),
                StandardCharsets.UTF_8);
        int sectionStart = findKey(json, 0, json.length(), "multifactor_cases");
        check(sectionStart >= 0, "multifactor_cases key");
        int end = findMatchingBracket(json, sectionStart, '[', ']');
        int cur = sectionStart + 1;
        int cases = 0;
        int steps = 0;

        while (cur < end) {
            int nameP = findKey(json, cur, end, "name");
            if (nameP < 0) break;
            String name = parseString(json, nameP);

            int totalsP = findKey(json, nameP, end, "totals");
            double[] totals = parseDoubleArray(json, totalsP);
            int smP = findKey(json, totalsP, end, "smoothness");
            int stP = findKey(json, smP, end, "start_time");
            int stepsP = findKey(json, stP, end, "steps");
            int arrEnd = findMatchingBracket(json, stepsP, '[', ']');

            MultiFactorEta.Options opts = new MultiFactorEta.Options()
                    .smoothness(parseDouble(json, smP))
                    .startTime(parseDouble(json, stP));
            MultiFactorEta eta = new MultiFactorEta(totals, opts);

            int sc = stepsP + 1;
            while (sc < arrEnd) {
                int objStart = json.indexOf('{', sc);
                if (objStart < 0 || objStart >= arrEnd) break;
                int objEnd = findMatchingBracket(json, objStart, '{', '}');

                int compP = findKey(json, objStart, objEnd, "completed");
                int tsP = findKey(json, compP, objEnd, "timestamp");
                int expP = findKey(json, tsP, objEnd, "expected_eta");
                int fmtP = findKey(json, expP, objEnd, "expected_formatted");

                double[] completed = parseDoubleArray(json, compP);
                double ts = parseDouble(json, tsP);
                String wantFmt = parseString(json, fmtP);

                Double gotEta = eta.update(completed, ts);
                if (json.startsWith("null", expP)) {
                    check(gotEta == null, name + " t=" + ts + " expected null");
                } else {
                    double wantEta = parseDouble(json, expP);
                    check(gotEta != null && Math.abs(gotEta - wantEta) <= 1e-6,
                            name + " t=" + ts + " got=" + gotEta + " want=" + wantEta);
                }

                String gotFmt = eta.formatEta();
                check(wantFmt.equals(gotFmt),
                        name + " t=" + ts + " fmt got=" + gotFmt + " want=" + wantFmt);
                steps++;
                sc = objEnd + 1;
            }
            cases++;
            cur = arrEnd + 1;
        }
        check(cases == 3 && steps == 22, "all 3 multifactor cases parsed");
        System.out.printf(Locale.ROOT, "  [PASS] java_multifactor_parity (%d cases, %d steps)%n", cases, steps);
        passed++;
    }

    private static void testStageParitySpecVectors() throws Exception {
        String json = new String(
                Files.readAllBytes(Paths.get("../spec/test_vectors.json")),
                StandardCharsets.UTF_8);
        int sectionStart = findKey(json, 0, json.length(), "stage_cases");
        check(sectionStart >= 0, "stage_cases key");
        int end = findMatchingBracket(json, sectionStart, '[', ']');
        int cur = sectionStart + 1;
        int cases = 0;
        int steps = 0;

        while (cur < end) {
            int nameP = findKey(json, cur, end, "name");
            if (nameP < 0) break;
            String name = parseString(json, nameP);

            int priorsP = findKey(json, nameP, end, "priors");
            double[] priors = parseDoubleArray(json, priorsP);
            int secP = findKey(json, priorsP, end, "priors_are_seconds");
            boolean priorsAreSeconds = parseBoolean(json, secP);
            int smP = findKey(json, secP, end, "smoothness");
            int stepsP = findKey(json, smP, end, "steps");
            int arrEnd = findMatchingBracket(json, stepsP, '[', ']');

            StageEta.Options opts = new StageEta.Options()
                    .priorsAreSeconds(priorsAreSeconds)
                    .smoothness(parseDouble(json, smP));
            StageEta eta = new StageEta(priors, opts);

            int sc = stepsP + 1;
            while (sc < arrEnd) {
                int objStart = json.indexOf('{', sc);
                if (objStart < 0 || objStart >= arrEnd) break;
                int objEnd = findMatchingBracket(json, objStart, '{', '}');

                int actP = findKey(json, objStart, objEnd, "action");
                String action = parseString(json, actP);
                int tsP = findKey(json, objStart, objEnd, "timestamp");
                double ts = parseDouble(json, tsP);

                Double gotEta;
                if ("start".equals(action)) {
                    int idxP = findKey(json, objStart, objEnd, "index");
                    int totP = findKey(json, objStart, objEnd, "total");
                    int index = (int) parseDouble(json, idxP);
                    double total = parseDouble(json, totP);
                    eta.startStage(index, total, ts);
                    sc = objEnd + 1;
                    continue;
                } else if ("update".equals(action)) {
                    int compP = findKey(json, objStart, objEnd, "completed");
                    double completed = parseDouble(json, compP);
                    gotEta = eta.update(completed, ts);
                } else if ("finish".equals(action)) {
                    eta.finishStage(ts);
                    gotEta = eta.getEtaSeconds();
                } else {
                    throw new AssertionError("FAIL: unknown action " + action);
                }

                int expP = findKey(json, objStart, objEnd, "expected_eta");
                int fmtP = findKey(json, objStart, objEnd, "expected_formatted");
                String wantFmt = parseString(json, fmtP);

                if (json.startsWith("null", expP)) {
                    check(gotEta == null, name + " t=" + ts + " expected null");
                } else {
                    double wantEta = parseDouble(json, expP);
                    check(gotEta != null && Math.abs(gotEta - wantEta) <= 1e-6,
                            name + " t=" + ts + " got=" + gotEta + " want=" + wantEta);
                }

                String gotFmt = eta.formatEta();
                check(wantFmt.equals(gotFmt),
                        name + " t=" + ts + " fmt got=" + gotFmt + " want=" + wantFmt);
                steps++;
                sc = objEnd + 1;
            }
            cases++;
            cur = arrEnd + 1;
        }
        check(cases == 3 && steps == 26, "all 3 stage cases parsed");
        System.out.printf(Locale.ROOT, "  [PASS] java_stage_parity (%d cases, %d steps)%n", cases, steps);
        passed++;
    }

    private static void testMultiFactorLifecycle() throws Exception {
        // Validation
        boolean threw = false;
        try {
            new MultiFactorEta(new double[0]);
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check(threw, "empty totals throws");

        threw = false;
        try {
            new MultiFactorEta(new double[]{100.0, -1.0});
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check(threw, "negative total throws");

        threw = false;
        try {
            new MultiFactorEta(new double[]{100.0}, new MultiFactorEta.Options().smoothness(1.5));
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check(threw, "invalid smoothness throws");

        // Pause/resume, advance, predict, setTotals, stall, reset
        MultiFactorEta mf = new MultiFactorEta(
                new double[]{100.0, 200.0},
                new MultiFactorEta.Options().startTime(0.0));
        check(mf.getEtaSeconds() == null && !mf.isDone() && !mf.isPaused() && !mf.isStalled(), "initial state");
        Double e1 = mf.update(new double[]{10.0, 20.0}, 2.0);
        check(e1 != null && Math.abs(e1 - 18.0) < 1e-6, "first update");
        check(Math.abs(mf.getProgress() - 0.1) < 1e-9, "progress");
        check(Math.abs(mf.getElapsed() - 2.0) < 1e-9, "elapsed");

        // Predict decays smoothly without mutating state
        Double p1 = mf.predict(4.0);
        check(p1 != null && Math.abs(p1 - 16.0) < 1e-6, "predict 4.0");
        check(Math.abs(mf.getEtaSeconds() - 18.0) < 1e-6, "predict side-effect free");

        // Pause/resume preserves effective clock
        mf.pause(2.0);
        check(mf.isPaused(), "isPaused true");
        mf.resume(12.0);
        check(!mf.isPaused(), "isPaused false");
        Double e2 = mf.advance(new double[]{10.0, 20.0}, 14.0);
        check(e2 != null && Math.abs(e2 - 16.0) < 1e-6, "advance after pause/resume");

        // Stall detection
        mf.update(new double[]{20.0, 40.0}, 17.0);
        check(mf.isStalled(), "stalled after 3s with zero delta");

        // Dynamic setTotals
        mf.setTotals(new double[]{200.0, 400.0});
        check(mf.getWeights().length == 2 && mf.getDimensionCount() == 2, "weights and dim count");
        check(!mf.isDone(), "not done after doubling totals");

        // Complete
        Double doneEta = mf.update(new double[]{200.0, 400.0}, 25.0);
        check(doneEta != null && doneEta == 0.0 && mf.isDone() && !mf.isStalled(), "completed");
        check(Double.valueOf(0.0).equals(mf.predict(30.0)), "predict when done");

        // Reset
        mf.reset(new double[]{50.0}, new double[]{25.0}, 10.0);
        check(mf.getDimensionCount() == 1 && Math.abs(mf.getProgress() - 0.5) < 1e-9 && !mf.isDone(), "reset");

        // Monotonic clock smoke test
        MultiFactorEta mono = new MultiFactorEta(new double[]{100.0, 100.0});
        Thread.sleep(15);
        Double em = mono.advance(new double[]{10.0, 10.0});
        check(em != null && em > 0.0, "monotonic multifactor advance");

        System.out.println("  [PASS] java_multifactor_lifecycle");
        passed++;
    }

    private static void testStageLifecycle() throws Exception {
        // Validation
        boolean threw = false;
        try {
            new StageEta(new double[0]);
        } catch (IllegalArgumentException e) {
            threw = true;
        }
        check(threw, "empty priors throws");

        StageEta st = new StageEta(
                new double[]{10.0, 20.0},
                new StageEta.Options().priorsAreSeconds(true).smoothness(0.0).startTime(0.0));
        check(st.getStageIndex() == -1 && st.getStageCount() == 2 && !st.isDone(), "initial stage state");

        threw = false;
        try {
            st.update(10.0, 1.0);
        } catch (IllegalStateException e) {
            threw = true;
        }
        check(threw, "update without active stage throws");

        st.startStage(0, 100.0, 0.0);
        check(st.getStageIndex() == 0, "stage 0 active");
        Double e1 = st.update(50.0, 5.0);
        check(e1 != null && e1 > 0.0 && st.getStageEtaSeconds() != null, "stage 0 update");
        check(Math.abs(st.getProgress() - (5.0 / 30.0)) < 1e-9, "weighted progress");

        // Dynamic stage total and advance
        st.setStageTotal(200.0);
        Double e2 = st.advance(50.0, 10.0);
        check(e2 != null && e2 > 0.0, "stage 0 advance after setStageTotal");

        // Predict
        Double p = st.predict(12.0);
        check(p != null && p >= 0.0, "stage predict");

        // Pause / resume
        st.pause(12.0);
        check(st.isPaused(), "stage paused");
        st.resume(22.0);
        check(!st.isPaused(), "stage resumed");

        // Auto-finish stage 0 on startStage(1)
        st.startStage(1, 100.0, 30.0);
        check(st.getStageIndex() == 1, "stage 1 active");
        Double[] durs = st.getStageDurations();
        check(durs.length == 2 && durs[0] != null && Math.abs(durs[0] - 20.0) < 1e-6 && durs[1] == null,
                "stage 0 duration excludes 10s pause");

        st.update(100.0, 50.0);
        st.finishStage(50.0);
        check(st.isDone() && Double.valueOf(0.0).equals(st.getEtaSeconds())
                && Double.valueOf(0.0).equals(st.predict(60.0)), "all stages done");
        check(Math.abs(st.getProgress() - 1.0) < 1e-9, "progress 1.0");

        // Monotonic clock smoke test
        StageEta mono = new StageEta(new double[]{1.0, 1.0});
        mono.startStage(0, 100.0);
        Thread.sleep(15);
        Double em = mono.advance(20.0);
        check(em != null && em > 0.0, "monotonic stage advance");

        System.out.println("  [PASS] java_stage_lifecycle");
        passed++;
    }

    private static void testValidationAndAtomicReset() {
        double[] badTotals = {-1.0, Double.NaN, Double.POSITIVE_INFINITY};
        for (double bad : badTotals) {
            boolean threw = false;
            try {
                new SmartEta(bad);
            } catch (IllegalArgumentException e) {
                threw = true;
            }
            check(threw, "invalid total " + bad);
        }

        SmartEta eta = new SmartEta(100.0, new SmartEta.Options().startTime(0.0).smoothness(0.5).minUpdateInterval(0.25));
        Double e1 = eta.update(40.0, 2.0);
        check(e1 != null, "valid update");

        boolean resetThrew = false;
        try {
            eta.reset(-5.0, 0.0);
        } catch (IllegalArgumentException e) {
            resetThrew = true;
        }
        check(resetThrew && eta.getCompleted() == 40.0 && e1.equals(eta.getEtaSeconds()), "atomic reset");

        eta.reset(200.0, 10.0);
        check(eta.getTotal() == 200.0 && eta.getCompleted() == 0.0
                && eta.getSmoothness() == 0.5 && eta.getMinUpdateInterval() == 0.25, "reset preserved");
        eta.reset();
        check(eta.getTotal() == 200.0 && eta.getCompleted() == 0.0, "0-arg reset");

        // Smoothness clamping and invalid options validation
        SmartEta clamped = new SmartEta(100.0, new SmartEta.Options().smoothness(5.0));
        check(clamped.getSmoothness() == 1.0, "smoothness clamped to 1.0");
        boolean badOpt = false;
        try {
            new SmartEta(100.0, new SmartEta.Options().minUpdateInterval(-0.1));
        } catch (IllegalArgumentException e) {
            badOpt = true;
        }
        check(badOpt, "negative minUpdateInterval throws");
        System.out.println("  [PASS] java_validation_and_atomic_reset");
        passed++;
    }

    private static void testMonotonicClockAndEdgeCases() throws Exception {
        SmartEta eta = new SmartEta(1000.0, new SmartEta.Options().startTime(100.0));
        Thread.sleep(15);
        Double e1 = eta.update(100.0);
        check(e1 != null && e1 > 0.0, "monotonic update with positive startTime");
        Thread.sleep(15);
        Double e2 = eta.advance(100.0);
        check(e2 != null && e2 > 0.0 && eta.getCompleted() == 200.0, "monotonic advance");

        SmartEta z = new SmartEta(0.0);
        check(z.isFinished() && z.getProgress() == 1.0 && Double.valueOf(0.0).equals(z.getEtaSeconds()), "zero total");

        SmartEta edge = new SmartEta(100.0, new SmartEta.Options().startTime(-0.0).smoothness(-0.0));
        check(Double.doubleToRawLongBits(edge.getSmoothness()) == 0L, "-0.0 normalized");
        edge.update(-0.0, 0.0);
        check(!edge.toString().contains("-0.0%"), "no -0.0%");
        Double valid = edge.update(20.0, 2.0);
        check(valid != null, "valid");
        check(valid.equals(edge.update(Double.NaN, 3.0)), "NaN ignored");
        check(valid.equals(edge.update(30.0, 1.0)), "backward t ignored");
        check(valid.equals(edge.advance(Double.NaN, 3.0)), "NaN advance ignored");

        System.out.println("  [PASS] java_monotonic_clock_and_edge_cases");
        passed++;
    }

    private static void testLocaleInvariantFormattingAndSnapshot() {
        Locale prev = Locale.getDefault();
        try {
            // Stress-test under Polish comma-decimal locale!
            Locale.setDefault(Locale.forLanguageTag("pl-PL"));

            check("--:--".equals(SmartEta.formatEta(null)), "null");
            check("--:--".equals(SmartEta.formatEta(Double.NaN)), "NaN");
            check("--:--".equals(SmartEta.formatEta(Double.POSITIVE_INFINITY)), "Inf");
            check("--:--".equals(SmartEta.formatEta(9007199254740992.0)), "2^53");
            check("0s".equals(SmartEta.formatEta(-5.0)), "-5");
            check("45s".equals(SmartEta.formatEta(44.5)), "44.5");
            check("1m 00s".equals(SmartEta.formatEta(59.5)), "59.5");
            check("1h 00m".equals(SmartEta.formatEta(3599.9)), "3599.9");
            check("1d 00h".equals(SmartEta.formatEta(86399.9)), "86399.9");
            check("1d 01h".equals(SmartEta.formatEta(90000.0)), "90000");

            check("--:--".equals(SmartEta.formatEtaRange((Double) null, null)), "null range");
            check("--:--".equals(SmartEta.formatEtaRange(Double.NaN, 10.0)), "NaN range");
            check("10s".equals(SmartEta.formatEtaRange(10.0, 10.2)), "collapsed range");
            check("31s - 3m 25s".equals(SmartEta.formatEtaRange(31.0, 205.0)), "normal range");

            check("-- B/s".equals(SmartEta.formatSpeed(null, "B")), "null speed B");
            check("-- items/s".equals(SmartEta.formatSpeed(null, "items")), "null speed items");
            check("0.0 B/s".equals(SmartEta.formatSpeed(-0.0, "B")), "-0.0 speed");
            check("2.5 TB/s".equals(SmartEta.formatSpeed(2.5 * Math.pow(1024.0, 4), "B")), "TB/s");
            check("12.3 items/s".equals(SmartEta.formatSpeed(12.34, "items")), "items/s");

            SmartEta a = new SmartEta(100.0, new SmartEta.Options().startTime(0.0));
            SmartEta b = new SmartEta(100.0, new SmartEta.Options().startTime(0.0));
            a.update(50.0, 1.0);
            b.update(50.0, 1.0);
            SmartEta.Snapshot sa = a.snapshot();
            SmartEta.Snapshot sb = b.snapshot();
            check(sa.equals(sb) && sa.hashCode() == sb.hashCode(), "Snapshot equality");
            check(sa.etaP10 != null && sa.etaP90 != null && sa.etaP10 <= sa.etaP90, "Snapshot bounds");
            check(sa.toString().contains("50.0%"), "Snapshot dot decimal");
            check(a.toString().contains("50.0%"), "SmartEta dot decimal");
            Long ms = a.getEtaMillis();
            check(ms != null && ms > 500L, "getEtaMillis");
            SmartEta huge = new SmartEta(1e30, new SmartEta.Options().startTime(0.0));
            huge.update(1.0, 1.0);
            check(huge.getEtaMillis() == null, "getEtaMillis overflow returns null");
            check("-- B/s".equals(SmartEta.formatSpeed(Double.NaN, null)), "NaN speed with null unit");
        } finally {
            Locale.setDefault(prev);
        }
        System.out.println("  [PASS] java_locale_invariant_formatting_and_snapshot");
        passed++;
    }

    private static void testPerf() {
        SmartEta eta = new SmartEta(1e9, new SmartEta.Options().startTime(0.0));
        for (int i = 1; i <= 20_000; i++) eta.update(i * 10.0, i); // JIT warmup
        eta.reset(1e9, 0.0);

        final int n = 200_000;
        long t0 = System.nanoTime();
        double sink = 0.0;
        for (int i = 1; i <= n; i++) {
            double v = eta.updatePrimitive(i * 10.0, i);
            if (!Double.isNaN(v)) sink += v;
        }
        long dt = System.nanoTime() - t0;
        check(sink >= 0.0, "sink");
        System.out.printf(Locale.ROOT, "    Java SmartEta (HotSpot JIT): %.1f ns/update%n", (double) dt / n);
        System.out.println("  [PASS] java_perf");
        passed++;
    }

    public static void main(String[] args) throws Exception {
        testParitySpecVectors();
        testMultiFactorParitySpecVectors();
        testStageParitySpecVectors();
        testValidationAndAtomicReset();
        testMonotonicClockAndEdgeCases();
        testLocaleInvariantFormattingAndSnapshot();
        testMultiFactorLifecycle();
        testStageLifecycle();
        testPerf();
        System.out.printf(Locale.ROOT, "%nAll %d Java tests passed!%n", passed);
    }
}
