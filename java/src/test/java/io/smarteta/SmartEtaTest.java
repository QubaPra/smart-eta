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

    private static void testParitySpecVectors() throws Exception {
        String json = new String(
                Files.readAllBytes(Paths.get("../spec/test_vectors.json")),
                StandardCharsets.UTF_8);
        int cur = 0;
        int end = json.length();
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
            int arrEnd = json.indexOf(']', stepsP);
            check(arrEnd > stepsP, "steps array end");

            SmartEta.Options opts = new SmartEta.Options()
                    .startTime(parseDouble(json, stP))
                    .smoothness(parseDouble(json, smP))
                    .minUpdateInterval(parseDouble(json, miP));
            SmartEta eta = new SmartEta(parseDouble(json, totP), opts);

            int sc = stepsP;
            while (sc < arrEnd) {
                int compP = findKey(json, sc, arrEnd, "completed");
                if (compP < 0) break;
                int tsP = findKey(json, compP, arrEnd, "timestamp");
                int expP = findKey(json, tsP, arrEnd, "expected_eta");
                int fmtP = findKey(json, expP, arrEnd, "expected_formatted");

                double completed = parseDouble(json, compP);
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
                sc = fmtP + 1;
            }
            cases++;
            cur = arrEnd + 1;
        }
        check(cases == 5 && steps > 30, "all 5 spec cases parsed");
        System.out.printf(Locale.ROOT, "  [PASS] java_exact_1_to_1_parity (%d cases, %d steps)%n", cases, steps);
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
        testValidationAndAtomicReset();
        testMonotonicClockAndEdgeCases();
        testLocaleInvariantFormattingAndSnapshot();
        testPerf();
        System.out.printf(Locale.ROOT, "%nAll %d Java tests passed!%n", passed);
    }
}
