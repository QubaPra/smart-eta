using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Threading;
using SmartEta;

internal static class Program
{
    private static int _passed;

    private static void Assert(bool cond, string msg)
    {
        if (!cond) throw new Exception("ASSERTION FAILED: " + msg);
    }

    private static void AssertThrows<TEx>(Action fn, string msg) where TEx : Exception
    {
        try
        {
            fn();
        }
        catch (TEx)
        {
            return;
        }
        throw new Exception($"Expected {typeof(TEx).Name}: {msg}");
    }

    private static void Run(string name, Action test)
    {
        test();
        _passed++;
        Console.WriteLine($"  [PASS] {name}");
    }

    private static int Main()
    {
        // Force Polish culture (decimal comma) to verify culture-invariant formatting!
        Thread.CurrentThread.CurrentCulture = new CultureInfo("pl-PL");

        Run("exact_1_to_1_parity_against_spec_vectors", () =>
        {
            string vectorsPath = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "spec", "test_vectors.json"));
            Assert(File.Exists(vectorsPath), $"Missing {vectorsPath}");
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(vectorsPath));
            JsonElement cases = doc.RootElement.GetProperty("cases");
            Assert(cases.GetArrayLength() >= 5, "expected >= 5 vector cases");

            foreach (JsonElement c in cases.EnumerateArray())
            {
                string name = c.GetProperty("name").GetString()!;
                double total = c.GetProperty("total").GetDouble();
                double startTime = c.GetProperty("start_time").GetDouble();
                double smoothness = c.TryGetProperty("smoothness", out var sm) ? sm.GetDouble() : 0.0;
                double minInterval = c.TryGetProperty("min_update_interval", out var mi) ? mi.GetDouble() : 0.0;

                var eta = new SmartEtaEstimator(total, new SmartEtaOptions(startTime, smoothness, minInterval));
                foreach (JsonElement step in c.GetProperty("steps").EnumerateArray())
                {
                    double comp = step.GetProperty("completed").GetDouble();
                    double ts = step.GetProperty("timestamp").GetDouble();
                    string expFmt = step.GetProperty("expected_formatted").GetString()!;
                    double? outVal = eta.Update(comp, ts);

                    JsonElement expEl = step.GetProperty("expected_eta");
                    if (expEl.ValueKind == JsonValueKind.Null)
                    {
                        Assert(!outVal.HasValue, $"{name} @ t={ts} expected null");
                    }
                    else
                    {
                        double exp = expEl.GetDouble();
                        Assert(outVal.HasValue, $"{name} @ t={ts} returned null");
                        double diff = Math.Abs(outVal!.Value - exp);
                        double tol = Math.Max(1e-6, Math.Abs(exp) * 1e-6);
                        Assert(diff <= tol, $"{name} @ t={ts}: got {outVal}, expected {exp}");
                    }
                    Assert(eta.FormatEta() == expFmt, $"{name} format @ t={ts}: got {eta.FormatEta()}, expected {expFmt}");
                }
            }
        });

        Run("rejects_invalid_options_and_reset_is_atomic", () =>
        {
            AssertThrows<ArgumentOutOfRangeException>(() => new SmartEtaEstimator(-1.0), "neg total");
            AssertThrows<ArgumentOutOfRangeException>(() => new SmartEtaEstimator(double.NaN), "nan total");
            AssertThrows<ArgumentOutOfRangeException>(() => new SmartEtaEstimator(100.0, new SmartEtaOptions(smoothness: double.NaN)), "nan smoothness");
            AssertThrows<ArgumentOutOfRangeException>(() => new SmartEtaEstimator(100.0, new SmartEtaOptions(minUpdateInterval: -0.1)), "neg interval");
            AssertThrows<ArgumentOutOfRangeException>(() => new SmartEtaEstimator(100.0, new SmartEtaOptions(startTime: double.PositiveInfinity)), "inf start");

            var eta = new SmartEtaEstimator(1000.0, new SmartEtaOptions(startTime: 0.0, smoothness: 0.4, minUpdateInterval: 0.2));
            double? e1 = eta.Update(200.0, 2.0);
            AssertThrows<ArgumentOutOfRangeException>(() => eta.Reset(500.0, double.NaN), "atomic reset");
            Assert(eta.Total == 1000.0 && eta.Completed == 200.0 && eta.EtaSeconds == e1, "state corrupted on failed reset");

            eta.Reset(startTime: 10.0);
            Assert(eta.Total == 1000.0 && eta.Completed == 0.0 && eta.Smoothness == 0.4 && eta.MinUpdateInterval == 0.2, "reset reuse");
        });

        Run("handles_nan_inf_backward_timestamps_and_sleep", () =>
        {
            var eta = new SmartEtaEstimator(1000.0, new SmartEtaOptions(startTime: 0.0));
            double? e1 = eta.Update(100.0, 1.0);
            Assert(e1.HasValue, "e1");
            Assert(eta.Update(double.NaN, 2.0) == e1, "nan completed");
            Assert(eta.Update(200.0, double.PositiveInfinity) == e1, "inf ts");
            Assert(eta.Advance(double.NaN, 2.0) == e1, "nan advance");
            Assert(eta.Update(150.0, 0.5) == e1, "backward ts");
            Assert(eta.Update(150.0, 1.0) == e1, "dup ts");
            double? wake = eta.Update(250.0, 3601.0);
            Assert(wake.HasValue && wake.Value > 0.0, "sleep resume");
        });

        Run("min_update_interval_state_consistency", () =>
        {
            var eta = new SmartEtaEstimator(1000.0, new SmartEtaOptions(startTime: 0.0, minUpdateInterval: 1.0));
            double? e1 = eta.Update(100.0, 1.0);
            double? f1 = eta.Advance(20.0, 1.3);
            Assert(f1 == eta.EtaSeconds && f1 == eta.Snapshot().EtaSeconds, "fast1 sync");
            Assert(Math.Abs(eta.ElapsedSeconds - 1.3) < 1e-9 && eta.Completed == 120.0, "fast1 elapsed/comp");
            double? f2 = eta.Advance(30.0, 1.6);
            Assert(f2 == eta.EtaSeconds && f2 < f1 && f1 < e1, "fast2 monotonic");
            eta.Update(110.0, 1.8);
            Assert(eta.Completed == 150.0, "no regression");
            double? prev = eta.EtaSeconds;
            Assert(eta.Update(160.0, 1.5) == prev, "backward in throttle");
            double? full = eta.Update(200.0, 2.0);
            Assert(full.HasValue && full == eta.EtaSeconds, "full after window");
        });

        Run("smoothness_no_lag_and_no_negative_debt", () =>
        {
            var steady = new SmartEtaEstimator(1000.0, new SmartEtaOptions(startTime: 0.0, smoothness: 0.6));
            for (int t = 1; t < 50; t++)
            {
                double? p = steady.Update(10.0 * t, t);
                Assert(p.HasValue && Math.Abs(p.Value - (100.0 - t)) < 1.0, "steady lag");
            }
            var slow = new SmartEtaEstimator(100.0, new SmartEtaOptions(startTime: 0.0, smoothness: 1.0));
            for (int t = 1; t < 10; t++) slow.Update(t * 10.0, t);
            for (int t = 10; t < 30; t++) Assert(slow.Update(95.0, t) >= 0.0, "non-neg");
            Assert(slow.IsStalled && slow.EtaSeconds > 0.0, "positive after stall");
        });

        Run("culture_invariant_formatting_timespan_and_tostring", () =>
        {
            Assert(SmartEtaEstimator.FormatEta(null) == "--:--", "null");
            Assert(SmartEtaEstimator.FormatEta(double.PositiveInfinity) == "--:--", "inf");
            Assert(SmartEtaEstimator.FormatEta(double.MaxValue) == "--:--", "max");
            Assert(SmartEtaEstimator.FormatEta(-5.0) == "0s", "neg");
            Assert(SmartEtaEstimator.FormatEta(44.5) == "45s", "44.5");
            Assert(SmartEtaEstimator.FormatEta(59.5) == "1m 00s", "59.5");
            Assert(SmartEtaEstimator.FormatEta(3599.9) == "1h 00m", "3599.9");
            Assert(SmartEtaEstimator.FormatEta(86399.9) == "1d 00h", "86399.9");
            Assert(SmartEtaEstimator.FormatEta(90000.0) == "1d 01h", "90000");

            // Must use decimal DOT even under pl-PL culture!
            Assert(SmartEtaEstimator.FormatSpeed(-0.0, "B") == "0.0 B/s", "-0.0");
            Assert(SmartEtaEstimator.FormatSpeed(2.5 * Math.Pow(1024, 4), "B") == "2.5 TB/s", "TB/s");
            Assert(SmartEtaEstimator.FormatSpeed(12.34, "items") == "12.3 items/s", "items/s");

            var eta = new SmartEtaEstimator(100.0, new SmartEtaOptions(startTime: 0.0));
            eta.Update(50.0, 1.0);
            Assert(eta.EtaTimeSpan.HasValue && eta.EtaTimeSpan.Value.TotalMilliseconds > 500, "TimeSpan");
            Assert(eta.ToString().Contains("50.0%"), "ToString invariant dot");
        });

        Run("snapshot_default_equality_and_negative_zero", () =>
        {
            // default(EtaSnapshot) must never return null from EtaFormatted or throw in ToString/GetHashCode
            EtaSnapshot def = default;
            Assert(def.EtaFormatted == "--:--", "default EtaFormatted");
            Assert(def.EtaSeconds == null, "default EtaSeconds");
            Assert(def.ToString().Contains("--:--"), "default ToString");
            _ = def.GetHashCode();

            var a = new SmartEtaEstimator(100.0, new SmartEtaOptions(smoothness: -0.0, minUpdateInterval: -0.0, startTime: 0.0));
            var b = new SmartEtaEstimator(100.0, new SmartEtaOptions(smoothness: 0.0, minUpdateInterval: 0.0, startTime: 0.0));
            Assert(BitConverter.DoubleToInt64Bits(a.Smoothness) == 0, "Smoothness -0.0 normalized");
            Assert(BitConverter.DoubleToInt64Bits(a.MinUpdateInterval) == 0, "MinUpdateInterval -0.0 normalized");

            a.Update(25.0, 1.0);
            b.Update(25.0, 1.0);
            var sa = a.Snapshot();
            var sb = b.Snapshot();
            Assert(sa == sb && sa.Equals(sb) && sa.Equals((object)sb), "EtaSnapshot value equality");
            Assert(sa.GetHashCode() == sb.GetHashCode(), "EtaSnapshot hash equality");
            Assert(sa != def, "EtaSnapshot inequality");
            Assert(sa.ToString().Contains("25.0%"), "EtaSnapshot ToString");
        });

        Run("perf_nanoseconds_per_update", () =>
        {
            var eta = new SmartEtaEstimator(1_000_000.0, new SmartEtaOptions(startTime: 0.0));
            // Warmup JIT
            for (int i = 1; i <= 1000; i++) eta.Update(i * 50.0, i);
            eta.Reset(1_000_000.0, 0.0);

            var sw = Stopwatch.StartNew();
            const int n = 50_000;
            for (int i = 1; i <= n; i++) eta.Update(i * 10.0, i);
            sw.Stop();
            double ns = (sw.Elapsed.TotalSeconds * 1e9) / n;
            Console.WriteLine($"    C# SmartEtaEstimator (.NET 11 Release): {ns:F1} ns/update");
            Assert(ns < 50_000.0, "perf");
        });

        Console.WriteLine($"\nAll {_passed} C# tests passed!");
        return 0;
    }
}
