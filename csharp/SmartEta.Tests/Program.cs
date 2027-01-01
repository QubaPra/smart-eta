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
                    string expRange = step.GetProperty("expected_range").GetString()!;
                    double? outVal = eta.Update(comp, ts);

                    JsonElement expEl = step.GetProperty("expected_eta");
                    if (expEl.ValueKind == JsonValueKind.Null)
                    {
                        Assert(!outVal.HasValue, $"{name} @ t={ts} expected null");
                        Assert(!eta.EtaP10.HasValue && !eta.EtaP90.HasValue, $"{name} @ t={ts} expected null bounds");
                        Assert(!eta.TryGetEtaBounds(out _, out _), $"{name} @ t={ts} TryGetEtaBounds expected false");
                    }
                    else
                    {
                        double exp = expEl.GetDouble();
                        Assert(outVal.HasValue, $"{name} @ t={ts} returned null");
                        double diff = Math.Abs(outVal!.Value - exp);
                        double tol = Math.Max(1e-6, Math.Abs(exp) * 1e-6);
                        Assert(diff <= tol, $"{name} @ t={ts}: got {outVal}, expected {exp}");

                        double expP10 = step.GetProperty("expected_p10").GetDouble();
                        double expP90 = step.GetProperty("expected_p90").GetDouble();
                        Assert(eta.EtaP10.HasValue && eta.EtaP90.HasValue, $"{name} @ t={ts} bounds null");
                        Assert(Math.Abs(eta.EtaP10!.Value - expP10) <= Math.Max(1e-6, Math.Abs(expP10) * 1e-6),
                            $"{name} p10 @ t={ts}: got {eta.EtaP10}, expected {expP10}");
                        Assert(Math.Abs(eta.EtaP90!.Value - expP90) <= Math.Max(1e-6, Math.Abs(expP90) * 1e-6),
                            $"{name} p90 @ t={ts}: got {eta.EtaP90}, expected {expP90}");
                        Assert(eta.TryGetEtaBounds(out double lo, out double hi) && lo == eta.EtaP10.Value && hi == eta.EtaP90.Value && lo <= hi,
                            $"{name} TryGetEtaBounds @ t={ts}");
                        var snap = eta.Snapshot();
                        Assert(snap.EtaP10 == eta.EtaP10 && snap.EtaP90 == eta.EtaP90, $"{name} snapshot bounds @ t={ts}");
                    }
                    Assert(eta.FormatEta() == expFmt, $"{name} format @ t={ts}: got {eta.FormatEta()}, expected {expFmt}");
                    Assert(eta.FormatEtaRange() == expRange, $"{name} range @ t={ts}: got {eta.FormatEtaRange()}, expected {expRange}");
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
            Assert(SmartEtaEstimator.FormatEtaRange(null, 10.0) == "--:--", "range null lo");
            Assert(SmartEtaEstimator.FormatEtaRange(10.0, null) == "--:--", "range null hi");
            Assert(SmartEtaEstimator.FormatEtaRange(double.NaN, 10.0) == "--:--", "range nan");
            Assert(SmartEtaEstimator.FormatEtaRange(0.0, 0.0) == "0s", "range collapsed 0s");
            Assert(SmartEtaEstimator.FormatEtaRange(31.0, 205.0) == "31s - 3m 25s", "range distinct");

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

        Run("multifactor_exact_1_to_1_parity_against_spec_vectors", () =>
        {
            string vectorsPath = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "spec", "test_vectors.json"));
            Assert(File.Exists(vectorsPath), $"Missing {vectorsPath}");
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(vectorsPath));
            JsonElement cases = doc.RootElement.GetProperty("multifactor_cases");
            Assert(cases.GetArrayLength() >= 3, "expected >= 3 multifactor vector cases");

            foreach (JsonElement c in cases.EnumerateArray())
            {
                string name = c.GetProperty("name").GetString()!;
                var totalsEl = c.GetProperty("totals");
                var totals = new double[totalsEl.GetArrayLength()];
                for (int i = 0; i < totals.Length; i++)
                    totals[i] = totalsEl[i].GetDouble();
                double smoothness = c.TryGetProperty("smoothness", out var sm) ? sm.GetDouble() : 0.0;
                double startTime = c.GetProperty("start_time").GetDouble();

                var eta = new MultiFactorEtaEstimator(totals, smoothness: smoothness, startTime: startTime);
                foreach (JsonElement step in c.GetProperty("steps").EnumerateArray())
                {
                    var compEl = step.GetProperty("completed");
                    var comp = new double[compEl.GetArrayLength()];
                    for (int i = 0; i < comp.Length; i++)
                        comp[i] = compEl[i].GetDouble();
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

        Run("stage_exact_1_to_1_parity_against_spec_vectors", () =>
        {
            string vectorsPath = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "spec", "test_vectors.json"));
            Assert(File.Exists(vectorsPath), $"Missing {vectorsPath}");
            using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(vectorsPath));
            JsonElement cases = doc.RootElement.GetProperty("stage_cases");
            Assert(cases.GetArrayLength() >= 3, "expected >= 3 stage vector cases");

            foreach (JsonElement c in cases.EnumerateArray())
            {
                string name = c.GetProperty("name").GetString()!;
                var priorsEl = c.GetProperty("priors");
                var priors = new double[priorsEl.GetArrayLength()];
                for (int i = 0; i < priors.Length; i++)
                    priors[i] = priorsEl[i].GetDouble();
                bool priorsAreSeconds = c.GetProperty("priors_are_seconds").GetBoolean();
                double smoothness = c.TryGetProperty("smoothness", out var sm) ? sm.GetDouble() : 0.0;

                var eta = new StageEtaEstimator(priors, priorsAreSeconds: priorsAreSeconds, smoothness: smoothness);
                foreach (JsonElement step in c.GetProperty("steps").EnumerateArray())
                {
                    string action = step.GetProperty("action").GetString()!;
                    double ts = step.GetProperty("timestamp").GetDouble();
                    double? outVal = null;

                    if (action == "start")
                    {
                        int idx = step.GetProperty("index").GetInt32();
                        double total = step.GetProperty("total").GetDouble();
                        eta.StartStage(idx, total, timestamp: ts);
                        continue;
                    }
                    else if (action == "update")
                    {
                        double comp = step.GetProperty("completed").GetDouble();
                        outVal = eta.Update(comp, ts);
                    }
                    else if (action == "finish")
                    {
                        eta.FinishStage(ts);
                        outVal = eta.EtaSeconds;
                    }

                    string expFmt = step.GetProperty("expected_formatted").GetString()!;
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

        Run("multifactor_lifecycle_and_validation", () =>
        {
            AssertThrows<ArgumentException>(() => new MultiFactorEtaEstimator(Array.Empty<double>()), "empty totals");
            AssertThrows<ArgumentOutOfRangeException>(() => new MultiFactorEtaEstimator(new[] { -1.0 }), "neg total");
            AssertThrows<ArgumentOutOfRangeException>(() => new MultiFactorEtaEstimator(new[] { 10.0 }, smoothness: 1.5), "bad smoothness");
            AssertThrows<ArgumentException>(() => new MultiFactorEtaEstimator(new[] { 10.0, 20.0 }, initial: new[] { 1.0 }), "bad initial len");

            var eta = new MultiFactorEtaEstimator(new[] { 100.0, 200.0 }, startTime: 0.0);
            Assert(!eta.IsDone && !eta.IsPaused && !eta.IsStalled && eta.EtaSeconds == null, "init state");
            Assert(eta.FormatEta() == "--:--", "init format");

            double? e1 = eta.Advance(new[] { 25.0, 50.0 }, timestamp: 5.0);
            Assert(e1.HasValue && Math.Abs(e1.Value - 15.0) < 1e-6, "advance e1");
            Assert(Math.Abs(eta.Progress - 0.25) < 1e-9, "progress");
            Assert(Math.Abs(eta.Elapsed - 5.0) < 1e-9, "elapsed");
            Assert(eta.Weights.Count == 2 && eta.Weights[0] > 0.0, "weights");

            double? p1 = eta.Predict(timestamp: 7.0);
            Assert(p1.HasValue && Math.Abs(p1.Value - 13.0) < 1e-6, "predict countdown");
            Assert(eta.EtaSeconds == e1, "predict side-effect free");

            // Pause and resume
            eta.Pause(timestamp: 6.0);
            Assert(eta.IsPaused, "is paused");
            double? pausedPred = eta.Predict(timestamp: 100.0);
            Assert(pausedPred.HasValue && Math.Abs(pausedPred.Value - 14.0) < 1e-6, "paused predict frozen");
            eta.Resume(timestamp: 106.0);
            Assert(!eta.IsPaused, "resumed");
            double? afterResume = eta.Advance(new[] { 25.0, 50.0 }, timestamp: 110.0);
            Assert(afterResume.HasValue && Math.Abs(afterResume.Value - 10.0) < 1e-6, "eta unaffected by pause");

            // Stall detection
            eta.Update(new[] { 50.0, 100.0 }, timestamp: 113.0);
            Assert(eta.IsStalled, "stalled after >= 2s");

            // Dynamic totals
            eta.SetTotals(new[] { 200.0, 400.0 });
            Assert(Math.Abs(eta.Progress - 0.25) < 1e-9, "progress after SetTotals");

            // Complete
            double? doneEta = eta.Update(new[] { 200.0, 400.0 }, timestamp: 120.0);
            Assert(doneEta == 0.0 && eta.IsDone && !eta.IsStalled && eta.Predict(125.0) == 0.0, "done");

            // Reset
            eta.Reset(totals: new[] { 50.0 }, initial: new[] { 10.0 }, startTime: 200.0);
            Assert(!eta.IsDone && eta.Weights.Count == 1 && Math.Abs(eta.Progress - 0.2) < 1e-9, "reset");
        });

        Run("stage_lifecycle_and_validation", () =>
        {
            AssertThrows<ArgumentException>(() => new StageEtaEstimator(Array.Empty<double>()), "empty priors");
            AssertThrows<ArgumentOutOfRangeException>(() => new StageEtaEstimator(new[] { 0.0 }), "zero prior");
            AssertThrows<ArgumentOutOfRangeException>(() => new StageEtaEstimator(new[] { 1.0 }, smoothness: -0.1), "bad smoothness");

            var stage = new StageEtaEstimator(new[] { 10.0, 20.0 }, priorsAreSeconds: true, startTime: 0.0);
            Assert(stage.StageCount == 2 && stage.StageIndex == -1 && !stage.IsDone && !stage.IsPaused, "init stage");
            AssertThrows<InvalidOperationException>(() => stage.Update(1.0, 1.0), "update before start");
            AssertThrows<InvalidOperationException>(() => stage.Advance(1.0, 1.0), "advance before start");
            AssertThrows<InvalidOperationException>(() => stage.SetStageTotal(10.0), "set total before start");
            AssertThrows<ArgumentOutOfRangeException>(() => stage.StartStage(2, 100.0, timestamp: 0.0), "bad index");

            stage.StartStage(0, 100.0, timestamp: 0.0);
            Assert(stage.StageIndex == 0, "stage 0 active");
            double? e1 = stage.Advance(50.0, timestamp: 5.0);
            Assert(e1.HasValue && stage.StageEtaSeconds.HasValue, "stage 0 eta");
            Assert(stage.Progress > 0.1 && stage.Progress < 0.2, "weighted progress");

            // Pause & resume
            stage.Pause(timestamp: 6.0);
            Assert(stage.IsPaused, "stage paused");
            stage.Resume(timestamp: 26.0);
            Assert(!stage.IsPaused, "stage resumed");

            // Dynamic stage total
            stage.SetStageTotal(200.0);
            double? pred = stage.Predict(timestamp: 27.0);
            Assert(pred.HasValue && pred.Value > 0.0, "stage predict");

            // Auto-finish stage 0 on starting stage 1
            stage.StartStage(1, 50.0, timestamp: 30.0);
            Assert(stage.StageIndex == 1, "stage 1 active");
            Assert(stage.StageDurations[0].HasValue && Math.Abs(stage.StageDurations[0]!.Value - 10.0) < 1e-9, "stage 0 dur excluding pause");
            Assert(!stage.StageDurations[1].HasValue, "stage 1 unfinished");

            stage.Update(50.0, timestamp: 50.0);
            stage.FinishStage(timestamp: 50.0);
            Assert(stage.IsDone && stage.EtaSeconds == 0.0 && stage.Predict(60.0) == 0.0 && stage.FormatEta() == "0s", "all stages done");
            Assert(stage.StageDurations[1].HasValue && Math.Abs(stage.StageDurations[1]!.Value - 20.0) < 1e-9, "stage 1 dur");
        });

        Console.WriteLine($"\nAll {_passed} C# tests passed!");
        return 0;
    }
}
