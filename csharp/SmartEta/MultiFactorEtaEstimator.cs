using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace SmartEta
{
    /// <summary>
    /// Zero-dependency O(K) online ETA estimator for K simultaneous cost factors.
    /// Designed for transfers and workloads driven by multiple cost dimensions such as
    /// [bytes, files] or [text_bytes, binary_bytes, media_bytes], using Streak-CUSUM
    /// Adaptive Exponentiated Gradient in O(K) time and memory.
    /// </summary>
    /// <remarks>
    /// Targets <c>netstandard2.0</c> (Unity, Godot, .NET 6-11, .NET Framework) with exact
    /// 1:1 numerical parity against <c>spec/test_vectors.json</c>. Instances are mutable
    /// and not thread-safe.
    /// </remarks>
    public sealed class MultiFactorEtaEstimator
    {
        // Core tuned constants (shared across all language ports)
        private const double BaseLr = 0.35;
        private const double MaxLr = 0.85;
        private const double FreshBoost = 2.2;
        private const double FreshDecay = 25.0;
        private const double StreakDecay = 0.45;
        private const double CusumThresh = 0.20;
        private const double CusumDrift = 0.18;
        private const double CusumScale = 1.4;
        private const double CusumCap = 4.0;
        private const double RawLrClip = 1.2;
        private const double BaseErrClip = 0.45;
        private const double ShiftErrClip = 0.95;
        private const double StepClip = 1.2;
        private const double PredShareW = 0.65;
        private const double DuShareW = 0.35;
        private const double MinAlpha = 1e-6;
        private const double MaxAlpha = 1e8;
        private const double StallThreshold = 2.0;
        private const double MinDuty = 0.25;

        private double[] _totals = Array.Empty<double>();
        private int _k;
        private readonly double _smoothness;

        private double _startTime;
        private double _lastT;
        private double[] _completed = Array.Empty<double>();
        private double[] _prevU = Array.Empty<double>();
        private double[] _alpha = Array.Empty<double>();
        private double[] _dimObs = Array.Empty<double>();
        private bool _initialized;
        private double _activeTime;
        private double _stallTime;
        private double _cusumPos;
        private double _cusumNeg;
        private double? _dispEta;
        private double? _rawEta;
        private bool _isDone;
        private bool _isStalled;
        private double? _pausedAt;
        private double _pausedTotal;

        /// <summary>Estimated remaining seconds, or null if not yet available.</summary>
        public double? EtaSeconds => _dispEta;

        /// <summary>Average normalized completion fraction across all dimensions in [0.0, 1.0].</summary>
        public double Progress
        {
            get
            {
                double sum = 0.0;
                for (int j = 0; j < _k; j++)
                    sum += _completed[j] / _totals[j];
                return sum / _k;
            }
        }

        /// <summary>Whether all dimensions have reached their totals.</summary>
        public bool IsDone => _isDone;

        /// <summary>Whether the estimator clock is currently paused.</summary>
        public bool IsPaused => _pausedAt.HasValue;

        /// <summary>Whether progress is currently stalled across all dimensions.</summary>
        public bool IsStalled => _isStalled;

        /// <summary>Elapsed active+stall seconds since start (excluding paused time).</summary>
        public double Elapsed => Math.Max(_lastT - _startTime, 0.0);

        /// <summary>Current estimated total seconds per full dimension (alpha vector).</summary>
        public IReadOnlyList<double> Weights
        {
            get
            {
                var copy = new double[_k];
                Array.Copy(_alpha, copy, _k);
                return copy;
            }
        }

        /// <summary>
        /// Creates a new <see cref="MultiFactorEtaEstimator"/>.
        /// </summary>
        /// <param name="totals">Positive finite total work amounts for each cost dimension.</param>
        /// <param name="smoothness">Optional UI display smoothing in [0.0, 1.0] (default 0.0).</param>
        /// <param name="initial">Optional initial completed amounts for each dimension.</param>
        /// <param name="startTime">Optional monotonic starting timestamp in seconds (null = internal Stopwatch clock).</param>
        public MultiFactorEtaEstimator(
            IReadOnlyList<double> totals,
            double smoothness = 0.0,
            IReadOnlyList<double>? initial = null,
            double? startTime = null)
        {
            if (totals is null)
                throw new ArgumentNullException(nameof(totals));
            if (totals.Count == 0)
                throw new ArgumentException("totals must contain at least one dimension.", nameof(totals));

            var parsedTotals = new double[totals.Count];
            for (int j = 0; j < totals.Count; j++)
                parsedTotals[j] = ValidateFinitePos(totals[j], nameof(totals));

            if (!IsFinite(smoothness) || smoothness < 0.0 || smoothness > 1.0)
                throw new ArgumentOutOfRangeException(nameof(smoothness), "smoothness must be in [0.0, 1.0].");

            var initVals = ParseInitial(initial, parsedTotals.Length);

            double now = startTime ?? NowSeconds();
            if (!IsFinite(now))
                throw new ArgumentOutOfRangeException(nameof(startTime), "startTime must be finite.");

            _totals = parsedTotals;
            _k = parsedTotals.Length;
            _smoothness = smoothness == 0.0 ? 0.0 : smoothness;
            InitState(initVals, now);
        }

        private static bool IsFinite(double v) => !double.IsNaN(v) && !double.IsInfinity(v);

        private static double Clamp(double v, double lo, double hi) =>
            v < lo ? lo : (v > hi ? hi : v);

        private static double NowSeconds() =>
            Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;

        private static double ValidateFinitePos(double val, string name)
        {
            if (!IsFinite(val) || val <= 0.0)
                throw new ArgumentOutOfRangeException(name, $"{name} must be finite and > 0.");
            return val;
        }

        private static double ValidateFiniteNonNeg(double val, string name)
        {
            if (!IsFinite(val) || val < 0.0)
                throw new ArgumentOutOfRangeException(name, $"{name} must be finite and >= 0.");
            return val;
        }

        private static double[] ParseInitial(IReadOnlyList<double>? initial, int k)
        {
            var initVals = new double[k];
            if (initial is null)
                return initVals;

            if (initial.Count != k)
                throw new ArgumentException($"initial length ({initial.Count}) must match totals length ({k}).", nameof(initial));

            for (int j = 0; j < k; j++)
                initVals[j] = ValidateFiniteNonNeg(initial[j], nameof(initial));
            return initVals;
        }

        private void InitState(double[] initVals, double now)
        {
            _startTime = now;
            _lastT = now;
            _completed = new double[_k];
            _prevU = new double[_k];
            _alpha = new double[_k];
            _dimObs = new double[_k];

            bool allDone = true;
            for (int j = 0; j < _k; j++)
            {
                _completed[j] = Math.Min(initVals[j], _totals[j]);
                _prevU[j] = _completed[j] / _totals[j];
                _alpha[j] = 10.0;
                _dimObs[j] = 0.0;
                if (_completed[j] < _totals[j])
                    allDone = false;
            }

            _initialized = false;
            _activeTime = 0.0;
            _stallTime = 0.0;
            _cusumPos = 0.0;
            _cusumNeg = 0.0;
            _dispEta = null;
            _rawEta = null;
            _isDone = allDone;
            if (_isDone)
            {
                _dispEta = 0.0;
                _rawEta = 0.0;
            }
            _isStalled = false;
            _pausedAt = null;
            _pausedTotal = 0.0;
        }

        private double EffectiveTime(double? timestamp)
        {
            double rawT = timestamp ?? NowSeconds();
            if (!IsFinite(rawT))
                throw new ArgumentOutOfRangeException(nameof(timestamp), "timestamp must be finite.");
            if (_pausedAt.HasValue)
                return _pausedAt.Value - _pausedTotal;
            return rawT - _pausedTotal;
        }

        /// <summary>Pause the estimator clock without inflating ETA.</summary>
        public void Pause(double? timestamp = null)
        {
            if (_pausedAt.HasValue)
                return;
            double rawT = timestamp ?? NowSeconds();
            if (!IsFinite(rawT))
                throw new ArgumentOutOfRangeException(nameof(timestamp), "timestamp must be finite.");
            _pausedAt = rawT;
        }

        /// <summary>Resume the estimator clock after <see cref="Pause"/>.</summary>
        public void Resume(double? timestamp = null)
        {
            if (!_pausedAt.HasValue)
                return;
            double rawT = timestamp ?? NowSeconds();
            if (!IsFinite(rawT))
                throw new ArgumentOutOfRangeException(nameof(timestamp), "timestamp must be finite.");
            if (rawT > _pausedAt.Value)
                _pausedTotal += rawT - _pausedAt.Value;
            _pausedAt = null;
        }

        /// <summary>Update per-dimension totals dynamically mid-flight.</summary>
        public void SetTotals(IReadOnlyList<double> totals)
        {
            if (totals is null)
                throw new ArgumentNullException(nameof(totals));
            if (totals.Count != _k)
                throw new ArgumentException($"totals length ({totals.Count}) must match dimension count ({_k}).", nameof(totals));

            var newTotals = new double[_k];
            for (int j = 0; j < _k; j++)
                newTotals[j] = ValidateFinitePos(totals[j], nameof(totals));

            bool allDone = true;
            for (int j = 0; j < _k; j++)
            {
                double scaleRatio = newTotals[j] / _totals[j];
                _alpha[j] = Clamp(_alpha[j] * scaleRatio, MinAlpha, MaxAlpha);
                _totals[j] = newTotals[j];
                _prevU[j] = Math.Min(_completed[j] / _totals[j], 1.0);
                if (_completed[j] < _totals[j])
                    allDone = false;
            }

            _isDone = allDone;
            if (_isDone)
            {
                _rawEta = 0.0;
                _dispEta = 0.0;
            }
        }

        /// <summary>Reset estimator state for a fresh run. Atomic on validation error.</summary>
        public void Reset(
            IReadOnlyList<double>? totals = null,
            IReadOnlyList<double>? initial = null,
            double? startTime = null)
        {
            double[] newTotals;
            if (totals != null)
            {
                if (totals.Count == 0)
                    throw new ArgumentException("totals must contain at least one dimension.", nameof(totals));
                newTotals = new double[totals.Count];
                for (int j = 0; j < totals.Count; j++)
                    newTotals[j] = ValidateFinitePos(totals[j], nameof(totals));
            }
            else
            {
                newTotals = _totals;
            }

            int newK = newTotals.Length;
            var initVals = ParseInitial(initial, newK);

            double now = startTime ?? NowSeconds();
            if (!IsFinite(now))
                throw new ArgumentOutOfRangeException(nameof(startTime), "startTime must be finite.");

            _totals = newTotals;
            _k = newK;
            InitState(initVals, now);
        }

        /// <summary>Update with cumulative completed amounts for each dimension and return ETA in seconds.</summary>
        public double? Update(IReadOnlyList<double> completed, double? timestamp = null)
        {
            if (completed is null)
                throw new ArgumentNullException(nameof(completed));
            if (completed.Count != _k)
                throw new ArgumentException($"completed length ({completed.Count}) must match dimension count ({_k}).", nameof(completed));

            var vals = new double[_k];
            for (int j = 0; j < _k; j++)
                vals[j] = ValidateFiniteNonNeg(completed[j], nameof(completed));

            double t = EffectiveTime(timestamp);

            bool allDone = true;
            var u = new double[_k];
            for (int j = 0; j < _k; j++)
            {
                if (vals[j] > _completed[j])
                    _completed[j] = Math.Min(vals[j], _totals[j]);
                u[j] = Math.Min(_completed[j] / _totals[j], 1.0);
                if (_completed[j] < _totals[j])
                    allDone = false;
            }

            if (allDone)
            {
                _prevU = u;
                _lastT = Math.Max(_lastT, t);
                _isDone = true;
                _isStalled = false;
                _rawEta = 0.0;
                _dispEta = 0.0;
                return 0.0;
            }

            double dt = t - _lastT;
            if (dt <= 0.0)
            {
                _prevU = u;
                return _dispEta;
            }

            var du = new double[_k];
            double duSum = 0.0;
            for (int j = 0; j < _k; j++)
            {
                double d = Math.Max(u[j] - _prevU[j], 0.0);
                du[j] = d;
                duSum += d;
            }
            _lastT = t;
            _prevU = u;

            if (duSum <= 1e-12)
            {
                _stallTime += dt;
                _isStalled = _stallTime >= StallThreshold;
            }
            else
            {
                _activeTime += dt;
                _stallTime = 0.0;
                _isStalled = false;
                if (!_initialized)
                {
                    double initA = Clamp(dt / duSum, MinAlpha, MaxAlpha);
                    for (int j = 0; j < _k; j++)
                        _alpha[j] = initA;
                    _initialized = true;
                }

                double predDtSum = 0.0;
                for (int j = 0; j < _k; j++)
                    predDtSum += _alpha[j] * du[j];
                double predDt = Math.Max(predDtSum, 1e-9);
                double rawLogErr = Math.Log(dt / predDt);

                double clippedLr = Clamp(rawLogErr, -RawLrClip, RawLrClip);
                if (clippedLr > CusumThresh)
                {
                    _cusumPos = Math.Min(CusumCap, _cusumPos + clippedLr - CusumDrift);
                    _cusumNeg *= StreakDecay;
                }
                else if (clippedLr < -CusumThresh)
                {
                    _cusumNeg = Math.Min(CusumCap, _cusumNeg - clippedLr - CusumDrift);
                    _cusumPos *= StreakDecay;
                }
                else
                {
                    _cusumPos *= StreakDecay;
                    _cusumNeg *= StreakDecay;
                }

                double shift = Math.Min(1.0, Math.Max(_cusumPos, _cusumNeg) / CusumScale);
                double clipVal = BaseErrClip + ShiftErrClip * shift;
                double logErr = Clamp(rawLogErr, -clipVal, clipVal);
                double lr = BaseLr + (MaxLr - BaseLr) * shift;

                for (int j = 0; j < _k; j++)
                {
                    double predShare = (_alpha[j] * du[j]) / predDt;
                    double duShare = du[j] / duSum;
                    double share = PredShareW * predShare + DuShareW * duShare;
                    double freshMult = 1.0 + (FreshBoost - 1.0) / (1.0 + _dimObs[j] * FreshDecay);
                    double step = Clamp(lr * logErr * share * freshMult, -StepClip, StepClip);
                    _alpha[j] = Clamp(_alpha[j] * Math.Exp(step), MinAlpha, MaxAlpha);
                    _dimObs[j] += du[j];
                }
            }

            if (!_initialized)
                return null;

            double rawEta = 0.0;
            for (int j = 0; j < _k; j++)
                rawEta += _alpha[j] * Math.Max(1.0 - u[j], 0.0);

            double elapsed = t - _startTime;
            if (_stallTime > 0.0 && _activeTime > 0.5 && elapsed > 0.0)
            {
                double duty = Math.Max(_activeTime / elapsed, MinDuty);
                rawEta /= duty;
            }

            _rawEta = rawEta;
            if (_smoothness > 0.0 && _dispEta.HasValue)
            {
                double expected = Math.Max(_dispEta.Value - dt, 0.0);
                double tauDisp = 1.5 + 8.0 * _smoothness;
                double aDisp = 1.0 - Math.Exp(-dt / tauDisp);
                _dispEta = expected + aDisp * (rawEta - expected);
            }
            else
            {
                _dispEta = rawEta;
            }

            return _dispEta;
        }

        /// <summary>Advance each dimension by delta amounts and return ETA in seconds.</summary>
        public double? Advance(IReadOnlyList<double> deltas, double? timestamp = null)
        {
            if (deltas is null)
                throw new ArgumentNullException(nameof(deltas));
            if (deltas.Count != _k)
                throw new ArgumentException($"deltas length ({deltas.Count}) must match dimension count ({_k}).", nameof(deltas));

            var newCompleted = new double[_k];
            for (int j = 0; j < _k; j++)
                newCompleted[j] = _completed[j] + ValidateFiniteNonNeg(deltas[j], nameof(deltas));

            return Update(newCompleted, timestamp);
        }

        /// <summary>Side-effect-free ETA query for high-frequency UI render loops.</summary>
        public double? Predict(double? timestamp = null)
        {
            if (_isDone)
                return 0.0;
            if (!_initialized || !_dispEta.HasValue)
                return null;
            double t = EffectiveTime(timestamp);
            double dt = Math.Max(t - _lastT, 0.0);
            return Math.Max(_dispEta.Value - dt, 0.0);
        }

        /// <summary>Format current ETA using the standard smart-eta formatter.</summary>
        public string FormatEta() => SmartEtaEstimator.FormatEta(_dispEta);
    }
}
