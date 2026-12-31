using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace SmartEta
{
    /// <summary>
    /// Zero-dependency ETA estimator for multi-stage pipelines and ML training epochs.
    /// Combines per-stage <see cref="SmartEtaEstimator"/> with consistency-gated Empirical
    /// Bayes scaling for future stages.
    /// </summary>
    /// <remarks>
    /// Targets <c>netstandard2.0</c> (Unity, Godot, .NET 6-11, .NET Framework) with exact
    /// 1:1 numerical parity against <c>spec/test_vectors.json</c>. Instances are mutable
    /// and not thread-safe.
    /// </remarks>
    public sealed class StageEtaEstimator
    {
        // Core tuned constants (shared across all language ports)
        private const double MinRatio = 1e-4;
        private const double CurStageFracSec = 0.12;
        private const double CurStageWeightMult = 1.15;
        private const double MultiKappaBase = 0.12;
        private const double MultiKappaVarMult = 3.5;
        private const double SingleKappaBase = 0.45;
        private const double SingleKappaLogMult = 0.35;
        private const double WarmupRatio = 1.5;
        private const double EmaAlpha = 0.45;
        private const double WarmupLiveFrac = 0.25;
        private const double WarmupLiveMult = 1.2;
        private const double WarmupLiveCap = 0.85;
        private const double WeightCurFrac = 0.20;
        private const double WeightCurMult = 0.30;

        private readonly double[] _priors;
        private readonly int _m;
        private readonly bool _priorsAreSeconds;
        private readonly double _smoothness;

        private int _activeIdx;
        private SmartEtaEstimator? _activeEta;
        private double _activeStartT;
        private readonly bool[] _stageCompleted;
        private readonly double?[] _stageDurations;
        private readonly List<double> _completedRatios;
        private double? _dispEta;
        private double? _lastT;
        private double? _pausedAt;
        private double _pausedTotal;

        /// <summary>Estimated total pipeline remaining seconds, or null if not yet available.</summary>
        public double? EtaSeconds => _dispEta;

        /// <summary>Estimated remaining seconds for the currently active stage, or null.</summary>
        public double? StageEtaSeconds => _activeEta != null ? _activeEta.EtaSeconds : null;

        /// <summary>Index of the currently active stage, or -1 if no stage is active.</summary>
        public int StageIndex => _activeIdx;

        /// <summary>Total number of stages in the pipeline.</summary>
        public int StageCount => _m;

        /// <summary>Prior-weighted overall pipeline completion fraction in [0.0, 1.0].</summary>
        public double Progress
        {
            get
            {
                double totalW = 0.0;
                double doneW = 0.0;
                for (int j = 0; j < _m; j++)
                {
                    totalW += _priors[j];
                    if (_stageCompleted[j])
                        doneW += _priors[j];
                    else if (j == _activeIdx && _activeEta != null)
                        doneW += _priors[j] * _activeEta.Progress;
                }
                return Clamp(doneW / totalW, 0.0, 1.0);
            }
        }

        /// <summary>Whether all stages have been completed.</summary>
        public bool IsDone => AllStagesCompleted();

        /// <summary>Whether the pipeline clock is currently paused.</summary>
        public bool IsPaused => _pausedAt.HasValue;

        /// <summary>Recorded actual duration (seconds) of each completed stage, or null if unfinished.</summary>
        public IReadOnlyList<double?> StageDurations
        {
            get
            {
                var copy = new double?[_m];
                Array.Copy(_stageDurations, copy, _m);
                return copy;
            }
        }

        /// <summary>
        /// Creates a new <see cref="StageEtaEstimator"/>.
        /// </summary>
        /// <param name="priors">Positive finite prior weights or estimated durations (seconds) per stage.</param>
        /// <param name="priorsAreSeconds">True if <paramref name="priors"/> are estimated durations in seconds; false for relative weights.</param>
        /// <param name="smoothness">Optional UI display smoothing in [0.0, 1.0] (default 0.0).</param>
        /// <param name="startTime">Optional monotonic starting timestamp in seconds.</param>
        public StageEtaEstimator(
            IReadOnlyList<double> priors,
            bool priorsAreSeconds = false,
            double smoothness = 0.0,
            double? startTime = null)
        {
            if (priors is null)
                throw new ArgumentNullException(nameof(priors));
            if (priors.Count == 0)
                throw new ArgumentException("priors must contain at least one stage.", nameof(priors));

            var parsed = new double[priors.Count];
            for (int j = 0; j < priors.Count; j++)
            {
                double v = priors[j];
                if (!IsFinite(v) || v <= 0.0)
                    throw new ArgumentOutOfRangeException(nameof(priors), "each prior must be finite and > 0.");
                parsed[j] = v;
            }

            if (!IsFinite(smoothness) || smoothness < 0.0 || smoothness > 1.0)
                throw new ArgumentOutOfRangeException(nameof(smoothness), "smoothness must be in [0.0, 1.0].");

            if (startTime.HasValue && !IsFinite(startTime.Value))
                throw new ArgumentOutOfRangeException(nameof(startTime), "startTime must be finite.");

            _priors = parsed;
            _m = parsed.Length;
            _priorsAreSeconds = priorsAreSeconds;
            _smoothness = smoothness == 0.0 ? 0.0 : smoothness;
            _activeIdx = -1;
            _activeEta = null;
            _activeStartT = 0.0;
            _stageCompleted = new bool[_m];
            _stageDurations = new double?[_m];
            _completedRatios = new List<double>();
            _dispEta = null;
            _lastT = startTime;
            _pausedAt = null;
            _pausedTotal = 0.0;
        }

        private static bool IsFinite(double v) => !double.IsNaN(v) && !double.IsInfinity(v);

        private static double Clamp(double v, double lo, double hi) =>
            v < lo ? lo : (v > hi ? hi : v);

        private static double NowSeconds() =>
            Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;

        private bool AllStagesCompleted()
        {
            for (int j = 0; j < _m; j++)
            {
                if (!_stageCompleted[j])
                    return false;
            }
            return true;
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

        /// <summary>Pause the pipeline clock without inflating ETA.</summary>
        public void Pause(double? timestamp = null)
        {
            if (_pausedAt.HasValue)
                return;
            double rawT = timestamp ?? NowSeconds();
            if (!IsFinite(rawT))
                throw new ArgumentOutOfRangeException(nameof(timestamp), "timestamp must be finite.");
            _pausedAt = rawT;
        }

        /// <summary>Resume the pipeline clock after <see cref="Pause"/>.</summary>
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

        /// <summary>Mark the currently active stage as complete and record its duration.</summary>
        public void FinishStage(double? timestamp = null)
        {
            if (_activeIdx < 0 || _activeEta is null)
                return;
            double t = EffectiveTime(timestamp);
            double dur = Math.Max(t - _activeStartT, 0.0);
            int idx = _activeIdx;
            if (!_stageCompleted[idx])
            {
                _stageCompleted[idx] = true;
                _stageDurations[idx] = dur;
                if (dur > 0.0)
                    _completedRatios.Add(dur / _priors[idx]);
            }
            _activeEta = null;
            _activeIdx = -1;
            _lastT = t;
            if (AllStagesCompleted())
                _dispEta = 0.0;
        }

        /// <summary>Start stage <paramref name="index"/> with its work <paramref name="total"/> (auto-finishes previous active stage).</summary>
        public void StartStage(int index, double total, double initial = 0.0, double? timestamp = null)
        {
            if (index < 0 || index >= _m)
                throw new ArgumentOutOfRangeException(nameof(index), $"stage index must be in [0, {_m - 1}].");

            double t = EffectiveTime(timestamp);
            if (_activeIdx >= 0 && _activeEta != null)
                FinishStage(t + _pausedTotal);

            _activeIdx = index;
            _activeStartT = t;
            _activeEta = new SmartEtaEstimator(
                total,
                new SmartEtaOptions(startTime: t, smoothness: 0.0, minUpdateInterval: 0.0, initial: initial));
            _lastT = t;
        }

        /// <summary>Dynamically update total work of the currently active stage.</summary>
        public void SetStageTotal(double total)
        {
            if (_activeEta is null)
                throw new InvalidOperationException("no active stage; call StartStage() first.");
            _activeEta.SetTotal(total);
        }

        private double ComputeFutureEta(double curEl, double curFrac, double curRem)
        {
            double remPriors = 0.0;
            for (int j = 0; j < _m; j++)
            {
                if (j != _activeIdx && !_stageCompleted[j])
                    remPriors += _priors[j];
            }
            if (remPriors <= 0.0)
                return 0.0;

            double curP = _priors[_activeIdx];
            double curRatio = (curEl + curRem) / curP;

            if (_priorsAreSeconds)
            {
                int nComp = _completedRatios.Count;
                bool includeCur = curFrac > CurStageFracSec;
                int count = nComp + (includeCur ? 1 : 0);

                double scale;
                if (count == 0)
                {
                    scale = 1.0;
                }
                else
                {
                    var logVals = new double[count];
                    var weights = new double[count];
                    double wTot = 0.0;
                    double wSumLog = 0.0;

                    for (int j = 0; j < nComp; j++)
                    {
                        double lv = Math.Log(Math.Max(_completedRatios[j], MinRatio));
                        logVals[j] = lv;
                        weights[j] = 1.0;
                        wTot += 1.0;
                        wSumLog += lv;
                    }
                    if (includeCur)
                    {
                        double lv = Math.Log(Math.Max(curRatio, MinRatio));
                        double w = Math.Min(1.0, curFrac * CurStageWeightMult);
                        logVals[nComp] = lv;
                        weights[nComp] = w;
                        wTot += w;
                        wSumLog += w * lv;
                    }

                    double logMean = wSumLog / wTot;
                    double effKappa;
                    if (count >= 2)
                    {
                        double varSum = 0.0;
                        for (int j = 0; j < count; j++)
                        {
                            double diff = logVals[j] - logMean;
                            varSum += weights[j] * diff * diff;
                        }
                        double varVal = varSum / wTot;
                        effKappa = MultiKappaBase + MultiKappaVarMult * varVal;
                    }
                    else
                    {
                        effKappa = SingleKappaBase + SingleKappaLogMult * Math.Abs(logMean);
                    }
                    scale = Math.Exp((wTot * logMean) / (wTot + effKappa));
                }
                return remPriors * scale;
            }

            // Relative weights mode (no prior seconds, e.g. ML epochs)
            double relScale;
            if (_completedRatios.Count == 0)
            {
                relScale = curRatio;
            }
            else
            {
                double emaR = _completedRatios[0];
                for (int j = 1; j < _completedRatios.Count; j++)
                {
                    double r = _completedRatios[j];
                    if (j == 1 && _completedRatios[0] > WarmupRatio * r)
                        emaR = r;
                    else
                        emaR = (1.0 - EmaAlpha) * emaR + EmaAlpha * r;
                }

                if (_completedRatios.Count == 1
                    && curFrac > WarmupLiveFrac
                    && _completedRatios[0] > WarmupRatio * curRatio)
                {
                    double wCur = Math.Min(WarmupLiveCap, curFrac * WarmupLiveMult);
                    relScale = (1.0 - wCur) * emaR + wCur * curRatio;
                }
                else if (curFrac > WeightCurFrac)
                {
                    double wCur = WeightCurMult * curFrac;
                    relScale = (1.0 - wCur) * emaR + wCur * curRatio;
                }
                else
                {
                    relScale = emaR;
                }
            }
            return remPriors * relScale;
        }

        /// <summary>Update active stage progress and return total pipeline ETA in seconds.</summary>
        public double? Update(double completed, double? timestamp = null)
        {
            if (_activeEta is null || _activeIdx < 0)
                throw new InvalidOperationException("no active stage; call StartStage() first.");

            double t = EffectiveTime(timestamp);
            double dt = _lastT.HasValue ? (t - _lastT.Value) : 0.0;
            _lastT = t;

            double? curRem = _activeEta.Update(completed, t);
            if (!curRem.HasValue)
                return _dispEta;

            double curEl = Math.Max(t - _activeStartT, 0.0);
            double curFrac = _activeEta.Progress;
            double futureEta = ComputeFutureEta(curEl, curFrac, curRem.Value);
            double rawEta = curRem.Value + futureEta;

            if (_smoothness > 0.0 && _dispEta.HasValue && dt > 0.0)
            {
                double expected = Math.Max(_dispEta.Value - dt, 0.0);
                double tauDisp = 1.0 + 6.0 * _smoothness;
                double aDisp = 1.0 - Math.Exp(-dt / tauDisp);
                _dispEta = expected + aDisp * (rawEta - expected);
            }
            else
            {
                _dispEta = rawEta;
            }

            return _dispEta;
        }

        /// <summary>Advance active stage progress by delta and return total pipeline ETA.</summary>
        public double? Advance(double delta, double? timestamp = null)
        {
            if (_activeEta is null)
                throw new InvalidOperationException("no active stage; call StartStage() first.");
            return Update(_activeEta.Completed + delta, timestamp);
        }

        /// <summary>Side-effect-free pipeline ETA query for high-frequency UI render loops.</summary>
        public double? Predict(double? timestamp = null)
        {
            if (AllStagesCompleted())
                return 0.0;
            if (_activeEta is null || _activeIdx < 0)
                return _dispEta;
            double t = EffectiveTime(timestamp);
            double? curRem = _activeEta.Predict(t);
            if (!curRem.HasValue)
                return _dispEta;
            double curEl = Math.Max(t - _activeStartT, 0.0);
            double curFrac = _activeEta.Progress;
            return curRem.Value + ComputeFutureEta(curEl, curFrac, curRem.Value);
        }

        /// <summary>Format current total pipeline ETA using the standard smart-eta formatter.</summary>
        public string FormatEta() => SmartEtaEstimator.FormatEta(_dispEta);
    }
}
