using System;
using System.Collections.Generic;
using System.Diagnostics;

namespace SmartEta
{
    /// <summary>
    /// Zero-dependency ETA estimator for multi-stage pipelines and ML training epochs.
    /// Combines per-stage <see cref="SmartEtaEstimator"/> with Pure James-Stein SNR Empirical
    /// Bayes shrinkage, Fenton-Wilkinson multi-stage sum correction, smooth cold-start boundary
    /// prior, and shrunken linear drift tracking for relative-weight epochs.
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
        private const double ColdPriorFrac = 0.20;
        private const double ColdPriorTau = 0.05;
        private const double CurWeightHalf = 0.08;
        private const double MinStallWeight = 0.25;
        private const double SecCurFrac = 0.06;
        private const double SecWarmupRatio = 1.6;
        private const double SecWarmupWeight = 0.20;
        private const double SingleSigmaBase = 0.50;
        private const double SingleSigmaLogMult = 0.40;
        private const double FwScale = 0.40;
        private const double FwSigCap = 0.60;
        private const double WarmupRatio = 1.5;
        private const double EmaAlpha = 0.45;
        private const double WarmupLiveFrac = 0.25;
        private const double WarmupLiveMult = 1.2;
        private const double WarmupLiveCap = 0.85;
        private const double WeightCurFrac = 0.20;
        private const double WeightCurMult = 0.30;
        private const double DriftShrinkC = 2.5;
        private const double DriftMin = -0.04;
        private const double DriftMax = 0.05;

        private readonly double[] _priors;
        private readonly int _m;
        private readonly bool _priorsAreSeconds;
        private readonly double _smoothness;

        private int _activeIdx;
        private SmartEtaEstimator? _activeEta;
        private double _activeStartT;
        private int _activeStalledTicks;
        private int _activeTotalTicks;
        private readonly bool[] _stageCompleted;
        private readonly double?[] _stageDurations;
        private readonly List<double> _completedRatios;
        private readonly List<double> _completedLogRatios;
        private readonly List<double> _completedWeights;
        private readonly List<int> _completedIndices;
        private double _lastScale;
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
            _activeStalledTicks = 0;
            _activeTotalTicks = 0;
            _stageCompleted = new bool[_m];
            _stageDurations = new double?[_m];
            _completedRatios = new List<double>();
            _completedLogRatios = new List<double>();
            _completedWeights = new List<double>();
            _completedIndices = new List<int>();
            _lastScale = 1.0;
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
                {
                    double rDone = dur / _priors[idx];
                    double rho = 1.0 - (_activeStalledTicks / (double)Math.Max(_activeTotalTicks, 1));
                    _completedRatios.Add(rDone);
                    _completedLogRatios.Add(Math.Log(Math.Max(rDone, MinRatio)));
                    _completedWeights.Add(Math.Max(MinStallWeight, rho * rho));
                    _completedIndices.Add(idx);
                }
            }
            _activeEta = null;
            _activeIdx = -1;
            _activeStalledTicks = 0;
            _activeTotalTicks = 0;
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
            _activeStalledTicks = 0;
            _activeTotalTicks = 0;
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

        private void ComputeStageAndFuture(
            double curEl,
            double curFrac,
            double curRem,
            bool mutateScale,
            out double curRemEff,
            out double futureEta)
        {
            double curP = _priors[_activeIdx];

            // Cold-start prior ONLY when priorsAreSeconds is true
            if (_priorsAreSeconds && curFrac < ColdPriorFrac)
            {
                double priorCurRem = Math.Max(curP * _lastScale - curEl, 0.0);
                double lamCold = Math.Exp(-curFrac / ColdPriorTau);
                curRemEff = (1.0 - lamCold) * curRem + lamCold * priorCurRem;
            }
            else
            {
                curRemEff = curRem;
            }

            var remList = new List<double>();
            double pRem = 0.0;
            for (int j = 0; j < _m; j++)
            {
                if (j != _activeIdx && !_stageCompleted[j])
                {
                    remList.Add(_priors[j]);
                    pRem += _priors[j];
                }
            }
            if (pRem <= 0.0)
            {
                futureEta = 0.0;
                return;
            }

            double curRatio = Math.Max((curEl + curRemEff) / curP, MinRatio);
            double curRho = 1.0 - (_activeStalledTicks / (double)Math.Max(_activeTotalTicks, 1));
            double wCurBase = (curFrac * curFrac) / (curFrac * curFrac + CurWeightHalf);
            double wCur = wCurBase * Math.Max(MinStallWeight, curRho * curRho);

            if (_priorsAreSeconds)
            {
                int nComp = _completedLogRatios.Count;
                bool includeCur = curFrac > SecCurFrac;
                int count = nComp + (includeCur ? 1 : 0);

                var ys = new double[count];
                var ws = new double[count];
                for (int j = 0; j < nComp; j++)
                {
                    ys[j] = _completedLogRatios[j];
                    ws[j] = _completedWeights[j];
                }
                if (_completedRatios.Count >= 2 && _completedRatios[0] > SecWarmupRatio * _completedRatios[1])
                    ws[0] = Math.Min(ws[0], SecWarmupWeight);
                if (includeCur)
                {
                    ys[nComp] = Math.Log(curRatio);
                    ws[nComp] = wCur;
                }

                double wSum = 0.0;
                for (int j = 0; j < count; j++)
                    wSum += ws[j];

                double scale;
                if (wSum <= 1e-6)
                {
                    scale = 1.0;
                }
                else
                {
                    double wySum = 0.0;
                    double wSq = 0.0;
                    for (int j = 0; j < count; j++)
                    {
                        wySum += ws[j] * ys[j];
                        wSq += ws[j] * ws[j];
                    }
                    double yBar = wySum / wSum;
                    double nEff = (wSum * wSum) / Math.Max(wSq, 1e-9);

                    double sY2;
                    double sigmaBar2;
                    if (nEff >= 1.5 && count >= 2)
                    {
                        double denom = Math.Max(wSum - wSq / wSum, 0.5);
                        double varSum = 0.0;
                        for (int j = 0; j < count; j++)
                        {
                            double diff = ys[j] - yBar;
                            varSum += ws[j] * diff * diff;
                        }
                        sY2 = varSum / denom;
                        sigmaBar2 = sY2 / wSum;
                    }
                    else
                    {
                        sY2 = 0.15;
                        sigmaBar2 = SingleSigmaBase + SingleSigmaLogMult * Math.Abs(yBar);
                    }

                    double tau2 = Math.Max(0.0, yBar * yBar - sigmaBar2);
                    double muEb = (tau2 + sigmaBar2) > 1e-9 ? (tau2 / (tau2 + sigmaBar2)) * yBar : 0.0;

                    double deltaFw = 0.0;
                    if (remList.Count >= 2 && sY2 > 1e-4 && nEff >= 1.5)
                    {
                        double pSqSum = 0.0;
                        for (int j = 0; j < remList.Count; j++)
                            pSqSum += remList[j] * remList[j];
                        double hRem = pSqSum / (pRem * pRem);
                        double sigCap = Math.Min(sY2, FwSigCap);
                        deltaFw = FwScale * (0.5 * sigCap - 0.5 * Math.Log(1.0 + hRem * (Math.Exp(sigCap) - 1.0)));
                    }
                    scale = Math.Exp(muEb + deltaFw);
                }

                if (mutateScale)
                    _lastScale = scale;
                futureEta = pRem * scale;
                return;
            }

            // Relative weights mode (ML epochs / equal weights)
            if (_completedRatios.Count == 0)
            {
                if (mutateScale)
                    _lastScale = curRatio;
                futureEta = pRem * curRatio;
                return;
            }

            int startK = (_completedRatios.Count >= 2 && _completedRatios[0] > WarmupRatio * _completedRatios[1]) ? 1 : 0;
            int effLen = _completedRatios.Count - startK;

            double emaR = _completedRatios[startK];
            for (int j = startK + 1; j < _completedRatios.Count; j++)
                emaR = (1.0 - EmaAlpha) * emaR + EmaAlpha * _completedRatios[j];

            double baseR;
            if (_completedRatios.Count == 1
                && curFrac > WarmupLiveFrac
                && _completedRatios[0] > WarmupRatio * curRatio)
            {
                double wB = Math.Min(WarmupLiveCap, curFrac * WarmupLiveMult);
                baseR = (1.0 - wB) * emaR + wB * curRatio;
            }
            else if (curFrac > WeightCurFrac)
            {
                double wB = WeightCurMult * curFrac;
                baseR = (1.0 - wB) * emaR + wB * curRatio;
            }
            else
            {
                baseR = emaR;
            }

            // Shrunken linear drift for thermal throttling in ML epochs
            double bEff = 0.0;
            if (effLen >= 3)
            {
                double xSum = 0.0;
                double ySum = 0.0;
                for (int j = startK; j < _completedRatios.Count; j++)
                {
                    xSum += _completedIndices[j];
                    ySum += _completedLogRatios[j];
                }
                double xm = xSum / effLen;
                double ym = ySum / effLen;
                double sxx = 0.0;
                for (int j = startK; j < _completedRatios.Count; j++)
                {
                    double dx = _completedIndices[j] - xm;
                    sxx += dx * dx;
                }
                if (sxx > 0.5)
                {
                    double sxy = 0.0;
                    for (int j = startK; j < _completedRatios.Count; j++)
                        sxy += (_completedIndices[j] - xm) * (_completedLogRatios[j] - ym);
                    double bHat = sxy / sxx;
                    double sse = 0.0;
                    for (int j = startK; j < _completedRatios.Count; j++)
                    {
                        double resid = _completedLogRatios[j] - (ym + bHat * (_completedIndices[j] - xm));
                        sse += resid * resid;
                    }
                    double s2 = sse / Math.Max(effLen - 2, 1);
                    double seB = Math.Sqrt(Math.Max(s2 / sxx, 1e-8));
                    double tStat = Math.Abs(bHat) / Math.Max(seB, 1e-3);
                    double shrink = Math.Max(0.0, 1.0 - DriftShrinkC / Math.Max(tStat * tStat, 1e-6));
                    bEff = Clamp(bHat * shrink, DriftMin, DriftMax);
                }
            }

            if (mutateScale)
                _lastScale = baseR;

            if (Math.Abs(bEff) > 1e-4)
            {
                double sumFut = 0.0;
                for (int i = 0; i < remList.Count; i++)
                {
                    int stepI = i + 1;
                    sumFut += remList[i] * baseR * Math.Exp(bEff * Math.Min(stepI, 10));
                }
                futureEta = sumFut;
            }
            else
            {
                futureEta = pRem * baseR;
            }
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
            _activeTotalTicks++;
            if (_activeEta.IsStalled)
                _activeStalledTicks++;
            if (!curRem.HasValue)
                return _dispEta;

            double curEl = Math.Max(t - _activeStartT, 0.0);
            double curFrac = _activeEta.Progress;
            ComputeStageAndFuture(curEl, curFrac, curRem.Value, mutateScale: true, out double curRemEff, out double futureEta);
            double rawEta = curRemEff + futureEta;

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
            ComputeStageAndFuture(curEl, curFrac, curRem.Value, mutateScale: false, out double curRemEff, out double futureEta);
            return curRemEff + futureEta;
        }

        /// <summary>Format current total pipeline ETA using the standard smart-eta formatter.</summary>
        public string FormatEta() => SmartEtaEstimator.FormatEta(_dispEta);
    }
}
