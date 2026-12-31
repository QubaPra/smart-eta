using System;
using System.Diagnostics;
using System.Globalization;

namespace SmartEta
{
    /// <summary>
    /// Configuration options for <see cref="SmartEtaEstimator"/>.
    /// </summary>
    public readonly struct SmartEtaOptions
    {
        /// <summary>Optional monotonic starting timestamp in seconds (null = internal Stopwatch clock).</summary>
        public double? StartTime { get; }

        /// <summary>
        /// Optional UI display smoothing in [0.0, 1.0].
        /// 0.0 (default) gives maximum raw accuracy; higher values gently damp sudden ETA jumps
        /// without adding steady-state lag.
        /// </summary>
        public double Smoothness { get; }

        /// <summary>
        /// Optional minimum interval (seconds) between full recalculations (0.0 = every call).
        /// </summary>
        public double MinUpdateInterval { get; }

        /// <summary>Creates options for <see cref="SmartEtaEstimator"/>.</summary>
        public SmartEtaOptions(
            double? startTime = null,
            double smoothness = 0.0,
            double minUpdateInterval = 0.0)
        {
            StartTime = startTime;
            Smoothness = smoothness;
            MinUpdateInterval = minUpdateInterval;
        }
    }

    /// <summary>
    /// Immutable value-type snapshot of current progress and ETA estimates.
    /// </summary>
    public readonly struct EtaSnapshot : IEquatable<EtaSnapshot>
    {
        private readonly string _etaFormatted;

        /// <summary>Cumulative completed work units.</summary>
        public double Completed { get; }
        /// <summary>Total work units.</summary>
        public double Total { get; }
        /// <summary>Remaining work units (&gt;= 0).</summary>
        public double Remaining { get; }
        /// <summary>Normalized completion fraction in [0.0, 1.0].</summary>
        public double Progress { get; }
        /// <summary>Elapsed seconds since start.</summary>
        public double ElapsedSeconds { get; }
        /// <summary>Estimated remaining seconds, or null if not yet available.</summary>
        public double? EtaSeconds { get; }
        /// <summary>Estimated effective speed (units/sec), or null if not yet available.</summary>
        public double? Speed { get; }
        /// <summary>Whether the transfer/task is currently stalled.</summary>
        public bool IsStalled { get; }
        /// <summary>Whether completed work has reached total work.</summary>
        public bool IsFinished { get; }
        /// <summary>Human-readable formatted ETA string (defaults to <c>"--:--"</c> on <c>default(EtaSnapshot)</c>).</summary>
        public string EtaFormatted => _etaFormatted ?? "--:--";

        /// <summary>Creates an immutable <see cref="EtaSnapshot"/>.</summary>
        public EtaSnapshot(
            double completed,
            double total,
            double remaining,
            double progress,
            double elapsedSeconds,
            double? etaSeconds,
            double? speed,
            bool isStalled,
            bool isFinished,
            string etaFormatted)
        {
            Completed = completed;
            Total = total;
            Remaining = remaining;
            Progress = progress;
            ElapsedSeconds = elapsedSeconds;
            EtaSeconds = etaSeconds;
            Speed = speed;
            IsStalled = isStalled;
            IsFinished = isFinished;
            _etaFormatted = etaFormatted ?? "--:--";
        }

        /// <inheritdoc />
        public bool Equals(EtaSnapshot other) =>
            Completed.Equals(other.Completed)
            && Total.Equals(other.Total)
            && Remaining.Equals(other.Remaining)
            && Progress.Equals(other.Progress)
            && ElapsedSeconds.Equals(other.ElapsedSeconds)
            && Nullable.Equals(EtaSeconds, other.EtaSeconds)
            && Nullable.Equals(Speed, other.Speed)
            && IsStalled == other.IsStalled
            && IsFinished == other.IsFinished
            && string.Equals(EtaFormatted, other.EtaFormatted, StringComparison.Ordinal);

        /// <inheritdoc />
        public override bool Equals(object? obj) => obj is EtaSnapshot other && Equals(other);

        /// <inheritdoc />
        public override int GetHashCode()
        {
            unchecked
            {
                int hash = 17;
                hash = hash * 31 + Completed.GetHashCode();
                hash = hash * 31 + Total.GetHashCode();
                hash = hash * 31 + ElapsedSeconds.GetHashCode();
                hash = hash * 31 + (EtaSeconds.HasValue ? EtaSeconds.Value.GetHashCode() : 0);
                hash = hash * 31 + (Speed.HasValue ? Speed.Value.GetHashCode() : 0);
                hash = hash * 31 + IsStalled.GetHashCode();
                hash = hash * 31 + IsFinished.GetHashCode();
                hash = hash * 31 + StringComparer.Ordinal.GetHashCode(EtaFormatted);
                return hash;
            }
        }

        /// <summary>Checks value equality of two snapshots.</summary>
        public static bool operator ==(EtaSnapshot left, EtaSnapshot right) => left.Equals(right);

        /// <summary>Checks value inequality of two snapshots.</summary>
        public static bool operator !=(EtaSnapshot left, EtaSnapshot right) => !left.Equals(right);

        /// <inheritdoc />
        public override string ToString() => string.Format(
            CultureInfo.InvariantCulture,
            "EtaSnapshot(progress={0:F1}%, eta={1}, stalled={2})",
            Progress * 100.0,
            EtaFormatted,
            IsStalled);
    }

    /// <summary>
    /// Standalone, zero-dependency intelligent progress &amp; ETA estimator.
    /// Targets <c>netstandard2.0</c> (Unity, Godot, .NET 6-11, .NET Framework), O(1) memory,
    /// and exact 1:1 numerical parity with Python, TypeScript, and Rust via <c>spec/test_vectors.json</c>.
    /// </summary>
    /// <remarks>
    /// Instances are mutable and not thread-safe. If updating from a background thread while reading
    /// from a UI thread (e.g. Unity or WPF), synchronize externally or marshal <see cref="Snapshot"/> to the UI thread.
    /// </remarks>
    public sealed class SmartEtaEstimator
    {
        private const double Eps = 1e-9;
        private const double MaxFormattableSecs = 9_007_199_254_740_992.0; // 2^53
        private static readonly string[] ByteSuffixes = { "B/s", "KB/s", "MB/s", "GB/s", "TB/s" };

        // Empirically tuned constants (exact 1:1 parity with Python, TypeScript, and Rust v0.1.0)
        private const double TauFast = 0.8093;
        private const double TauMid = 21.8106;
        private const double TauSlow = 45.0;
        private const double HorizonScale = 52.0505;
        private const double HorizonPower = 1.4178;
        private const double RampTau = 22.9202;
        private const double RampGain = 4.0;
        private const double VolDamping = 0.6897;
        private const double AcfGain = 1.2597;
        private const double RegimeNegThresh = 1.6761;
        private const double RegimePosThresh = 1.3201;
        private const double RegimeSlope = 1.2563;
        private const double WFastMax = 0.9167;
        private const double WMidBase = 0.1446;
        private const double WSlowBase = 0.2148;
        private const double StallAlpha = 3.0545;
        private const double StallBeta = 2.1296;
        private const double StallDutyWeight = 0.2832;
        private const double JensenBoost = 0.0384;

        /// <summary>Configured UI display smoothing in [0.0, 1.0].</summary>
        public double Smoothness { get; }

        /// <summary>Configured minimum interval (seconds) between full recalculations.</summary>
        public double MinUpdateInterval { get; }

        /// <summary>Total work units.</summary>
        public double Total { get; private set; }

        /// <summary>Cumulative completed work units.</summary>
        public double Completed { get; private set; }

        /// <summary>Elapsed seconds since start.</summary>
        public double ElapsedSeconds { get; private set; }

        /// <summary>Estimated remaining seconds, or null if not yet available.</summary>
        public double? EtaSeconds { get; private set; }

        /// <summary>Estimated effective speed (units/sec), or null if not yet available.</summary>
        public double? EstimatedSpeed { get; private set; }

        /// <summary>Whether the task is currently stalled (near-zero throughput).</summary>
        public bool IsStalled { get; private set; }

        /// <summary>Remaining work units (&gt;= 0.0).</summary>
        public double Remaining => Math.Max(Total - Completed, 0.0);

        /// <summary>Completion fraction in [0.0, 1.0].</summary>
        public double Progress => Total <= 0.0 ? 1.0 : Clamp(Completed / Total, 0.0, 1.0);

        /// <summary>Whether completed work has reached total work.</summary>
        public bool IsFinished => Total <= 0.0 || Completed >= Total;

        /// <summary>Current ETA as a <see cref="TimeSpan"/>, if available and within TimeSpan range.</summary>
        public TimeSpan? EtaTimeSpan
        {
            get
            {
                if (!EtaSeconds.HasValue) return null;
                double s = EtaSeconds.Value;
                if (!IsFinite(s) || s < 0.0 || s >= TimeSpan.MaxValue.TotalSeconds - 1.0) return null;
                return TimeSpan.FromSeconds(s);
            }
        }

        private double _startTime;
        private double _prevT;
        private double _prevC;
        private double _lastT;
        private double? _baseEta;

        private double _numF, _denF;
        private double _numM, _denM;
        private double _numS, _denS;

        private double _actNum, _actDen, _vActive;

        private double _volVar;
        private double _muLog;
        private double? _xPrev;
        private double _cov1, _var1, _nAct;

        private double _cusumPos, _cusumNeg;

        private double _stallDur, _stallEmaNum, _stallEmaDen;
        private double? _smoothTEnd;

        /// <summary>Creates a new <see cref="SmartEtaEstimator"/> with optional configuration.</summary>
        public SmartEtaEstimator(double total, SmartEtaOptions options = default)
        {
            if (!IsFinite(options.Smoothness))
                throw new ArgumentOutOfRangeException(nameof(options), "Smoothness must be finite.");
            if (!IsFinite(options.MinUpdateInterval) || options.MinUpdateInterval < 0.0)
                throw new ArgumentOutOfRangeException(nameof(options), "MinUpdateInterval must be finite and >= 0.");

            double sm = Clamp(options.Smoothness, 0.0, 1.0);
            Smoothness = sm == 0.0 ? 0.0 : sm;
            MinUpdateInterval = options.MinUpdateInterval == 0.0 ? 0.0 : options.MinUpdateInterval;
            Reset(total, options.StartTime);
        }

        private static bool IsFinite(double v) => !double.IsNaN(v) && !double.IsInfinity(v);

        private static double Clamp(double v, double lo, double hi) =>
            v < lo ? lo : (v > hi ? hi : v);

        private static double NowSeconds() =>
            Stopwatch.GetTimestamp() / (double)Stopwatch.Frequency;

        /// <summary>
        /// Reset estimator state for a new task (preserves <see cref="Smoothness"/> and <see cref="MinUpdateInterval"/>).
        /// Atomic on error: if validation fails, existing state is untouched.
        /// </summary>
        public void Reset(double? total = null, double? startTime = null)
        {
            double rawTot = total ?? Total;
            if (!IsFinite(rawTot) || rawTot < 0.0)
                throw new ArgumentOutOfRangeException(nameof(total), "Total must be finite and >= 0.");
            double tot = rawTot == 0.0 ? 0.0 : rawTot;

            double t0 = startTime ?? NowSeconds();
            if (!IsFinite(t0))
                throw new ArgumentOutOfRangeException(nameof(startTime), "StartTime must be finite.");

            double? initEta = tot == 0.0 ? 0.0 : (double?)null;

            Total = tot;
            _startTime = t0;
            _prevT = t0;
            _prevC = 0.0;
            _lastT = t0;
            _baseEta = initEta;

            _numF = _denF = 0.0;
            _numM = _denM = 0.0;
            _numS = _denS = 0.0;

            _actNum = _actDen = _vActive = 0.0;

            _volVar = 0.04;
            _muLog = 0.0;
            _xPrev = null;
            _cov1 = 0.02;
            _var1 = 0.05;
            _nAct = 0.0;

            _cusumPos = _cusumNeg = 0.0;

            _stallDur = _stallEmaNum = _stallEmaDen = 0.0;
            IsStalled = false;
            _smoothTEnd = null;

            Completed = 0.0;
            ElapsedSeconds = 0.0;
            EstimatedSpeed = null;
            EtaSeconds = initEta;
        }

        /// <summary>Increment completed units by <paramref name="delta"/> and return estimated remaining seconds.</summary>
        public double? Advance(double delta, double? timestamp = null)
        {
            if (!IsFinite(delta))
                return EtaSeconds;
            return Update(Completed + (delta > 0.0 ? delta : 0.0), timestamp);
        }

        private double ApplyDisplaySmoothing(double rawEta, double timestamp, double dt)
        {
            if (Smoothness <= 0.0)
                return rawEta;
            double tEndRaw = timestamp + rawEta;
            if (!_smoothTEnd.HasValue)
            {
                _smoothTEnd = Math.Max(tEndRaw, timestamp);
                return rawEta;
            }
            double tauDisp = 0.5 + 11.5 * (Smoothness * Smoothness);
            double alpha = 1.0 - Math.Exp(-dt / tauDisp);
            double nextEnd = Math.Max((1.0 - alpha) * _smoothTEnd.Value + alpha * tEndRaw, timestamp);
            _smoothTEnd = nextEnd;
            return nextEnd - timestamp;
        }

        /// <summary>
        /// Update with cumulative <paramref name="completed"/> units and return estimated remaining seconds.
        /// Non-finite inputs (<c>NaN</c> / <c>Infinity</c>) are safely ignored without poisoning state.
        /// </summary>
        public double? Update(double completed, double? timestamp = null)
        {
            double t = timestamp ?? NowSeconds();
            if (!IsFinite(completed) || !IsFinite(t))
                return EtaSeconds;

            double c = completed > Completed ? completed : Completed;
            Completed = c;

            if (Total <= 0.0 || c >= Total)
            {
                _lastT = t > _lastT ? t : _lastT;
                _prevT = t > _prevT ? t : _prevT;
                _prevC = c;
                ElapsedSeconds = Math.Max(_lastT - _startTime, 0.0);
                IsStalled = false;
                _smoothTEnd = _lastT;
                _baseEta = 0.0;
                EtaSeconds = 0.0;
                return 0.0;
            }

            if (t <= _lastT)
                return EtaSeconds;

            double dt = t - _prevT;
            if (dt <= 0.0)
                return EtaSeconds;

            if (MinUpdateInterval > 0.0 && dt < MinUpdateInterval && _baseEta.HasValue)
            {
                _lastT = t;
                ElapsedSeconds = Math.Max(t - _startTime, 0.0);
                double fastEta = Math.Max(_baseEta.Value - dt, 0.0);
                EtaSeconds = fastEta;
                return fastEta;
            }

            double dc = c - _prevC;
            _lastT = t;
            _prevT = t;
            _prevC = c;
            ElapsedSeconds = t - _startTime;
            double remaining = Math.Max(Total - c, 0.0);

            if (ElapsedSeconds <= 0.0)
                return EtaSeconds;

            double vInst = dc / dt;
            double vCum = c > 0.0 ? c / ElapsedSeconds : 0.0;

            // Bias-corrected continuous-time multi-scale EMAs
            double df = Math.Exp(-dt / TauFast);
            double dm = Math.Exp(-dt / TauMid);
            double ds = Math.Exp(-dt / TauSlow);

            _numF = df * _numF + dc;
            _denF = df * _denF + dt;
            _numM = dm * _numM + dc;
            _denM = dm * _denM + dt;
            _numS = ds * _numS + dc;
            _denS = ds * _denS + dt;

            double vfRaw = _denF > Eps ? _numF / _denF : 0.0;
            double vmRaw = _denM > Eps ? _numM / _denM : 0.0;
            double vsRaw = _denS > Eps ? _numS / _denS : 0.0;

            // Detect temporary stall / disconnect
            double vRef = _vActive > Eps ? _vActive : Math.Max(Math.Max(vCum, vmRaw), Eps);
            bool stalled = dc <= 0.0 || vInst < 0.05 * vRef;
            IsStalled = stalled;

            double dsEma = Math.Exp(-dt / 50.0);
            _stallEmaNum = dsEma * _stallEmaNum + (stalled ? dt : 0.0);
            _stallEmaDen = dsEma * _stallEmaDen + dt;

            if (stalled)
            {
                _stallDur += dt;
            }
            else
            {
                _stallDur = 0.0;
                double da = Math.Exp(-dt / 25.0);
                _actNum = da * _actNum + dc;
                _actDen = da * _actDen + dt;
                _vActive = _actNum / _actDen;

                if (vInst > Eps && vsRaw > Eps && vCum > Eps)
                {
                    double dev = Math.Log(vInst / vsRaw);
                    double cDec = Math.Exp(-dt / 60.0);
                    double aV = 1.0 - cDec;
                    _volVar = cDec * _volVar + aV * Math.Min(dev * dev, 4.0);

                    double xInst = Math.Log(vInst);
                    if (!_xPrev.HasValue)
                    {
                        _muLog = xInst;
                        _xPrev = xInst;
                    }
                    else
                    {
                        double dPrev = _xPrev.Value - _muLog;
                        _muLog = cDec * _muLog + aV * xInst;
                        double dCurr = xInst - _muLog;
                        _var1 = cDec * _var1 + aV * Math.Min(dCurr * dCurr, 5.0);
                        _cov1 = cDec * _cov1 + aV * Clamp(dPrev * dCurr, -2.0, 5.0);
                        _xPrev = xInst;
                        _nAct += 1.0;
                    }

                    double diffCum = Clamp(Math.Log(vInst / vCum), -2.0, 2.0);
                    _cusumPos = Math.Max(0.0, cDec * _cusumPos + (diffCum - 0.15) * dt);
                    _cusumNeg = Math.Max(0.0, cDec * _cusumNeg + (-diffCum - 0.15) * dt);
                }
            }

            if (vCum <= Eps)
            {
                _smoothTEnd = null;
                _baseEta = null;
                EtaSeconds = null;
                return null;
            }

            double floorV = vCum * 0.03;
            double vFast = Math.Max(vfRaw, floorV);
            double vMid = Math.Max(vmRaw, floorV);
            double vSlow = Math.Max(vsRaw, floorV);

            // Online lag-1 autocorrelation persistence
            double shrink = _nAct / (_nAct + 12.0);
            double acf1 = Clamp(_cov1 / Math.Max(_var1, 0.02), 0.0, 0.95);
            double acfEff = (1.0 - shrink) * 0.55 + shrink * acf1;
            double acfTrust = Clamp((0.35 + AcfGain * acfEff) / (0.35 + AcfGain * 0.65), 0.2, 1.0);

            // Remaining horizon gate
            double etaRough = remaining / Math.Max(vMid, vCum * 0.25);
            double hShort = 1.0 / (1.0 + Math.Pow(etaRough / HorizonScale, HorizonPower));

            double vol = Math.Sqrt(Math.Max(_volVar, 1e-4));
            double volTrust = 1.0 / (1.0 + VolDamping * vol);

            // Asymmetric regime-shift detector
            double logMidCum = Math.Log(vMid / vCum);
            double zSigned = logMidCum / (vol + 0.08);
            double normT = Math.Max(ElapsedSeconds * 0.15 + 4.0, 1.0);
            double regScore;
            double regThresh;
            if (zSigned < 0.0)
            {
                regScore = Math.Abs(zSigned) + 0.5 * (_cusumNeg / normT);
                regThresh = RegimeNegThresh;
            }
            else
            {
                regScore = Math.Abs(zSigned) + 0.5 * (_cusumPos / normT);
                regThresh = RegimePosThresh;
            }

            double xReg = Clamp((regScore - regThresh) * RegimeSlope, -12.0, 12.0);
            double rShift = 1.0 / (1.0 + Math.Exp(-xReg));

            // Physics-bounded early slow-start ramp gate
            double earlyDecay = Math.Exp(-ElapsedSeconds / RampTau);
            double rampRatio = Math.Max(0.0, Math.Log(vFast / vCum));
            double rampGate = 1.0 - Math.Exp(-RampGain * earlyDecay * rampRatio);

            double wFast =
                WFastMax
                * (0.20 + 0.80 * Math.Max(hShort, rampGate))
                * volTrust
                * acfTrust
                * (0.5 + 0.5 * rShift)
                + 0.85 * rampGate;
            double wMid =
                WMidBase
                * (0.35 + 0.65 * hShort + 0.9 * rShift)
                * (0.4 + 0.6 * volTrust)
                * (0.4 + 0.6 * acfTrust);
            double wSlow = WSlowBase * (1.0 - 0.5 * hShort) * (1.0 - 0.35 * rShift) * (1.0 - 0.7 * rampGate);
            double wCum = Math.Max(
                0.02,
                (1.0 - hShort)
                * (1.0 - 0.85 * rShift)
                * (1.0 - 0.90 * rampGate)
                * (0.6 + 0.8 * (1.0 - acfTrust * volTrust)));

            double wSum = wFast + wMid + wSlow + wCum;
            double vPred = (wFast * vFast + wMid * vMid + wSlow * vSlow + wCum * vCum) / wSum;
            vPred *= Math.Exp(Math.Min(JensenBoost * _volVar, 0.30));

            double rawEta;
            if (stalled && _vActive > Eps)
            {
                double stallFrac = _stallEmaNum / Math.Max(_stallEmaDen, Eps);
                double vActEff = _vActive * Math.Max(1.0 - StallDutyWeight * stallFrac, 0.20);
                double vEff = Math.Max(0.5 * vPred + 0.5 * vActEff, floorV);
                double remStall = (StallAlpha + _stallDur) / Math.Max(StallBeta - 1.0, 0.25);
                EstimatedSpeed = vEff;
                rawEta = (remaining / vEff) + remStall;
            }
            else
            {
                if (vPred <= Eps)
                {
                    _smoothTEnd = null;
                    _baseEta = null;
                    EtaSeconds = null;
                    EstimatedSpeed = null;
                    return null;
                }
                EstimatedSpeed = vPred;
                rawEta = remaining / vPred;
            }

            if (!IsFinite(rawEta))
            {
                _smoothTEnd = null;
                _baseEta = null;
                EtaSeconds = null;
                return null;
            }

            double etaOut = ApplyDisplaySmoothing(rawEta, t, dt);
            _baseEta = etaOut;
            EtaSeconds = etaOut;
            return etaOut;
        }

        /// <summary>Return an immutable <see cref="EtaSnapshot"/> of current progress &amp; ETA.</summary>
        public EtaSnapshot Snapshot() => new EtaSnapshot(
            completed: Completed,
            total: Total,
            remaining: Remaining,
            progress: Progress,
            elapsedSeconds: ElapsedSeconds,
            etaSeconds: EtaSeconds,
            speed: EstimatedSpeed,
            isStalled: IsStalled,
            isFinished: IsFinished,
            etaFormatted: FormatEta());

        /// <summary>Format current ETA into a human-readable string (exact 1:1 parity with Python/TS/Rust).</summary>
        public string FormatEta() => FormatEta(EtaSeconds);

        /// <summary>Format estimated speed (culture-invariant, e.g. <c>42.5 MB/s</c>).</summary>
        public string FormatSpeed(string unit = "B") => FormatSpeed(EstimatedSpeed, unit);

        /// <summary>Format a remaining-time duration (seconds) into a human-readable string.</summary>
        public static string FormatEta(double? seconds)
        {
            if (!seconds.HasValue || !IsFinite(seconds.Value))
                return "--:--";
            double clamped = seconds.Value <= 0.0 ? 0.0 : seconds.Value;
            if (clamped >= MaxFormattableSecs)
                return "--:--";
            ulong sec = (ulong)Math.Floor(clamped + 0.5);
            if (sec < 60)
                return string.Format(CultureInfo.InvariantCulture, "{0}s", sec);
            ulong mins = sec / 60;
            ulong remS = sec % 60;
            if (mins < 60)
                return string.Format(CultureInfo.InvariantCulture, "{0}m {1:D2}s", mins, remS);
            ulong hrs = mins / 60;
            ulong remM = mins % 60;
            if (hrs < 24)
                return string.Format(CultureInfo.InvariantCulture, "{0}h {1:D2}m", hrs, remM);
            ulong days = hrs / 24;
            ulong remH = hrs % 24;
            return string.Format(CultureInfo.InvariantCulture, "{0}d {1:D2}h", days, remH);
        }

        /// <summary>Format a throughput speed (culture-invariant, e.g. <c>42.5 MB/s</c> or <c>120.0 items/s</c>).</summary>
        public static string FormatSpeed(double? speed, string unit = "B")
        {
            string u = unit ?? "B";
            if (!speed.HasValue || !IsFinite(speed.Value))
                return string.Format(CultureInfo.InvariantCulture, "-- {0}/s", u);
            double v = speed.Value <= 0.0 ? 0.0 : speed.Value;
            if (u == "B")
            {
                for (int i = 0; i < ByteSuffixes.Length; i++)
                {
                    if (v < 1024.0 || i == ByteSuffixes.Length - 1)
                        return string.Format(CultureInfo.InvariantCulture, "{0:F1} {1}", v, ByteSuffixes[i]);
                    v /= 1024.0;
                }
            }
            return string.Format(CultureInfo.InvariantCulture, "{0:F1} {1}/s", v, u);
        }

        /// <inheritdoc />
        public override string ToString() => string.Format(
            CultureInfo.InvariantCulture,
            "SmartEtaEstimator(completed={0:F1}, total={1:F1}, progress={2:F1}%, eta={3})",
            Completed,
            Total,
            Progress * 100.0,
            FormatEta());
    }
}
