package smarteta

import (
	"errors"
	"fmt"
	"math"
	"time"
)

const (
	// Core tuned constants (shared across all language ports).
	mfR0             = 0.04
	mfNu             = 3.0
	mfQBase          = 0.0012
	mfQShift         = 0.30
	mfVInit          = 1.8
	mfVMin           = 0.008
	mfVMax           = 4.0
	mfEpsMix         = 0.06
	mfCusumClip      = 0.70
	mfCusumThresh    = 0.20
	mfCusumDrift     = 0.18
	mfCusumDecay     = 0.35
	mfCusumDeadzone  = 0.72
	mfCusumScale     = 1.15
	mfCusumCap       = 4.0
	mfStepClip       = 1.2
	mfMinAlpha       = 1e-6
	mfMaxAlpha       = 1e8
	mfDutyTau        = 40.0
	mfMinDuty        = 0.25
	mfStallThreshold = 2.0
	mfLomaxAlpha     = 2.5
	mfLomaxDenom     = 2.5
)

var (
	mfLoTheta = math.Log(mfMinAlpha)
	mfHiTheta = math.Log(mfMaxAlpha)
	mfLog10   = math.Log(10.0)
)

// Validation errors returned by MultiFactorEstimator constructors and methods.
var (
	ErrEmptyTotals        = errors.New("smarteta: totals must contain at least one dimension")
	ErrDimensionMismatch  = errors.New("smarteta: slice length must match dimension count")
	ErrInvalidDimension   = errors.New("smarteta: dimension total must be finite and > 0")
	ErrInvalidCompleted   = errors.New("smarteta: completed/delta value must be finite and >= 0")
	ErrInvalidSmoothRange = errors.New("smarteta: smoothness must be finite and in [0.0, 1.0]")
	ErrInvalidTimestamp   = errors.New("smarteta: timestamp must be finite")
)

// MultiFactorOptions configures a MultiFactorEstimator constructed by NewMultiFactor or Reset.
type MultiFactorOptions struct {
	// Smoothness sets optional UI display smoothing in [0.0, 1.0]. Default is 0.0.
	Smoothness float64
	// Initial sets optional starting completed amounts per dimension (length must match totals).
	Initial []float64
	// StartTime sets an explicit starting timestamp in seconds (for deterministic clocks).
	// If nil, an internal monotonic clock starting at 0.0 is used.
	StartTime *float64
}

// MultiFactorEstimator is a zero-dependency O(K) online ETA estimator for K
// simultaneous cost factors (such as [bytes, files] or [text, binary, media]).
//
// Algorithm (v1.3.0): 2-Streak Student-t Log-Space EKF (Diagonal O(K), zero
// matrices, zero linear solvers) with strictly positive alpha_j = exp(theta_j)
// factor costs and built-in outlier/stall/regime-shift handling.
//
// Instances are not safe for concurrent use without external synchronization.
type MultiFactorEstimator struct {
	totals     []float64
	k          int
	smoothness float64

	origin      time.Time
	startTime   float64
	lastT       float64
	completed   []float64
	prevU       []float64
	theta       []float64
	vDiag       []float64
	uBuf        []float64
	duBuf       []float64
	alphaBuf    []float64
	qBuf        []float64
	initialized bool
	activeTime  float64
	stallTime   float64
	dutyEma     float64
	cusumPos    float64
	cusumNeg    float64
	hasDispEta  bool
	dispEta     float64
	hasRawEta   bool
	rawEta      float64
	isDone      bool
	isStalled   bool
	hasPaused   bool
	pausedAt    float64
	pausedTotal float64
}

// NewMultiFactor creates a new MultiFactorEstimator for the given per-dimension totals.
func NewMultiFactor(totals []float64, opts ...MultiFactorOptions) (*MultiFactorEstimator, error) {
	if len(totals) == 0 {
		return nil, ErrEmptyTotals
	}
	parsedTotals := make([]float64, len(totals))
	for j, t := range totals {
		if !isFinite(t) || t <= 0.0 {
			return nil, ErrInvalidDimension
		}
		parsedTotals[j] = t
	}

	var opt MultiFactorOptions
	if len(opts) > 0 {
		opt = opts[0]
	}

	if !isFinite(opt.Smoothness) || opt.Smoothness < 0.0 || opt.Smoothness > 1.0 {
		return nil, ErrInvalidSmoothRange
	}

	k := len(parsedTotals)
	initVals := make([]float64, k)
	if opt.Initial != nil {
		if len(opt.Initial) != k {
			return nil, ErrDimensionMismatch
		}
		for j, v := range opt.Initial {
			if !isFinite(v) || v < 0.0 {
				return nil, ErrInvalidInitial
			}
			initVals[j] = normalizeZero(v)
		}
	}

	startTime := 0.0
	if opt.StartTime != nil {
		if !isFinite(*opt.StartTime) {
			return nil, ErrInvalidStartTime
		}
		startTime = normalizeZero(*opt.StartTime)
	}

	m := &MultiFactorEstimator{
		totals:     parsedTotals,
		k:          k,
		smoothness: normalizeZero(opt.Smoothness),
	}
	m.initState(initVals, startTime)
	return m, nil
}

// MustNewMultiFactor is like NewMultiFactor but panics if any argument is invalid.
func MustNewMultiFactor(totals []float64, opts ...MultiFactorOptions) *MultiFactorEstimator {
	m, err := NewMultiFactor(totals, opts...)
	if err != nil {
		panic(err)
	}
	return m
}

func (m *MultiFactorEstimator) initState(initVals []float64, startTime float64) {
	k := m.k
	m.origin = time.Now()
	m.startTime = startTime
	m.lastT = startTime

	m.completed = make([]float64, k)
	m.prevU = make([]float64, k)
	m.theta = make([]float64, k)
	m.vDiag = make([]float64, k)
	m.uBuf = make([]float64, k)
	m.duBuf = make([]float64, k)
	m.alphaBuf = make([]float64, k)
	m.qBuf = make([]float64, k)

	allDone := true
	for j := 0; j < k; j++ {
		c := initVals[j]
		if c > m.totals[j] {
			c = m.totals[j]
		}
		m.completed[j] = c
		m.prevU[j] = c / m.totals[j]
		m.theta[j] = mfLog10
		m.vDiag[j] = mfVInit
		if c < m.totals[j] {
			allDone = false
		}
	}

	m.initialized = false
	m.activeTime = 0.0
	m.stallTime = 0.0
	m.dutyEma = 1.0
	m.cusumPos = 0.0
	m.cusumNeg = 0.0
	m.isDone = allDone
	if allDone {
		m.hasDispEta = true
		m.dispEta = 0.0
		m.hasRawEta = true
		m.rawEta = 0.0
	} else {
		m.hasDispEta = false
		m.dispEta = 0.0
		m.hasRawEta = false
		m.rawEta = 0.0
	}
	m.isStalled = false
	m.hasPaused = false
	m.pausedAt = 0.0
	m.pausedTotal = 0.0
}

func (m *MultiFactorEstimator) now() float64 {
	return m.startTime + time.Since(m.origin).Seconds()
}

func (m *MultiFactorEstimator) effectiveTime(rawT float64) (float64, error) {
	if !isFinite(rawT) {
		return 0.0, ErrInvalidTimestamp
	}
	if m.hasPaused {
		return m.pausedAt - m.pausedTotal, nil
	}
	return rawT - m.pausedTotal, nil
}

// Pause pauses the estimator clock using the internal monotonic clock without inflating ETA.
func (m *MultiFactorEstimator) Pause() {
	_ = m.PauseAt(m.now())
}

// PauseAt pauses the estimator clock at an explicit timestamp (seconds).
func (m *MultiFactorEstimator) PauseAt(timestamp float64) error {
	if m.hasPaused {
		return nil
	}
	if !isFinite(timestamp) {
		return ErrInvalidTimestamp
	}
	m.hasPaused = true
	m.pausedAt = timestamp
	return nil
}

// Resume resumes the estimator clock after Pause using the internal monotonic clock.
func (m *MultiFactorEstimator) Resume() {
	_ = m.ResumeAt(m.now())
}

// ResumeAt resumes the estimator clock after PauseAt at an explicit timestamp (seconds).
func (m *MultiFactorEstimator) ResumeAt(timestamp float64) error {
	if !m.hasPaused {
		return nil
	}
	if !isFinite(timestamp) {
		return ErrInvalidTimestamp
	}
	if timestamp > m.pausedAt {
		m.pausedTotal += timestamp - m.pausedAt
	}
	m.hasPaused = false
	m.pausedAt = 0.0
	return nil
}

// SetTotals updates per-dimension totals dynamically mid-flight.
func (m *MultiFactorEstimator) SetTotals(totals []float64) error {
	if len(totals) != m.k {
		return ErrDimensionMismatch
	}
	newTotals := make([]float64, m.k)
	for j, t := range totals {
		if !isFinite(t) || t <= 0.0 {
			return ErrInvalidDimension
		}
		newTotals[j] = t
	}
	allDone := true
	for j := 0; j < m.k; j++ {
		scaleRatio := newTotals[j] / m.totals[j]
		m.theta[j] = clamp(m.theta[j]+math.Log(scaleRatio), mfLoTheta, mfHiTheta)
		m.totals[j] = newTotals[j]
		m.prevU[j] = math.Min(m.completed[j]/m.totals[j], 1.0)
		if m.completed[j] < m.totals[j] {
			allDone = false
		}
	}
	m.isDone = allDone
	if m.isDone {
		m.hasRawEta = true
		m.rawEta = 0.0
		m.hasDispEta = true
		m.dispEta = 0.0
	}
	return nil
}

// Reset atomically resets estimator state for a fresh run.
// If totals is nil, the existing per-dimension totals are preserved.
func (m *MultiFactorEstimator) Reset(totals []float64, opts ...MultiFactorOptions) error {
	newTotals := m.totals
	newK := m.k
	if totals != nil {
		if len(totals) == 0 {
			return ErrEmptyTotals
		}
		parsed := make([]float64, len(totals))
		for j, t := range totals {
			if !isFinite(t) || t <= 0.0 {
				return ErrInvalidDimension
			}
			parsed[j] = t
		}
		newTotals = parsed
		newK = len(parsed)
	}

	var opt MultiFactorOptions
	if len(opts) > 0 {
		opt = opts[0]
		if !isFinite(opt.Smoothness) || opt.Smoothness < 0.0 || opt.Smoothness > 1.0 {
			return ErrInvalidSmoothRange
		}
	}

	initVals := make([]float64, newK)
	if opt.Initial != nil {
		if len(opt.Initial) != newK {
			return ErrDimensionMismatch
		}
		for j, v := range opt.Initial {
			if !isFinite(v) || v < 0.0 {
				return ErrInvalidInitial
			}
			initVals[j] = normalizeZero(v)
		}
	}

	startTime := 0.0
	if opt.StartTime != nil {
		if !isFinite(*opt.StartTime) {
			return ErrInvalidStartTime
		}
		startTime = normalizeZero(*opt.StartTime)
	}

	m.totals = newTotals
	m.k = newK
	if len(opts) > 0 {
		m.smoothness = normalizeZero(opt.Smoothness)
	}
	m.initState(initVals, startTime)
	return nil
}

// Update records cumulative completed amounts for each dimension using the internal
// monotonic clock and returns (etaSeconds, ok, err).
func (m *MultiFactorEstimator) Update(completed []float64) (float64, bool, error) {
	return m.UpdateAt(completed, m.now())
}

// UpdateAt records cumulative completed amounts for each dimension at an explicit
// timestamp (seconds) and returns (etaSeconds, ok, err).
func (m *MultiFactorEstimator) UpdateAt(completed []float64, timestamp float64) (float64, bool, error) {
	if len(completed) != m.k {
		return 0.0, false, ErrDimensionMismatch
	}
	for _, v := range completed {
		if !isFinite(v) || v < 0.0 {
			return 0.0, false, ErrInvalidCompleted
		}
	}
	t, err := m.effectiveTime(timestamp)
	if err != nil {
		return 0.0, false, err
	}

	allDone := true
	for j := 0; j < m.k; j++ {
		if completed[j] > m.completed[j] {
			m.completed[j] = math.Min(completed[j], m.totals[j])
		}
		m.uBuf[j] = math.Min(m.completed[j]/m.totals[j], 1.0)
		if m.completed[j] < m.totals[j] {
			allDone = false
		}
	}

	if allDone {
		copy(m.prevU, m.uBuf)
		if t > m.lastT {
			m.lastT = t
		}
		m.isDone = true
		m.isStalled = false
		m.hasRawEta = true
		m.rawEta = 0.0
		m.hasDispEta = true
		m.dispEta = 0.0
		return 0.0, true, nil
	}

	dt := t - m.lastT
	if dt <= 0.0 {
		copy(m.prevU, m.uBuf)
		eta, ok := m.ETASeconds()
		return eta, ok, nil
	}

	duSum := 0.0
	for j := 0; j < m.k; j++ {
		du := m.uBuf[j] - m.prevU[j]
		if du < 0.0 {
			du = 0.0
		}
		m.duBuf[j] = du
		duSum += du
	}
	m.lastT = t
	copy(m.prevU, m.uBuf)

	aDuty := 1.0 - math.Exp(-dt/mfDutyTau)
	if duSum <= 1e-12 {
		m.stallTime += dt
		m.dutyEma = (1.0 - aDuty) * m.dutyEma
		m.isStalled = m.stallTime >= mfStallThreshold
	} else {
		m.activeTime += dt
		m.stallTime = 0.0
		m.dutyEma = (1.0-aDuty)*m.dutyEma + aDuty
		m.isStalled = false

		if !m.initialized {
			initA := clamp(dt/duSum, mfMinAlpha, mfMaxAlpha)
			initTh := math.Log(initA)
			for j := 0; j < m.k; j++ {
				m.theta[j] = initTh
			}
			m.initialized = true
		}

		predDt := 0.0
		for j := 0; j < m.k; j++ {
			a := math.Exp(m.theta[j])
			m.alphaBuf[j] = a
			predDt += a * m.duBuf[j]
		}
		if predDt < 1e-9 {
			predDt = 1e-9
		}
		eT := math.Log(dt / predDt)

		// 2-Streak CUSUM gate: single outlier stays below deadzone -> shift = 0.0.
		cLR := clamp(eT, -mfCusumClip, mfCusumClip)
		if cLR > mfCusumThresh {
			m.cusumPos = math.Min(mfCusumCap, m.cusumPos+cLR-mfCusumDrift)
			m.cusumNeg *= mfCusumDecay
		} else if cLR < -mfCusumThresh {
			m.cusumNeg = math.Min(mfCusumCap, m.cusumNeg-cLR-mfCusumDrift)
			m.cusumPos *= mfCusumDecay
		} else {
			m.cusumPos *= mfCusumDecay
			m.cusumNeg *= mfCusumDecay
		}

		peakC := math.Max(m.cusumPos, m.cusumNeg)
		shift := clamp((peakC-mfCusumDeadzone)/mfCusumScale, 0.0, 1.0)

		hq := 0.0
		for j := 0; j < m.k; j++ {
			hj := (1.0-mfEpsMix)*((m.alphaBuf[j]*m.duBuf[j])/predDt) + mfEpsMix*(m.duBuf[j]/duSum)
			vj := math.Min(mfVMax, m.vDiag[j]+mfQBase*hj+mfQShift*shift)
			m.vDiag[j] = vj
			qj := vj * hj
			m.qBuf[j] = qj
			hq += hj * qj
		}

		s0 := hq + mfR0
		wRob := math.Pow((mfNu+1.0)/(mfNu+(eT*eT)/math.Max(s0, 1e-9)), 1.0-shift)
		rEff := mfR0 / math.Max(wRob, 0.015)

		sTot := hq + rEff
		if sTot > 1e-12 {
			for j := 0; j < m.k; j++ {
				kGain := m.qBuf[j] / sTot
				step := clamp(kGain*eT, -mfStepClip, mfStepClip)
				m.theta[j] = clamp(m.theta[j]+step, mfLoTheta, mfHiTheta)
				m.vDiag[j] = clamp(m.vDiag[j]-(m.qBuf[j]*m.qBuf[j])/sTot, mfVMin, mfVMax)
			}
		}
	}

	if !m.initialized {
		return 0.0, false, nil
	}

	rawEta := 0.0
	for j := 0; j < m.k; j++ {
		remU := 1.0 - m.uBuf[j]
		if remU < 0.0 {
			remU = 0.0
		}
		rawEta += math.Exp(m.theta[j]) * remU
	}
	rawEta /= math.Max(m.dutyEma, mfMinDuty)
	if m.stallTime >= mfStallThreshold {
		rawEta += (mfLomaxAlpha + m.stallTime) / mfLomaxDenom
	}

	m.hasRawEta = true
	m.rawEta = rawEta
	if m.smoothness > 0.0 && m.hasDispEta {
		expected := math.Max(m.dispEta-dt, 0.0)
		tauDisp := 1.5 + 8.0*m.smoothness
		aDisp := 1.0 - math.Exp(-dt/tauDisp)
		m.dispEta = expected + aDisp*(rawEta-expected)
	} else {
		m.dispEta = rawEta
		m.hasDispEta = true
	}

	return m.dispEta, true, nil
}

// Advance increments each dimension by delta amounts using the internal monotonic clock.
func (m *MultiFactorEstimator) Advance(deltas []float64) (float64, bool, error) {
	return m.AdvanceAt(deltas, m.now())
}

// AdvanceAt increments each dimension by delta amounts at an explicit timestamp (seconds).
func (m *MultiFactorEstimator) AdvanceAt(deltas []float64, timestamp float64) (float64, bool, error) {
	if len(deltas) != m.k {
		return 0.0, false, ErrDimensionMismatch
	}
	nextCompleted := make([]float64, m.k)
	for j, d := range deltas {
		if !isFinite(d) || d < 0.0 {
			return 0.0, false, ErrInvalidCompleted
		}
		nextCompleted[j] = m.completed[j] + d
	}
	return m.UpdateAt(nextCompleted, timestamp)
}

// Predict returns a side-effect-free ETA query using the internal monotonic clock.
func (m *MultiFactorEstimator) Predict() (float64, bool) {
	return m.PredictAt(m.now())
}

// PredictAt returns a side-effect-free ETA query at an explicit timestamp (seconds).
func (m *MultiFactorEstimator) PredictAt(timestamp float64) (float64, bool) {
	if m.isDone {
		return 0.0, true
	}
	if !m.initialized || !m.hasDispEta {
		return 0.0, false
	}
	t, err := m.effectiveTime(timestamp)
	if err != nil {
		return m.dispEta, true
	}
	dt := math.Max(t-m.lastT, 0.0)
	return math.Max(m.dispEta-dt, 0.0), true
}

// FormatETA formats the current ETA using the standard smart-eta formatter.
func (m *MultiFactorEstimator) FormatETA() string {
	return FormatEta(m.dispEta, m.hasDispEta)
}

// ETASeconds returns the current estimated remaining seconds and whether one is available.
func (m *MultiFactorEstimator) ETASeconds() (float64, bool) {
	if !m.hasDispEta {
		return 0.0, false
	}
	return m.dispEta, true
}

// Progress returns the unweighted mean completion fraction across all K dimensions in [0.0, 1.0].
func (m *MultiFactorEstimator) Progress() float64 {
	sum := 0.0
	for j := 0; j < m.k; j++ {
		sum += m.completed[j] / m.totals[j]
	}
	return sum / float64(m.k)
}

// IsDone reports whether all dimensions have reached their totals.
func (m *MultiFactorEstimator) IsDone() bool {
	return m.isDone
}

// IsPaused reports whether the estimator clock is currently paused.
func (m *MultiFactorEstimator) IsPaused() bool {
	return m.hasPaused
}

// IsStalled reports whether progress has been stalled beyond the stall threshold.
func (m *MultiFactorEstimator) IsStalled() bool {
	return m.isStalled
}

// Elapsed returns elapsed active+stall seconds since start (excluding paused time).
func (m *MultiFactorEstimator) Elapsed() float64 {
	return math.Max(m.lastT-m.startTime, 0.0)
}

// Weights returns a copy of the current estimated total seconds per full dimension (alpha = exp(theta) vector).
func (m *MultiFactorEstimator) Weights() []float64 {
	out := make([]float64, m.k)
	for j := 0; j < m.k; j++ {
		out[j] = math.Exp(m.theta[j])
	}
	return out
}

// String formats a concise status summary for logging.
func (m *MultiFactorEstimator) String() string {
	return fmt.Sprintf("MultiFactorEstimator(%.1f%%, eta=%s)", m.Progress()*100.0, m.FormatETA())
}
