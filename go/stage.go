package smarteta

import (
	"errors"
	"fmt"
	"math"
	"time"
)

const (
	// Core tuned constants (shared across all language ports).
	stMinRatio          = 1e-4
	stCurStageFracSec   = 0.12
	stCurStageWeightMul = 1.15
	stMultiKappaBase    = 0.12
	stMultiKappaVarMul  = 3.5
	stSingleKappaBase   = 0.45
	stSingleKappaLogMul = 0.35
	stWarmupRatio       = 1.5
	stEmaAlpha          = 0.45
	stWarmupLiveFrac    = 0.25
	stWarmupLiveMul     = 1.2
	stWarmupLiveCap     = 0.85
	stWeightCurFrac     = 0.20
	stWeightCurMul      = 0.30
)

// Validation errors returned by StageEstimator constructors and methods.
var (
	ErrEmptyPriors       = errors.New("smarteta: priors must contain at least one stage")
	ErrInvalidPrior      = errors.New("smarteta: each prior must be finite and > 0")
	ErrInvalidStageIndex = errors.New("smarteta: stage index out of range")
	ErrNoActiveStage     = errors.New("smarteta: no active stage; call StartStage first")
)

// StageOptions configures a StageEstimator constructed by NewStage.
type StageOptions struct {
	// PriorsAreSeconds indicates whether priors represent estimated seconds (true)
	// or relative weights such as ML epochs (false, default).
	PriorsAreSeconds bool
	// Smoothness sets optional UI display smoothing in [0.0, 1.0]. Default is 0.0.
	Smoothness float64
	// StartTime sets an explicit starting timestamp in seconds (for deterministic clocks).
	// If nil, an internal monotonic clock starting at 0.0 is used.
	StartTime *float64
}

// StageEstimator is a zero-dependency ETA estimator for multi-stage pipelines
// and ML epochs (Consistency-Gated Empirical Bayes).
//
// It combines per-stage Estimator tracking (handling stalls, bursts, and speed
// drops inside the active stage) with consistency-gated Empirical Bayes scaling
// for future stages.
//
// Instances are not safe for concurrent use without external synchronization.
type StageEstimator struct {
	priors           []float64
	m                int
	priorsAreSeconds bool
	smoothness       float64

	origin          time.Time
	clockBase       float64
	activeIdx       int
	activeEta       *Estimator
	activeStartT    float64
	stageCompleted  []bool
	stageDurations  []*float64
	completedRatios []float64
	hasDispEta      bool
	dispEta         float64
	hasLastT        bool
	lastT           float64
	hasPaused       bool
	pausedAt        float64
	pausedTotal     float64
}

// NewStage creates a new StageEstimator for a pipeline with the given stage priors.
func NewStage(priors []float64, opts ...StageOptions) (*StageEstimator, error) {
	if len(priors) == 0 {
		return nil, ErrEmptyPriors
	}
	parsed := make([]float64, len(priors))
	for i, p := range priors {
		if !isFinite(p) || p <= 0.0 {
			return nil, ErrInvalidPrior
		}
		parsed[i] = p
	}

	var opt StageOptions
	if len(opts) > 0 {
		opt = opts[0]
	}

	if !isFinite(opt.Smoothness) || opt.Smoothness < 0.0 || opt.Smoothness > 1.0 {
		return nil, ErrInvalidSmoothRange
	}

	clockBase := 0.0
	hasLastT := false
	lastT := 0.0
	if opt.StartTime != nil {
		if !isFinite(*opt.StartTime) {
			return nil, ErrInvalidStartTime
		}
		clockBase = normalizeZero(*opt.StartTime)
		hasLastT = true
		lastT = clockBase
	}

	m := len(parsed)
	return &StageEstimator{
		priors:           parsed,
		m:                m,
		priorsAreSeconds: opt.PriorsAreSeconds,
		smoothness:       normalizeZero(opt.Smoothness),
		origin:           time.Now(),
		clockBase:        clockBase,
		activeIdx:        -1,
		stageCompleted:   make([]bool, m),
		stageDurations:   make([]*float64, m),
		completedRatios:  make([]float64, 0, m),
		hasLastT:         hasLastT,
		lastT:            lastT,
	}, nil
}

// MustNewStage is like NewStage but panics if any argument is invalid.
func MustNewStage(priors []float64, opts ...StageOptions) *StageEstimator {
	s, err := NewStage(priors, opts...)
	if err != nil {
		panic(err)
	}
	return s
}

func (s *StageEstimator) now() float64 {
	return s.clockBase + time.Since(s.origin).Seconds()
}

func (s *StageEstimator) effectiveTime(rawT float64) (float64, error) {
	if !isFinite(rawT) {
		return 0.0, ErrInvalidTimestamp
	}
	if s.hasPaused {
		return s.pausedAt - s.pausedTotal, nil
	}
	return rawT - s.pausedTotal, nil
}

// Pause pauses the pipeline clock using the internal monotonic clock without inflating ETA.
func (s *StageEstimator) Pause() {
	_ = s.PauseAt(s.now())
}

// PauseAt pauses the pipeline clock at an explicit timestamp (seconds).
func (s *StageEstimator) PauseAt(timestamp float64) error {
	if s.hasPaused {
		return nil
	}
	if !isFinite(timestamp) {
		return ErrInvalidTimestamp
	}
	s.hasPaused = true
	s.pausedAt = timestamp
	return nil
}

// Resume resumes the pipeline clock after Pause using the internal monotonic clock.
func (s *StageEstimator) Resume() {
	_ = s.ResumeAt(s.now())
}

// ResumeAt resumes the pipeline clock after PauseAt at an explicit timestamp (seconds).
func (s *StageEstimator) ResumeAt(timestamp float64) error {
	if !s.hasPaused {
		return nil
	}
	if !isFinite(timestamp) {
		return ErrInvalidTimestamp
	}
	if timestamp > s.pausedAt {
		s.pausedTotal += timestamp - s.pausedAt
	}
	s.hasPaused = false
	s.pausedAt = 0.0
	return nil
}

// FinishStage marks the currently active stage as complete using the internal monotonic clock.
func (s *StageEstimator) FinishStage() {
	_ = s.FinishStageAt(s.now())
}

// FinishStageAt marks the currently active stage as complete at an explicit timestamp (seconds).
func (s *StageEstimator) FinishStageAt(timestamp float64) error {
	if s.activeIdx < 0 || s.activeEta == nil {
		return nil
	}
	t, err := s.effectiveTime(timestamp)
	if err != nil {
		return err
	}
	dur := math.Max(t-s.activeStartT, 0.0)
	idx := s.activeIdx
	if !s.stageCompleted[idx] {
		s.stageCompleted[idx] = true
		d := dur
		s.stageDurations[idx] = &d
		if dur > 0.0 {
			s.completedRatios = append(s.completedRatios, dur/s.priors[idx])
		}
	}
	s.activeEta = nil
	s.activeIdx = -1
	s.hasLastT = true
	s.lastT = t
	if s.IsDone() {
		s.hasDispEta = true
		s.dispEta = 0.0
	}
	return nil
}

// StartStage starts stage index with its work total (auto-finishes any previous active stage)
// using the internal monotonic clock. An optional initial completed offset may be provided.
func (s *StageEstimator) StartStage(index int, total float64, initial ...float64) error {
	return s.StartStageAt(index, total, s.now(), initial...)
}

// StartStageAt starts stage index with its work total at an explicit timestamp (seconds)
// (auto-finishes any previous active stage). An optional initial completed offset may be provided.
func (s *StageEstimator) StartStageAt(index int, total, timestamp float64, initial ...float64) error {
	if index < 0 || index >= s.m {
		return ErrInvalidStageIndex
	}
	initVal := 0.0
	if len(initial) > 0 {
		initVal = initial[0]
	}
	t, err := s.effectiveTime(timestamp)
	if err != nil {
		return err
	}
	active, err := New(
		total,
		WithSmoothness(0.0),
		WithInitial(initVal),
		WithStartTime(t),
	)
	if err != nil {
		return err
	}
	if s.activeIdx >= 0 && s.activeEta != nil {
		if err := s.FinishStageAt(t + s.pausedTotal); err != nil {
			return err
		}
	}
	s.activeIdx = index
	s.activeStartT = t
	s.activeEta = active
	s.hasLastT = true
	s.lastT = t
	return nil
}

// SetStageTotal dynamically updates total work of the currently active stage.
func (s *StageEstimator) SetStageTotal(total float64) error {
	if s.activeEta == nil {
		return ErrNoActiveStage
	}
	_, _, err := s.activeEta.SetTotal(total)
	return err
}

func (s *StageEstimator) computeFutureETA(curEl, curFrac, curRem float64) float64 {
	remPriors := 0.0
	for j := 0; j < s.m; j++ {
		if j != s.activeIdx && !s.stageCompleted[j] {
			remPriors += s.priors[j]
		}
	}
	if remPriors <= 0.0 {
		return 0.0
	}

	curP := s.priors[s.activeIdx]
	curRatio := (curEl + curRem) / curP

	if s.priorsAreSeconds {
		nComp := len(s.completedRatios)
		includeCur := curFrac > stCurStageFracSec
		nTotal := nComp
		if includeCur {
			nTotal++
		}
		if nTotal == 0 {
			return remPriors
		}

		logVals := make([]float64, 0, nTotal)
		weights := make([]float64, 0, nTotal)
		wTot := 0.0
		wLogSum := 0.0
		for _, r := range s.completedRatios {
			lv := math.Log(math.Max(r, stMinRatio))
			logVals = append(logVals, lv)
			weights = append(weights, 1.0)
			wTot += 1.0
			wLogSum += lv
		}
		if includeCur {
			lv := math.Log(math.Max(curRatio, stMinRatio))
			w := math.Min(1.0, curFrac*stCurStageWeightMul)
			logVals = append(logVals, lv)
			weights = append(weights, w)
			wTot += w
			wLogSum += w * lv
		}

		logMean := wLogSum / wTot
		var effKappa float64
		if len(logVals) >= 2 {
			varSum := 0.0
			for i := range logVals {
				diff := logVals[i] - logMean
				varSum += weights[i] * diff * diff
			}
			variance := varSum / wTot
			effKappa = stMultiKappaBase + stMultiKappaVarMul*variance
		} else {
			effKappa = stSingleKappaBase + stSingleKappaLogMul*math.Abs(logMean)
		}
		scale := math.Exp((wTot * logMean) / (wTot + effKappa))
		return remPriors * scale
	}

	// Relative weights mode (no prior seconds, e.g. ML epochs).
	var scale float64
	if len(s.completedRatios) == 0 {
		scale = curRatio
	} else {
		emaR := s.completedRatios[0]
		for j := 1; j < len(s.completedRatios); j++ {
			r := s.completedRatios[j]
			if j == 1 && s.completedRatios[0] > stWarmupRatio*r {
				emaR = r
			} else {
				emaR = (1.0-stEmaAlpha)*emaR + stEmaAlpha*r
			}
		}

		if len(s.completedRatios) == 1 &&
			curFrac > stWarmupLiveFrac &&
			s.completedRatios[0] > stWarmupRatio*curRatio {
			wCur := math.Min(stWarmupLiveCap, curFrac*stWarmupLiveMul)
			scale = (1.0-wCur)*emaR + wCur*curRatio
		} else if curFrac > stWeightCurFrac {
			wCur := stWeightCurMul * curFrac
			scale = (1.0-wCur)*emaR + wCur*curRatio
		} else {
			scale = emaR
		}
	}
	return remPriors * scale
}

// Update records active stage progress using the internal monotonic clock
// and returns total pipeline ETA as (etaSeconds, ok, err).
func (s *StageEstimator) Update(completed float64) (float64, bool, error) {
	return s.UpdateAt(completed, s.now())
}

// UpdateAt records active stage progress at an explicit timestamp (seconds)
// and returns total pipeline ETA as (etaSeconds, ok, err).
func (s *StageEstimator) UpdateAt(completed, timestamp float64) (float64, bool, error) {
	if s.activeEta == nil || s.activeIdx < 0 {
		return 0.0, false, ErrNoActiveStage
	}
	t, err := s.effectiveTime(timestamp)
	if err != nil {
		return 0.0, false, err
	}
	dt := 0.0
	if s.hasLastT {
		dt = t - s.lastT
	}
	s.hasLastT = true
	s.lastT = t

	curRem, ok := s.activeEta.UpdateAt(completed, t)
	if !ok {
		eta, hasEta := s.ETASeconds()
		return eta, hasEta, nil
	}

	curEl := math.Max(t-s.activeStartT, 0.0)
	curFrac := s.activeEta.Progress()
	futureEta := s.computeFutureETA(curEl, curFrac, curRem)
	rawEta := curRem + futureEta

	if s.smoothness > 0.0 && s.hasDispEta && dt > 0.0 {
		expected := math.Max(s.dispEta-dt, 0.0)
		tauDisp := 1.0 + 6.0*s.smoothness
		aDisp := 1.0 - math.Exp(-dt/tauDisp)
		s.dispEta = expected + aDisp*(rawEta-expected)
	} else {
		s.dispEta = rawEta
		s.hasDispEta = true
	}

	return s.dispEta, true, nil
}

// Advance increments active stage progress by delta using the internal monotonic clock.
func (s *StageEstimator) Advance(delta float64) (float64, bool, error) {
	return s.AdvanceAt(delta, s.now())
}

// AdvanceAt increments active stage progress by delta at an explicit timestamp (seconds).
func (s *StageEstimator) AdvanceAt(delta, timestamp float64) (float64, bool, error) {
	if s.activeEta == nil || s.activeIdx < 0 {
		return 0.0, false, ErrNoActiveStage
	}
	if !isFinite(delta) || delta < 0.0 {
		return 0.0, false, ErrInvalidCompleted
	}
	return s.UpdateAt(s.activeEta.Completed()+delta, timestamp)
}

// Predict returns a side-effect-free pipeline ETA query using the internal monotonic clock.
func (s *StageEstimator) Predict() (float64, bool) {
	return s.PredictAt(s.now())
}

// PredictAt returns a side-effect-free pipeline ETA query at an explicit timestamp (seconds).
func (s *StageEstimator) PredictAt(timestamp float64) (float64, bool) {
	if s.IsDone() {
		return 0.0, true
	}
	if s.activeEta == nil || s.activeIdx < 0 {
		return s.ETASeconds()
	}
	t, err := s.effectiveTime(timestamp)
	if err != nil {
		return s.ETASeconds()
	}
	curRem, ok := s.activeEta.PredictAt(t)
	if !ok {
		return s.ETASeconds()
	}
	curEl := math.Max(t-s.activeStartT, 0.0)
	curFrac := s.activeEta.Progress()
	return curRem + s.computeFutureETA(curEl, curFrac, curRem), true
}

// FormatETA formats the current total pipeline ETA using the standard smart-eta formatter.
func (s *StageEstimator) FormatETA() string {
	return FormatEta(s.dispEta, s.hasDispEta)
}

// ETASeconds returns the current total pipeline ETA in seconds and whether one is available.
func (s *StageEstimator) ETASeconds() (float64, bool) {
	if !s.hasDispEta {
		return 0.0, false
	}
	return s.dispEta, true
}

// StageETASeconds returns the remaining ETA of the currently active stage in seconds.
func (s *StageEstimator) StageETASeconds() (float64, bool) {
	if s.activeEta == nil {
		return 0.0, false
	}
	return s.activeEta.EtaSeconds()
}

// StageIndex returns the index of the currently active stage, or -1 if none is active.
func (s *StageEstimator) StageIndex() int {
	return s.activeIdx
}

// StageCount returns the total number of stages in the pipeline.
func (s *StageEstimator) StageCount() int {
	return s.m
}

// Progress returns the prior-weighted pipeline completion fraction in [0.0, 1.0].
func (s *StageEstimator) Progress() float64 {
	totalW := 0.0
	doneW := 0.0
	for j := 0; j < s.m; j++ {
		totalW += s.priors[j]
		if s.stageCompleted[j] {
			doneW += s.priors[j]
		} else if j == s.activeIdx && s.activeEta != nil {
			doneW += s.priors[j] * s.activeEta.Progress()
		}
	}
	return clamp(doneW/totalW, 0.0, 1.0)
}

// IsDone reports whether all stages in the pipeline have been completed.
func (s *StageEstimator) IsDone() bool {
	for j := 0; j < s.m; j++ {
		if !s.stageCompleted[j] {
			return false
		}
	}
	return true
}

// IsPaused reports whether the pipeline clock is currently paused.
func (s *StageEstimator) IsPaused() bool {
	return s.hasPaused
}

// StageDurations returns a slice of recorded actual durations (seconds) for each stage.
// Unfinished stages have a nil entry.
func (s *StageEstimator) StageDurations() []*float64 {
	out := make([]*float64, s.m)
	for j := 0; j < s.m; j++ {
		if s.stageDurations[j] != nil {
			d := *s.stageDurations[j]
			out[j] = &d
		}
	}
	return out
}

// String formats a concise status summary for logging.
func (s *StageEstimator) String() string {
	return fmt.Sprintf("StageEstimator(%.1f%%, stage=%d/%d, eta=%s)", s.Progress()*100.0, s.activeIdx, s.m, s.FormatETA())
}
