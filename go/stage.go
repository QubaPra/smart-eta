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
	stColdPriorFrac     = 0.20
	stColdPriorTau      = 0.05
	stCurWeightHalf     = 0.08
	stMinStallWeight    = 0.25
	stSecCurFrac        = 0.06
	stSecWarmupRatio    = 1.6
	stSecWarmupWeight   = 0.20
	stSingleSigmaBase   = 0.50
	stSingleSigmaLogMul = 0.40
	stFwScale           = 0.40
	stFwSigCap          = 0.60
	stWarmupRatio       = 1.5
	stEmaAlpha          = 0.45
	stWarmupLiveFrac    = 0.25
	stWarmupLiveMul     = 1.2
	stWarmupLiveCap     = 0.85
	stWeightCurFrac     = 0.20
	stWeightCurMul      = 0.30
	stDriftShrinkC      = 2.5
	stDriftMin          = -0.04
	stDriftMax          = 0.05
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
// and ML epochs (Pure James-Stein SNR + Fenton-Wilkinson + shrunken drift).
//
// It combines per-stage Estimator tracking (handling stalls, bursts, and speed
// drops inside the active stage) with Pure James-Stein Empirical Bayes scaling
// and Fenton-Wilkinson sum correction for future stages.
//
// Instances are not safe for concurrent use without external synchronization.
type StageEstimator struct {
	priors           []float64
	m                int
	priorsAreSeconds bool
	smoothness       float64

	origin             time.Time
	clockBase          float64
	activeIdx          int
	activeEta          *Estimator
	activeStartT       float64
	activeStalledTicks int
	activeTotalTicks   int
	stageCompleted     []bool
	stageDurations     []*float64
	completedRatios    []float64
	completedLogRatios []float64
	completedWeights   []float64
	completedIndices   []int
	lastScale          float64
	hasDispEta         bool
	dispEta            float64
	hasLastT           bool
	lastT              float64
	hasPaused          bool
	pausedAt           float64
	pausedTotal        float64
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
		priors:             parsed,
		m:                  m,
		priorsAreSeconds:   opt.PriorsAreSeconds,
		smoothness:         normalizeZero(opt.Smoothness),
		origin:             time.Now(),
		clockBase:          clockBase,
		activeIdx:          -1,
		stageCompleted:     make([]bool, m),
		stageDurations:     make([]*float64, m),
		completedRatios:    make([]float64, 0, m),
		completedLogRatios: make([]float64, 0, m),
		completedWeights:   make([]float64, 0, m),
		completedIndices:   make([]int, 0, m),
		lastScale:          1.0,
		hasLastT:           hasLastT,
		lastT:              lastT,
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
			rDone := dur / s.priors[idx]
			totTicks := s.activeTotalTicks
			if totTicks < 1 {
				totTicks = 1
			}
			rho := 1.0 - (float64(s.activeStalledTicks) / float64(totTicks))
			s.completedRatios = append(s.completedRatios, rDone)
			s.completedLogRatios = append(s.completedLogRatios, math.Log(math.Max(rDone, stMinRatio)))
			s.completedWeights = append(s.completedWeights, math.Max(stMinStallWeight, rho*rho))
			s.completedIndices = append(s.completedIndices, idx)
		}
	}
	s.activeEta = nil
	s.activeIdx = -1
	s.activeStalledTicks = 0
	s.activeTotalTicks = 0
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
	s.activeStalledTicks = 0
	s.activeTotalTicks = 0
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

func (s *StageEstimator) computeStageAndFuture(curEl, curFrac, curRem float64, mutateScale bool) (float64, float64) {
	curP := s.priors[s.activeIdx]

	// Cold-start prior ONLY when priorsAreSeconds is true.
	curRemEff := curRem
	if s.priorsAreSeconds && curFrac < stColdPriorFrac {
		priorCurRem := math.Max(curP*s.lastScale-curEl, 0.0)
		lamCold := math.Exp(-curFrac / stColdPriorTau)
		curRemEff = (1.0-lamCold)*curRem + lamCold*priorCurRem
	}

	remList := make([]float64, 0, s.m)
	pRem := 0.0
	for j := 0; j < s.m; j++ {
		if j != s.activeIdx && !s.stageCompleted[j] {
			remList = append(remList, s.priors[j])
			pRem += s.priors[j]
		}
	}
	if pRem <= 0.0 {
		return curRemEff, 0.0
	}

	curRatio := math.Max((curEl+curRemEff)/curP, stMinRatio)
	totTicks := s.activeTotalTicks
	if totTicks < 1 {
		totTicks = 1
	}
	curRho := 1.0 - (float64(s.activeStalledTicks) / float64(totTicks))
	wCurBase := (curFrac * curFrac) / (curFrac*curFrac + stCurWeightHalf)
	wCur := wCurBase * math.Max(stMinStallWeight, curRho*curRho)

	if s.priorsAreSeconds {
		nComp := len(s.completedLogRatios)
		capN := nComp
		if curFrac > stSecCurFrac {
			capN++
		}
		ys := make([]float64, nComp, capN)
		ws := make([]float64, nComp, capN)
		copy(ys, s.completedLogRatios)
		copy(ws, s.completedWeights)
		if len(s.completedRatios) >= 2 && s.completedRatios[0] > stSecWarmupRatio*s.completedRatios[1] {
			ws[0] = math.Min(ws[0], stSecWarmupWeight)
		}
		if curFrac > stSecCurFrac {
			ys = append(ys, math.Log(curRatio))
			ws = append(ws, wCur)
		}

		wSum := 0.0
		for _, w := range ws {
			wSum += w
		}
		var scale float64
		if wSum <= 1e-6 {
			scale = 1.0
		} else {
			wySum := 0.0
			wSq := 0.0
			for i := range ys {
				wySum += ws[i] * ys[i]
				wSq += ws[i] * ws[i]
			}
			yBar := wySum / wSum
			nEff := (wSum * wSum) / math.Max(wSq, 1e-9)
			var sY2, sigmaBar2 float64
			if nEff >= 1.5 && len(ys) >= 2 {
				denom := math.Max(wSum-wSq/wSum, 0.5)
				varSum := 0.0
				for i := range ys {
					diff := ys[i] - yBar
					varSum += ws[i] * diff * diff
				}
				sY2 = varSum / denom
				sigmaBar2 = sY2 / wSum
			} else {
				sY2 = 0.15
				sigmaBar2 = stSingleSigmaBase + stSingleSigmaLogMul*math.Abs(yBar)
			}

			tau2 := math.Max(0.0, yBar*yBar-sigmaBar2)
			muEB := 0.0
			if tau2+sigmaBar2 > 1e-9 {
				muEB = (tau2 / (tau2 + sigmaBar2)) * yBar
			}

			deltaFW := 0.0
			if len(remList) >= 2 && sY2 > 1e-4 && nEff >= 1.5 {
				pSqSum := 0.0
				for _, p := range remList {
					pSqSum += p * p
				}
				hRem := pSqSum / (pRem * pRem)
				sigCap := math.Min(sY2, stFwSigCap)
				deltaFW = stFwScale * (0.5*sigCap - 0.5*math.Log(1.0+hRem*(math.Exp(sigCap)-1.0)))
			}
			scale = math.Exp(muEB + deltaFW)
		}

		if mutateScale {
			s.lastScale = scale
		}
		return curRemEff, pRem * scale
	}

	// Relative weights mode (ML epochs / equal weights).
	if len(s.completedRatios) == 0 {
		scale := curRatio
		if mutateScale {
			s.lastScale = scale
		}
		return curRemEff, pRem * scale
	}

	startK := 0
	if len(s.completedRatios) >= 2 && s.completedRatios[0] > stWarmupRatio*s.completedRatios[1] {
		startK = 1
	}
	effR := s.completedRatios[startK:]
	effY := s.completedLogRatios[startK:]
	effIdx := s.completedIndices[startK:]

	emaR := effR[0]
	for j := 1; j < len(effR); j++ {
		emaR = (1.0-stEmaAlpha)*emaR + stEmaAlpha*effR[j]
	}

	var baseR float64
	if len(s.completedRatios) == 1 &&
		curFrac > stWarmupLiveFrac &&
		s.completedRatios[0] > stWarmupRatio*curRatio {
		wB := math.Min(stWarmupLiveCap, curFrac*stWarmupLiveMul)
		baseR = (1.0-wB)*emaR + wB*curRatio
	} else if curFrac > stWeightCurFrac {
		wB := stWeightCurMul * curFrac
		baseR = (1.0-wB)*emaR + wB*curRatio
	} else {
		baseR = emaR
	}

	// Shrunken linear drift for thermal throttling in ML epochs.
	bEff := 0.0
	nEffY := len(effY)
	if nEffY >= 3 {
		xSum := 0.0
		ySum := 0.0
		for i := 0; i < nEffY; i++ {
			xSum += float64(effIdx[i])
			ySum += effY[i]
		}
		xm := xSum / float64(nEffY)
		ym := ySum / float64(nEffY)
		sxx := 0.0
		for i := 0; i < nEffY; i++ {
			dx := float64(effIdx[i]) - xm
			sxx += dx * dx
		}
		if sxx > 0.5 {
			sxy := 0.0
			for i := 0; i < nEffY; i++ {
				sxy += (float64(effIdx[i]) - xm) * (effY[i] - ym)
			}
			bHat := sxy / sxx
			sse := 0.0
			for i := 0; i < nEffY; i++ {
				res := effY[i] - (ym + bHat*(float64(effIdx[i])-xm))
				sse += res * res
			}
			dof := nEffY - 2
			if dof < 1 {
				dof = 1
			}
			s2 := sse / float64(dof)
			seB := math.Sqrt(math.Max(s2/sxx, 1e-8))
			tStat := math.Abs(bHat) / math.Max(seB, 1e-3)
			shrink := math.Max(0.0, 1.0-stDriftShrinkC/math.Max(tStat*tStat, 1e-6))
			bEff = clamp(bHat*shrink, stDriftMin, stDriftMax)
		}
	}

	if mutateScale {
		s.lastScale = baseR
	}

	var futureEta float64
	if math.Abs(bEff) > 1e-4 {
		for idx, pr := range remList {
			stepI := idx + 1
			if stepI > 10 {
				stepI = 10
			}
			futureEta += pr * baseR * math.Exp(bEff*float64(stepI))
		}
	} else {
		futureEta = pRem * baseR
	}
	return curRemEff, futureEta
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
	s.activeTotalTicks++
	if s.activeEta.IsStalled() {
		s.activeStalledTicks++
	}
	if !ok {
		eta, hasEta := s.ETASeconds()
		return eta, hasEta, nil
	}

	curEl := math.Max(t-s.activeStartT, 0.0)
	curFrac := s.activeEta.Progress()
	curRemEff, futureEta := s.computeStageAndFuture(curEl, curFrac, curRem, true)
	rawEta := curRemEff + futureEta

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
	curRemEff, futureEta := s.computeStageAndFuture(curEl, curFrac, curRem, false)
	return curRemEff + futureEta, true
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
