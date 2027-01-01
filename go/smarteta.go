// Package smarteta provides a standalone, zero-dependency, empirically tuned
// progress and ETA estimator (SmartETA).
//
// It maintains O(1) memory, zero heap allocations per update, and exact 1:1
// numerical parity with the Python, TypeScript, Rust, and C# implementations
// verified against spec/test_vectors.json.
//
// Import with an explicit alias when referencing the monorepo subdirectory:
//
//	import smarteta "github.com/QubaPra/smart-eta/go"
//
// Instances of Estimator are not safe for concurrent use without external
// synchronization (e.g., sync.Mutex).
package smarteta

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"time"
)

const (
	eps                = 1e-9
	maxFormattableSecs = 9007199254740992.0 // 2^53 (~285M years, exact float64 integer range)

	// Empirically tuned constants (exact 1:1 parity across Python/TS/Rust/C#/Go).
	tauFast         = 0.8093
	tauMid          = 21.8106
	tauSlow         = 45.0
	horizonScale    = 52.0505
	horizonPower    = 1.4178
	rampTau         = 22.9202
	rampGain        = 4.0
	volDamping      = 0.6897
	acfGain         = 1.2597
	regimeNegThresh = 1.6761
	regimePosThresh = 1.3201
	regimeSlope     = 1.2563
	wFastMax        = 0.9167
	wMidBase        = 0.1446
	wSlowBase       = 0.2148
	stallAlpha      = 3.0545
	stallBeta       = 2.1296
	stallDutyWeight = 0.2832
	jensenBoost     = 0.0384
	uncQUpInit      = 1.282 * 1.25
	uncQLoInit      = 1.282 * 2.00
	uncAciGammaS    = 0.12
	uncAciGammaM    = 0.15
)

var (
	byteSuffixes = [5]string{"B/s", "KB/s", "MB/s", "GB/s", "TB/s"}
	lomaxP10Mult = math.Pow(1.0-0.10, -1.0/stallBeta) - 1.0
	lomaxP90Mult = math.Pow(1.0-0.90, -1.0/stallBeta) - 1.0
)

func ouPhi(x float64) float64 {
	if x < 1e-3 {
		return 1.0 - 0.5*x + (x*x)/6.0
	}
	if x > 40.0 {
		return 1.0 / x
	}
	return (1.0 - math.Exp(-x)) / x
}

func ouG(x float64) float64 {
	if x < 0.02 {
		return (2.0/3.0)*x - 0.5*x*x + (7.0/30.0)*x*x*x
	}
	if x > 35.0 {
		return (2.0*x - 3.0) / (x * x)
	}
	ex := math.Exp(-x)
	return (2.0*x - 3.0 + 4.0*ex - ex*ex) / (x * x)
}

// Validation errors returned by New and Reset.
var (
	ErrInvalidTotal             = errors.New("smarteta: total must be finite and >= 0")
	ErrInvalidStartTime         = errors.New("smarteta: startTime must be finite")
	ErrInvalidSmoothness        = errors.New("smarteta: smoothness must be finite")
	ErrInvalidMinUpdateInterval = errors.New("smarteta: minUpdateInterval must be finite and >= 0")
	ErrInvalidInitial           = errors.New("smarteta: initial must be finite and >= 0")
)

type config struct {
	hasStartTime      bool
	startTime         float64
	smoothness        float64
	minUpdateInterval float64
	initial           float64
}

// Option configures an Estimator constructed by New or reconfigured by Reset.
type Option func(*config)

// WithStartTime sets an explicit starting timestamp in seconds (for deterministic clocks).
// If omitted, the estimator uses an internal monotonic time.Now() origin starting at 0.0.
func WithStartTime(startTime float64) Option {
	return func(c *config) {
		c.hasStartTime = true
		c.startTime = startTime
	}
}

// WithSmoothness sets optional UI display smoothing in [0.0, 1.0].
// 0.0 (default) gives maximum raw accuracy; higher values gently damp sudden ETA jumps
// without adding steady-state lag. Values outside [0.0, 1.0] are clamped.
func WithSmoothness(smoothness float64) Option {
	return func(c *config) {
		c.smoothness = smoothness
	}
}

// WithMinUpdateInterval sets the minimum interval in seconds between full recalculations.
// Calls faster than this interval use an O(1) countdown fast-path.
func WithMinUpdateInterval(seconds float64) Option {
	return func(c *config) {
		c.minUpdateInterval = seconds
	}
}

// WithInitial sets an optional starting completed work offset (e.g. resuming a download).
func WithInitial(initial float64) Option {
	return func(c *config) {
		c.initial = initial
	}
}

// Snapshot is an immutable point-in-time summary of progress and ETA.
type Snapshot struct {
	Completed      float64  `json:"completed"`
	Total          float64  `json:"total"`
	Remaining      float64  `json:"remaining"`
	Progress       float64  `json:"progress"`
	ElapsedSeconds float64  `json:"elapsed_seconds"`
	EtaSeconds     *float64 `json:"eta_seconds"`
	Speed          *float64 `json:"speed"`
	IsStalled      bool     `json:"is_stalled"`
	IsFinished     bool     `json:"is_finished"`
	EtaFormatted   string   `json:"eta_formatted"`
	ETAP10         float64  `json:"eta_p10"`
	ETAP90         float64  `json:"eta_p90"`
	HasBounds      bool     `json:"has_bounds"`
}

// String formats a Snapshot for concise human-readable logging.
func (s Snapshot) String() string {
	etaStr := s.EtaFormatted
	if etaStr == "" {
		etaStr = "--:--"
	}
	return fmt.Sprintf("Snapshot(%.1f%%, eta=%s, stalled=%t)", s.Progress*100.0, etaStr, s.IsStalled)
}

// Estimator is an intelligent, zero-dependency progress and ETA estimator.
// Always construct instances via New or MustNew (the zero value is not ready for use until Reset).
type Estimator struct {
	smoothness        float64
	minUpdateInterval float64

	total          float64
	initial        float64
	completed      float64
	elapsedSeconds float64
	hasEta         bool
	etaSeconds     float64
	hasBounds      bool
	etaP10         float64
	etaP90         float64
	hasSpeed       bool
	estimatedSpeed float64
	isStalled      bool

	origin      time.Time
	startTime   float64
	prevT       float64
	prevC       float64
	lastT       float64
	hasBase     bool
	baseEta     float64
	hasPaused   bool
	pausedAt    float64
	pausedTotal float64

	numF, denF float64
	numM, denM float64
	numS, denS float64

	actNum, actDen, vActive float64

	volVar float64
	muLog  float64
	hasX   bool
	xPrev  float64
	cov1   float64
	var1   float64
	nAct   float64

	cusumPos, cusumNeg float64

	stallDur    float64
	stallEmaNum float64
	stallEmaDen float64

	hasSmoothEnd bool
	smoothTEnd   float64

	lastActiveT      float64
	burstCount       float64
	burstIntervalEma float64
	burstIntervalVar float64

	lowFlowDur  float64
	lowFlowC0   float64
	lowFlowT0   float64
	lowFlowVEma float64
	lowFlowVVar float64

	uncBDc      float64
	uncBDt      float64
	uncMuX      float64
	uncPrevXb   float64
	uncHasXb    bool
	uncSigX2    float64
	uncSigDiff2 float64
	uncNB       float64
	uncTheta    float64
	uncQUp      float64
	uncQLo      float64
	uncSlotSHas bool
	uncSlotST   float64
	uncSlotSC   float64
	uncSlotSV   float64
	uncSlotSSig float64
	uncSlotMHas bool
	uncSlotMT   float64
	uncSlotMC   float64
	uncSlotMV   float64
	uncSlotMSig float64
}

// New creates a new Estimator with the given total work units and optional settings.
func New(total float64, opts ...Option) (*Estimator, error) {
	var cfg config
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if !isFinite(total) || total < 0.0 {
		return nil, ErrInvalidTotal
	}
	if cfg.hasStartTime && !isFinite(cfg.startTime) {
		return nil, ErrInvalidStartTime
	}
	if !isFinite(cfg.smoothness) {
		return nil, ErrInvalidSmoothness
	}
	if !isFinite(cfg.minUpdateInterval) || cfg.minUpdateInterval < 0.0 {
		return nil, ErrInvalidMinUpdateInterval
	}
	if !isFinite(cfg.initial) || cfg.initial < 0.0 {
		return nil, ErrInvalidInitial
	}

	e := &Estimator{
		smoothness:        normalizeZero(clamp(cfg.smoothness, 0.0, 1.0)),
		minUpdateInterval: normalizeZero(cfg.minUpdateInterval),
	}
	e.initState(total, cfg.hasStartTime, cfg.startTime, cfg.initial)
	return e, nil
}

// MustNew is like New but panics if any option or total is invalid.
func MustNew(total float64, opts ...Option) *Estimator {
	e, err := New(total, opts...)
	if err != nil {
		panic(err)
	}
	return e
}

// Reset atomically resets the estimator for a new task.
// If total or startTime is invalid, the existing state is left untouched.
// Smoothness and MinUpdateInterval are preserved unless overridden by options.
func (e *Estimator) Reset(total float64, opts ...Option) error {
	cfg := config{
		smoothness:        e.smoothness,
		minUpdateInterval: e.minUpdateInterval,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if !isFinite(total) || total < 0.0 {
		return ErrInvalidTotal
	}
	if cfg.hasStartTime && !isFinite(cfg.startTime) {
		return ErrInvalidStartTime
	}
	if !isFinite(cfg.smoothness) {
		return ErrInvalidSmoothness
	}
	if !isFinite(cfg.minUpdateInterval) || cfg.minUpdateInterval < 0.0 {
		return ErrInvalidMinUpdateInterval
	}
	if !isFinite(cfg.initial) || cfg.initial < 0.0 {
		return ErrInvalidInitial
	}

	e.smoothness = normalizeZero(clamp(cfg.smoothness, 0.0, 1.0))
	e.minUpdateInterval = normalizeZero(cfg.minUpdateInterval)
	e.initState(total, cfg.hasStartTime, cfg.startTime, cfg.initial)
	return nil
}

func (e *Estimator) initState(total float64, hasStartTime bool, startTime, initial float64) {
	e.origin = time.Now()
	st := 0.0
	if hasStartTime {
		st = normalizeZero(startTime)
	}
	initC := normalizeZero(initial)
	e.total = normalizeZero(total)
	e.initial = initC
	e.startTime = st
	e.prevT = st
	e.prevC = initC
	e.lastT = st
	e.hasPaused = false
	e.pausedAt = 0.0
	e.pausedTotal = 0.0

	finished := e.total <= 0.0 || initC >= e.total
	if finished {
		e.hasBase = true
		e.baseEta = 0.0
		e.hasEta = true
		e.etaSeconds = 0.0
		e.hasBounds = true
		e.etaP10 = 0.0
		e.etaP90 = 0.0
		e.hasSmoothEnd = true
		e.smoothTEnd = st
	} else {
		e.hasBase = false
		e.baseEta = 0.0
		e.hasEta = false
		e.etaSeconds = 0.0
		e.hasBounds = false
		e.etaP10 = 0.0
		e.etaP90 = 0.0
		e.hasSmoothEnd = false
		e.smoothTEnd = 0.0
	}

	e.numF, e.denF = 0.0, 0.0
	e.numM, e.denM = 0.0, 0.0
	e.numS, e.denS = 0.0, 0.0

	e.actNum, e.actDen, e.vActive = 0.0, 0.0, 0.0

	e.volVar = 0.04
	e.muLog = 0.0
	e.hasX = false
	e.xPrev = 0.0
	e.cov1 = 0.02
	e.var1 = 0.05
	e.nAct = 0.0

	e.cusumPos, e.cusumNeg = 0.0, 0.0

	e.stallDur, e.stallEmaNum, e.stallEmaDen = 0.0, 0.0, 0.0
	e.isStalled = false

	e.lastActiveT = st
	e.burstCount = 0.0
	e.burstIntervalEma = 0.0
	e.burstIntervalVar = 0.0

	e.lowFlowDur = 0.0
	e.lowFlowC0 = initC
	e.lowFlowT0 = st
	e.lowFlowVEma = 0.0
	e.lowFlowVVar = 0.0

	e.completed = initC
	e.elapsedSeconds = 0.0
	e.hasSpeed = false
	e.estimatedSpeed = 0.0

	e.uncBDc = 0.0
	e.uncBDt = 0.0
	e.uncMuX = 0.0
	e.uncPrevXb = 0.0
	e.uncHasXb = false
	e.uncSigX2 = 0.12
	e.uncSigDiff2 = 0.015
	e.uncNB = 0.0
	e.uncTheta = 0.05
	e.uncQUp = uncQUpInit
	e.uncQLo = uncQLoInit
	e.uncSlotSHas = false
	e.uncSlotST = 0.0
	e.uncSlotSC = 0.0
	e.uncSlotSV = 0.0
	e.uncSlotSSig = 0.06
	e.uncSlotMHas = false
	e.uncSlotMT = 0.0
	e.uncSlotMC = 0.0
	e.uncSlotMV = 0.0
	e.uncSlotMSig = 0.06
}

// SetTotal dynamically updates total mid-run without resetting learned speed.
func (e *Estimator) SetTotal(total float64) (float64, bool, error) {
	if !isFinite(total) || total < 0.0 {
		eta, ok := e.EtaSeconds()
		return eta, ok, ErrInvalidTotal
	}
	tot := normalizeZero(total)
	e.total = tot

	if tot <= 0.0 || e.completed >= tot {
		e.isStalled = false
		e.hasBase = true
		e.baseEta = 0.0
		e.hasSmoothEnd = true
		e.smoothTEnd = e.lastT
		e.hasEta = true
		e.etaSeconds = 0.0
		e.hasBounds = true
		e.etaP10 = 0.0
		e.etaP90 = 0.0
		return 0.0, true, nil
	}

	if e.hasSpeed && e.estimatedSpeed > eps {
		eta := (tot - e.completed) / e.estimatedSpeed
		if isFinite(eta) {
			e.hasBase = true
			e.baseEta = eta
			e.hasSmoothEnd = true
			e.smoothTEnd = e.lastT + eta
			e.hasEta = true
			e.etaSeconds = eta
			e.computeUncertaintyBounds(eta)
			return eta, true, nil
		}
	}
	eta, ok := e.EtaSeconds()
	return eta, ok, nil
}

// Pause pauses elapsed time and speed tracking using the internal monotonic clock.
func (e *Estimator) Pause() {
	e.PauseAt(e.startTime + time.Since(e.origin).Seconds())
}

// PauseAt pauses elapsed time and speed tracking at an explicit timestamp (seconds).
func (e *Estimator) PauseAt(timestamp float64) {
	if e.hasPaused || !isFinite(timestamp) {
		return
	}
	e.hasPaused = true
	if timestamp >= e.lastT {
		e.pausedAt = timestamp
	} else {
		e.pausedAt = e.lastT
	}
}

// Resume resumes tracking after Pause using the internal monotonic clock.
func (e *Estimator) Resume() {
	e.ResumeAt(e.startTime + time.Since(e.origin).Seconds())
}

// ResumeAt resumes tracking after PauseAt, excluding paused duration from EMAs & elapsed.
func (e *Estimator) ResumeAt(timestamp float64) {
	if !e.hasPaused || !isFinite(timestamp) {
		return
	}
	pauseDur := math.Max(timestamp-e.pausedAt, 0.0)
	e.pausedTotal += pauseDur
	e.prevT += pauseDur
	e.lastT += pauseDur
	e.lastActiveT += pauseDur
	e.lowFlowT0 += pauseDur
	if e.hasSmoothEnd {
		e.smoothTEnd += pauseDur
	}
	if e.uncSlotSHas {
		e.uncSlotST += pauseDur
	}
	if e.uncSlotMHas {
		e.uncSlotMT += pauseDur
	}
	e.hasPaused = false
}

// IsPaused reports whether the estimator is currently paused.
func (e *Estimator) IsPaused() bool { return e.hasPaused }

// Predict returns a side-effect-free ETA countdown using the internal monotonic clock.
func (e *Estimator) Predict() (float64, bool) {
	return e.PredictAt(e.startTime + time.Since(e.origin).Seconds())
}

// PredictAt returns a side-effect-free ETA countdown at an explicit timestamp (seconds).
func (e *Estimator) PredictAt(timestamp float64) (float64, bool) {
	if e.IsFinished() {
		return 0.0, true
	}
	if !e.hasEta {
		return 0.0, false
	}
	if e.hasPaused || !isFinite(timestamp) {
		return e.etaSeconds, true
	}
	dtSince := timestamp - e.lastT
	if dtSince <= 0.0 {
		return e.etaSeconds, true
	}
	return math.Max(e.etaSeconds-dtSince, 0.0), true
}

// Update records cumulative completed units using the internal monotonic clock
// and returns (etaSeconds, true) when an estimate is available.
func (e *Estimator) Update(completed float64) (float64, bool) {
	return e.UpdateAt(completed, e.startTime+time.Since(e.origin).Seconds())
}

// Advance increments completed units by delta using the internal monotonic clock.
func (e *Estimator) Advance(delta float64) (float64, bool) {
	return e.AdvanceAt(delta, e.startTime+time.Since(e.origin).Seconds())
}

// AdvanceAt increments completed units by delta at an explicit timestamp (seconds).
func (e *Estimator) AdvanceAt(delta, timestamp float64) (float64, bool) {
	if !isFinite(delta) {
		return e.EtaSeconds()
	}
	if delta < 0.0 {
		delta = 0.0
	}
	return e.UpdateAt(e.completed+delta, timestamp)
}

func (e *Estimator) applyDisplaySmoothing(rawEta, timestamp, dt float64) float64 {
	if e.smoothness <= 0.0 {
		return rawEta
	}
	tEndRaw := timestamp + rawEta
	if !e.hasSmoothEnd {
		e.smoothTEnd = math.Max(tEndRaw, timestamp)
		e.hasSmoothEnd = true
		return rawEta
	}
	tauDisp := 0.5 + 11.5*(e.smoothness*e.smoothness)
	alpha := 1.0 - math.Exp(-dt/tauDisp)
	nextEnd := math.Max((1.0-alpha)*e.smoothTEnd+alpha*tEndRaw, timestamp)
	e.smoothTEnd = nextEnd
	return nextEnd - timestamp
}

// UpdateAt records cumulative completed units at an explicit timestamp (seconds)
// and returns (etaSeconds, true) when an estimate is available.
// Non-finite inputs (NaN / Inf) are safely ignored without corrupting state.
func (e *Estimator) UpdateAt(completed, timestamp float64) (float64, bool) {
	if e.hasPaused || !isFinite(completed) || !isFinite(timestamp) {
		return e.EtaSeconds()
	}

	c := completed
	if c < e.completed {
		c = e.completed
	}
	c = normalizeZero(c)
	e.completed = c

	if e.total <= 0.0 || c >= e.total {
		if timestamp > e.lastT {
			e.lastT = timestamp
		}
		if timestamp > e.prevT {
			e.prevT = timestamp
		}
		e.prevC = c
		e.elapsedSeconds = math.Max(e.lastT-e.startTime-e.pausedTotal, 0.0)
		e.isStalled = false
		e.hasSmoothEnd = true
		e.smoothTEnd = e.lastT
		e.hasBase = true
		e.baseEta = 0.0
		e.hasEta = true
		e.etaSeconds = 0.0
		e.hasBounds = true
		e.etaP10 = 0.0
		e.etaP90 = 0.0
		return 0.0, true
	}

	if timestamp <= e.lastT {
		return e.EtaSeconds()
	}

	dt := timestamp - e.prevT
	if dt <= 0.0 {
		return e.EtaSeconds()
	}

	if e.minUpdateInterval > 0.0 && dt < e.minUpdateInterval && e.hasBase {
		e.lastT = timestamp
		e.elapsedSeconds = math.Max(timestamp-e.startTime-e.pausedTotal, 0.0)
		fastEta := math.Max(e.baseEta-dt, 0.0)
		e.hasEta = true
		e.etaSeconds = fastEta
		return fastEta, true
	}

	dc := c - e.prevC
	e.lastT = timestamp
	e.prevT = timestamp
	e.prevC = c
	e.elapsedSeconds = math.Max(timestamp-e.startTime-e.pausedTotal, 0.0)
	remaining := math.Max(e.total-c, 0.0)

	if e.elapsedSeconds <= 0.0 {
		return e.EtaSeconds()
	}

	workDone := math.Max(c-e.initial, 0.0)
	vInst := dc / dt
	vCum := 0.0
	if workDone > 0.0 {
		vCum = workDone / e.elapsedSeconds
	}

	// Bias-corrected continuous-time multi-scale EMAs.
	df := math.Exp(-dt / tauFast)
	dm := math.Exp(-dt / tauMid)
	ds := math.Exp(-dt / tauSlow)

	e.numF = df*e.numF + dc
	e.denF = df*e.denF + dt
	e.numM = dm*e.numM + dc
	e.denM = dm*e.denM + dt
	e.numS = ds*e.numS + dc
	e.denS = ds*e.denS + dt

	vfRaw, vmRaw, vsRaw := 0.0, 0.0, 0.0
	if e.denF > eps {
		vfRaw = e.numF / e.denF
	}
	if e.denM > eps {
		vmRaw = e.numM / e.denM
	}
	if e.denS > eps {
		vsRaw = e.numS / e.denS
	}

	// Detect temporary stall / disconnect.
	vRef := e.vActive
	if vRef <= eps {
		vRef = math.Max(math.Max(vCum, vmRaw), eps)
	}
	rawStalled := dc <= 0.0 || vInst < 0.05*vRef

	if rawStalled && dc > 0.0 {
		if e.lowFlowDur == 0.0 {
			e.lowFlowC0 = c - dc
			e.lowFlowT0 = timestamp - dt
			e.lowFlowVEma = vInst
			e.lowFlowVVar = 0.0
		} else {
			dvLf := math.Log(math.Max(vInst, eps) / math.Max(e.lowFlowVEma, eps))
			e.lowFlowVEma = 0.7*e.lowFlowVEma + 0.3*vInst
			e.lowFlowVVar = 0.7*e.lowFlowVVar + 0.3*math.Min(dvLf*dvLf, 4.0)
		}
		e.lowFlowDur += dt
		if e.lowFlowDur >= 5.0 && math.Sqrt(math.Max(e.lowFlowVVar, 0.0)) <= 0.28 {
			rawStalled = false
			vTier := math.Max((c-e.lowFlowC0)/math.Max(timestamp-e.lowFlowT0, dt), vInst)
			e.vActive = vTier
			e.actDen = math.Min(e.actDen, e.lowFlowDur)
			e.actNum = vTier * e.actDen
			e.lowFlowDur = 0.0
		}
	} else {
		e.lowFlowDur = 0.0
	}

	stalled := rawStalled
	e.isStalled = stalled

	dsEma := math.Exp(-dt / 50.0)
	if stalled {
		e.stallEmaNum = dsEma*e.stallEmaNum + dt
	} else {
		e.stallEmaNum = dsEma * e.stallEmaNum
	}
	e.stallEmaDen = dsEma*e.stallEmaDen + dt

	if stalled {
		e.stallDur += dt
	} else {
		gap := timestamp - e.lastActiveT
		if e.stallDur > 0.0 && gap > dt*1.5 {
			e.burstCount += 1.0
			if e.burstCount == 1.0 {
				e.burstIntervalEma = gap
				e.burstIntervalVar = 0.0
			} else {
				diffG := gap - e.burstIntervalEma
				e.burstIntervalEma = 0.7*e.burstIntervalEma + 0.3*gap
				e.burstIntervalVar = 0.7*e.burstIntervalVar + 0.3*(diffG*diffG)
			}
		} else if e.stallDur == 0.0 {
			e.burstCount = math.Max(0.0, e.burstCount-0.5)
		}

		cvGapAct := math.Sqrt(math.Max(e.burstIntervalVar, 0.0)) / math.Max(e.burstIntervalEma, eps)
		chunkedConfirmed := e.burstCount >= 3.0 && cvGapAct < 0.65

		effDtAct := dt
		if chunkedConfirmed && e.stallDur > 0.0 {
			effDtAct = gap
		}
		e.lastActiveT = timestamp
		e.stallDur = 0.0

		da := math.Exp(-effDtAct / 25.0)
		e.actNum = da*e.actNum + dc
		e.actDen = da*e.actDen + effDtAct
		e.vActive = e.actNum / e.actDen

		if vInst > eps && vsRaw > eps && vCum > eps {
			vObs := vInst
			if chunkedConfirmed {
				vObs = dc / effDtAct
			}
			if vObs < eps {
				vObs = eps
			}
			dev := math.Log(vObs / vsRaw)
			cDec := math.Exp(-dt / 60.0)
			aV := 1.0 - cDec
			e.volVar = cDec*e.volVar + aV*math.Min(dev*dev, 4.0)

			xInst := math.Log(vObs)
			if !e.hasX {
				e.muLog = xInst
				e.xPrev = xInst
				e.hasX = true
			} else {
				dPrev := e.xPrev - e.muLog
				e.muLog = cDec*e.muLog + aV*xInst
				dCurr := xInst - e.muLog
				e.var1 = cDec*e.var1 + aV*math.Min(dCurr*dCurr, 5.0)
				e.cov1 = cDec*e.cov1 + aV*clamp(dPrev*dCurr, -2.0, 5.0)
				e.xPrev = xInst
				e.nAct += 1.0
			}

			diffCum := clamp(math.Log(vObs/vCum), -2.0, 2.0)
			e.cusumPos = math.Max(0.0, cDec*e.cusumPos+(diffCum-0.15)*dt)
			e.cusumNeg = math.Max(0.0, cDec*e.cusumNeg+(-diffCum-0.15)*dt)
		}
	}

	cvGap := math.Sqrt(math.Max(e.burstIntervalVar, 0.0)) / math.Max(e.burstIntervalEma, eps)
	isChunkedMode := e.burstCount >= 3.0 &&
		cvGap < 0.65 &&
		e.stallDur <= 1.5*math.Max(e.burstIntervalEma, 2.0)

	if vCum <= eps {
		e.hasSmoothEnd = false
		e.hasBase = false
		e.hasEta = false
		e.etaSeconds = 0.0
		e.hasBounds = false
		e.etaP10 = 0.0
		e.etaP90 = 0.0
		return 0.0, false
	}

	floorV := vCum * 0.03
	vFast := math.Max(vfRaw, floorV)
	vMid := math.Max(vmRaw, floorV)
	vSlow := math.Max(vsRaw, floorV)

	// Online lag-1 autocorrelation persistence.
	shrink := e.nAct / (e.nAct + 12.0)
	acf1 := clamp(e.cov1/math.Max(e.var1, 0.02), 0.0, 0.95)
	acfEff := (1.0-shrink)*0.55 + shrink*acf1
	acfTrust := clamp((0.35+acfGain*acfEff)/(0.35+acfGain*0.65), 0.2, 1.0)

	// Remaining horizon gate.
	etaRough := remaining / math.Max(vMid, vCum*0.25)
	hShort := 1.0 / (1.0 + math.Pow(etaRough/horizonScale, horizonPower))

	vol := math.Sqrt(math.Max(e.volVar, 1e-4))
	volTrust := 1.0 / (1.0 + volDamping*vol)

	// Asymmetric regime-shift detector.
	logMidCum := math.Log(vMid / vCum)
	zSigned := logMidCum / (vol + 0.08)
	normT := math.Max(e.elapsedSeconds*0.15+4.0, 1.0)
	var regScore, regThresh float64
	if zSigned < 0.0 {
		regScore = math.Abs(zSigned) + 0.5*(e.cusumNeg/normT)
		regThresh = regimeNegThresh
	} else {
		regScore = math.Abs(zSigned) + 0.5*(e.cusumPos/normT)
		regThresh = regimePosThresh
	}

	xReg := clamp((regScore-regThresh)*regimeSlope, -12.0, 12.0)
	rShift := 1.0 / (1.0 + math.Exp(-xReg))

	// Physics-bounded early slow-start ramp gate.
	earlyDecay := math.Exp(-e.elapsedSeconds / rampTau)
	rampRatio := math.Max(0.0, math.Log(vFast/vCum))
	rampGate := 1.0 - math.Exp(-rampGain*earlyDecay*rampRatio)

	wFast := wFastMax*
		(0.20+0.80*math.Max(hShort, rampGate))*
		volTrust*
		acfTrust*
		(0.5+0.5*rShift) +
		0.85*rampGate
	wMid := wMidBase *
		(0.35 + 0.65*hShort + 0.9*rShift) *
		(0.4 + 0.6*volTrust) *
		(0.4 + 0.6*acfTrust)
	wSlow := wSlowBase * (1.0 - 0.5*hShort) * (1.0 - 0.35*rShift) * (1.0 - 0.7*rampGate)
	wCum := math.Max(
		0.02,
		(1.0-hShort)*
			(1.0-0.85*rShift)*
			(1.0-0.90*rampGate)*
			(0.6+0.8*(1.0-acfTrust*volTrust)),
	)

	wSum := wFast + wMid + wSlow + wCum
	vPred := (wFast*vFast + wMid*vMid + wSlow*vSlow + wCum*vCum) / wSum
	vPred *= math.Exp(math.Min(jensenBoost*e.volVar, 0.30))

	var rawEta float64
	if stalled && e.vActive > eps && !isChunkedMode {
		stallFrac := e.stallEmaNum / math.Max(e.stallEmaDen, eps)
		vActEff := e.vActive * math.Max(1.0-stallDutyWeight*stallFrac, 0.20)
		vEff := math.Max(0.5*vPred+0.5*vActEff, floorV)
		remStall := (stallAlpha + e.stallDur) / math.Max(stallBeta-1.0, 0.25)
		e.hasSpeed = true
		e.estimatedSpeed = vEff
		rawEta = (remaining / vEff) + remStall
	} else if isChunkedMode {
		vChunk := math.Max(0.5*vCum+0.3*vSlow+0.2*vMid, floorV)
		e.hasSpeed = true
		e.estimatedSpeed = vChunk
		rawEta = remaining / vChunk
	} else {
		if vPred <= eps {
			e.hasSmoothEnd = false
			e.hasBase = false
			e.hasEta = false
			e.etaSeconds = 0.0
			e.hasBounds = false
			e.etaP10 = 0.0
			e.etaP90 = 0.0
			e.hasSpeed = false
			e.estimatedSpeed = 0.0
			return 0.0, false
		}
		e.hasSpeed = true
		e.estimatedSpeed = vPred
		rawEta = remaining / vPred
	}

	if !isFinite(rawEta) {
		e.hasSmoothEnd = false
		e.hasBase = false
		e.hasEta = false
		e.etaSeconds = 0.0
		e.hasBounds = false
		e.etaP10 = 0.0
		e.etaP90 = 0.0
		return 0.0, false
	}

	etaOut := e.applyDisplaySmoothing(rawEta, timestamp, dt)
	e.hasBase = true
	e.baseEta = etaOut
	e.hasEta = true
	e.etaSeconds = etaOut
	e.updateUncertainty(timestamp, c, dc, dt, remaining, etaOut)
	return etaOut, true
}

func (e *Estimator) computeUncertaintyBounds(etaVal float64) float64 {
	el := e.elapsedSeconds
	if el < 0.5 {
		el = 0.5
	}
	hVal := etaVal
	if hVal < 0.5 {
		hVal = 0.5
	}
	sigCap := clamp(e.uncSigX2, 0.02, 2.0)
	xH := e.uncTheta * hVal
	varPath := sigCap * ouG(xH)
	phiH := ouPhi(xH)
	oneMinusPhi := 1.0 - phiH
	varMean := (oneMinusPhi * oneMinusPhi) * (2.0 * sigCap / (e.uncTheta*el + 1.5))
	varEarly := 0.08 * math.Exp(-el/12.0)
	sigEta := math.Sqrt(math.Max(varPath+varMean+varEarly, 0.0025))

	if e.isStalled {
		stD := e.stallDur
		stP10 := (stallAlpha + stD) * lomaxP10Mult
		stP90 := (stallAlpha + stD) * lomaxP90Mult
		remStall := (stallAlpha + stD) / math.Max(stallBeta-1.0, 0.25)
		baseTr := math.Max(etaVal-remStall, 0.0)
		e.etaP10 = baseTr*math.Exp(-e.uncQLo*sigEta) + stP10
		e.etaP90 = baseTr*math.Exp(e.uncQUp*sigEta) + stP90
	} else {
		e.etaP10 = etaVal * math.Exp(-e.uncQLo*sigEta)
		e.etaP90 = math.Min(etaVal*math.Exp(e.uncQUp*sigEta), 5.0*etaVal+60.0)
	}
	e.hasBounds = true
	return sigEta
}

func (e *Estimator) updateUncertainty(t, c, dc, dt, remaining, etaOut float64) {
	if dt > 0.0 && dc > 0.0 && !e.isStalled {
		e.uncBDc += dc
		e.uncBDt += dt
		if e.uncBDt >= 1.0 {
			vb := e.uncBDc / e.uncBDt
			if vb < eps {
				vb = eps
			}
			xb := math.Log(vb)
			aMu := 1.0 - math.Exp(-e.uncBDt/60.0)
			if !e.uncHasXb {
				e.uncMuX = xb
				e.uncHasXb = true
			} else {
				dx := xb - e.uncMuX
				e.uncMuX += aMu * dx
				e.uncSigX2 = (1.0-aMu)*e.uncSigX2 + aMu*math.Min(dx*dx, 4.0)
				ddx := xb - e.uncPrevXb
				e.uncSigDiff2 = (1.0-aMu)*e.uncSigDiff2 + aMu*math.Min((ddx*ddx)/e.uncBDt, 6.0)
				e.uncNB += 1.0
				thRaw := e.uncSigDiff2 / (2.0 * math.Max(e.uncSigX2, 0.02))
				e.uncTheta = clamp((e.uncNB*thRaw+8.0*0.05)/(e.uncNB+8.0), 0.004, 0.80)
			}
			e.uncPrevXb = xb
			e.uncBDc = 0.0
			e.uncBDt = 0.0
		}
	}

	sigEta := e.computeUncertaintyBounds(etaOut)
	vPred := math.Max(remaining/math.Max(etaOut, 1e-6), eps)
	sigSlot := sigEta
	if sigSlot < 0.06 {
		sigSlot = 0.06
	}

	// 2-slot O(1) Adaptive Conformal Inference (3s and 15s).
	if !e.uncSlotSHas {
		e.uncSlotSHas = true
		e.uncSlotST = t
		e.uncSlotSC = c
		e.uncSlotSV = vPred
		e.uncSlotSSig = sigSlot
	} else if t-e.uncSlotST >= 3.0 {
		vReal := (c - e.uncSlotSC) / (t - e.uncSlotST)
		if vReal > eps {
			zS := math.Log(e.uncSlotSV/vReal) / e.uncSlotSSig
			missUp := 0.0
			if zS > e.uncQUp {
				missUp = 1.0
			}
			missLo := 0.0
			if -zS > e.uncQLo {
				missLo = 1.0
			}
			e.uncQUp = clamp(e.uncQUp+uncAciGammaS*(missUp-0.10), 0.70, 3.8)
			e.uncQLo = clamp(e.uncQLo+uncAciGammaS*(missLo-0.10), 0.70, 3.8)
		}
		e.uncSlotST = t
		e.uncSlotSC = c
		e.uncSlotSV = vPred
		e.uncSlotSSig = sigSlot
	}

	if !e.uncSlotMHas {
		e.uncSlotMHas = true
		e.uncSlotMT = t
		e.uncSlotMC = c
		e.uncSlotMV = vPred
		e.uncSlotMSig = sigSlot
	} else if t-e.uncSlotMT >= 15.0 {
		vReal := (c - e.uncSlotMC) / (t - e.uncSlotMT)
		if vReal > eps {
			zM := math.Log(e.uncSlotMV/vReal) / e.uncSlotMSig
			missUp := 0.0
			if zM > e.uncQUp {
				missUp = 1.0
			}
			missLo := 0.0
			if -zM > e.uncQLo {
				missLo = 1.0
			}
			e.uncQUp = clamp(e.uncQUp+uncAciGammaM*(missUp-0.10), 0.70, 3.8)
			e.uncQLo = clamp(e.uncQLo+uncAciGammaM*(missLo-0.10), 0.70, 3.8)
		}
		e.uncSlotMT = t
		e.uncSlotMC = c
		e.uncSlotMV = vPred
		e.uncSlotMSig = sigSlot
	}
}

// Total returns the configured total work units.
func (e *Estimator) Total() float64 { return e.total }

// Completed returns the cumulative completed work units.
func (e *Estimator) Completed() float64 { return e.completed }

// Remaining returns the remaining work units (>= 0.0).
func (e *Estimator) Remaining() float64 { return math.Max(e.total-e.completed, 0.0) }

// Progress returns the completion fraction in [0.0, 1.0].
func (e *Estimator) Progress() float64 {
	if e.total <= 0.0 {
		return 1.0
	}
	return clamp(e.completed/e.total, 0.0, 1.0)
}

// ElapsedSeconds returns elapsed seconds since start.
func (e *Estimator) ElapsedSeconds() float64 { return e.elapsedSeconds }

// EtaSeconds returns the current estimated remaining seconds and whether one is available.
func (e *Estimator) EtaSeconds() (float64, bool) {
	if !e.hasEta {
		return 0.0, false
	}
	return e.etaSeconds, true
}

// ETAP10 returns the calibrated 10th-percentile (optimistic) ETA bound in seconds.
func (e *Estimator) ETAP10() (float64, bool) {
	if !e.hasBounds {
		return 0.0, false
	}
	return e.etaP10, true
}

// ETAP90 returns the calibrated 90th-percentile (conservative) ETA bound in seconds.
func (e *Estimator) ETAP90() (float64, bool) {
	if !e.hasBounds {
		return 0.0, false
	}
	return e.etaP90, true
}

// ETABounds returns the calibrated (p10, p90) ETA uncertainty interval in seconds.
func (e *Estimator) ETABounds() (float64, float64, bool) {
	if !e.hasBounds {
		return 0.0, 0.0, false
	}
	return e.etaP10, e.etaP90, true
}

// EtaDuration returns the current ETA as a time.Duration, if available and within time.Duration range.
func (e *Estimator) EtaDuration() (time.Duration, bool) {
	if !e.hasEta || !isFinite(e.etaSeconds) || e.etaSeconds < 0.0 {
		return 0, false
	}
	const maxDurationSecs = float64(math.MaxInt64) / float64(time.Second)
	if e.etaSeconds >= maxDurationSecs-1.0 {
		return 0, false
	}
	return time.Duration(e.etaSeconds * float64(time.Second)), true
}

// EstimatedSpeed returns the current estimated effective speed (units/sec) and whether available.
func (e *Estimator) EstimatedSpeed() (float64, bool) {
	if !e.hasSpeed {
		return 0.0, false
	}
	return e.estimatedSpeed, true
}

// IsStalled reports whether the task is currently stalled (near-zero throughput).
func (e *Estimator) IsStalled() bool { return e.isStalled }

// IsFinished reports whether completed work has reached total work.
func (e *Estimator) IsFinished() bool { return e.total <= 0.0 || e.completed >= e.total }

// Smoothness returns the configured UI display smoothing in [0.0, 1.0].
func (e *Estimator) Smoothness() float64 { return e.smoothness }

// MinUpdateInterval returns the configured minimum interval (seconds) between full recalculations.
func (e *Estimator) MinUpdateInterval() float64 { return e.minUpdateInterval }

// Snapshot returns an immutable Snapshot of the current progress and ETA.
func (e *Estimator) Snapshot() Snapshot {
	var etaPtr *float64
	if e.hasEta {
		v := e.etaSeconds
		etaPtr = &v
	}
	var speedPtr *float64
	if e.hasSpeed {
		v := e.estimatedSpeed
		speedPtr = &v
	}
	var p10, p90 float64
	if e.hasBounds {
		p10 = e.etaP10
		p90 = e.etaP90
	}
	return Snapshot{
		Completed:      e.completed,
		Total:          e.total,
		Remaining:      e.Remaining(),
		Progress:       e.Progress(),
		ElapsedSeconds: e.elapsedSeconds,
		EtaSeconds:     etaPtr,
		Speed:          speedPtr,
		IsStalled:      e.isStalled,
		IsFinished:     e.IsFinished(),
		EtaFormatted:   e.FormatEta(),
		ETAP10:         p10,
		ETAP90:         p90,
		HasBounds:      e.hasBounds,
	}
}

// FormatEta formats the current ETA into a human-readable string (exact 1:1 parity with Python/TS/Rust/C#).
func (e *Estimator) FormatEta() string {
	return FormatEta(e.etaSeconds, e.hasEta)
}

// FormatETARange formats the calibrated (p10, p90) ETA interval (e.g. "1m 15s - 2m 10s").
func (e *Estimator) FormatETARange() string {
	return FormatETARange(e.etaP10, e.etaP90, e.hasBounds)
}

// FormatSpeed formats the current estimated speed (e.g. "42.5 MB/s"). Pass "B" for byte scaling.
func (e *Estimator) FormatSpeed(unit string) string {
	return FormatSpeed(e.estimatedSpeed, e.hasSpeed, unit)
}

// String formats a concise status summary for logging.
func (e *Estimator) String() string {
	return fmt.Sprintf("Estimator(%.1f%%, eta=%s)", e.Progress()*100.0, e.FormatEta())
}

// FormatEta formats a remaining-time duration (seconds) into a human-readable string.
// Matches the exact rounding and bucket boundaries of Python, TypeScript, Rust, and C#.
func FormatEta(seconds float64, ok bool) string {
	if !ok || !isFinite(seconds) {
		return "--:--"
	}
	clamped := seconds
	if clamped <= 0.0 {
		clamped = 0.0
	}
	if clamped >= maxFormattableSecs {
		return "--:--"
	}
	sec := uint64(math.Floor(clamped + 0.5))
	var buf [32]byte
	b := buf[:0]
	if sec < 60 {
		b = strconv.AppendUint(b, sec, 10)
		b = append(b, 's')
		return string(b)
	}
	mins := sec / 60
	remS := sec % 60
	if mins < 60 {
		b = strconv.AppendUint(b, mins, 10)
		b = append(b, 'm', ' ')
		if remS < 10 {
			b = append(b, '0')
		}
		b = strconv.AppendUint(b, remS, 10)
		b = append(b, 's')
		return string(b)
	}
	hrs := mins / 60
	remM := mins % 60
	if hrs < 24 {
		b = strconv.AppendUint(b, hrs, 10)
		b = append(b, 'h', ' ')
		if remM < 10 {
			b = append(b, '0')
		}
		b = strconv.AppendUint(b, remM, 10)
		b = append(b, 'm')
		return string(b)
	}
	days := hrs / 24
	remH := hrs % 24
	b = strconv.AppendUint(b, days, 10)
	b = append(b, 'd', ' ')
	if remH < 10 {
		b = append(b, '0')
	}
	b = strconv.AppendUint(b, remH, 10)
	b = append(b, 'h')
	return string(b)
}

// FormatETARange formats calibrated ETA bounds into a concise range string (e.g. "1m 15s - 2m 10s").
func FormatETARange(low, high float64, valid bool) string {
	if !valid || !isFinite(low) || !isFinite(high) {
		return "--:--"
	}
	sLo := FormatEta(low, true)
	sHi := FormatEta(high, true)
	if sLo == sHi {
		return sLo
	}
	return sLo + " - " + sHi
}

// FormatSpeed formats a speed value into a human-readable string (e.g. "42.5 MB/s").
// When unit is "B" (or empty), binary 1024-based suffixes (B/s .. TB/s) are used.
func FormatSpeed(speed float64, ok bool, unit string) string {
	if unit == "" {
		unit = "B"
	}
	if !ok || !isFinite(speed) {
		return "-- " + unit + "/s"
	}
	val := speed
	if val <= 0.0 {
		val = 0.0
	}
	if unit == "B" {
		idx := 0
		for val >= 1024.0 && idx < len(byteSuffixes)-1 {
			val /= 1024.0
			idx++
		}
		return fmt.Sprintf("%.1f %s", val, byteSuffixes[idx])
	}
	return fmt.Sprintf("%.1f %s/s", val, unit)
}

func isFinite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

func clamp(x, lo, hi float64) float64 {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

func normalizeZero(x float64) float64 {
	if x == 0.0 {
		return 0.0
	}
	return x
}
