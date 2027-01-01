package smarteta_test

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	smarteta "github.com/QubaPra/smart-eta/go"
)

type v12SpecFile struct {
	MultiFactorCases []multiFactorCase `json:"multifactor_cases"`
	StageCases       []stageCase       `json:"stage_cases"`
}

type multiFactorCase struct {
	Name       string            `json:"name"`
	Totals     []float64         `json:"totals"`
	Smoothness float64           `json:"smoothness"`
	StartTime  float64           `json:"start_time"`
	Steps      []multiFactorStep `json:"steps"`
}

type multiFactorStep struct {
	Completed         []float64 `json:"completed"`
	Timestamp         float64   `json:"timestamp"`
	ExpectedEta       *float64  `json:"expected_eta"`
	ExpectedFormatted string    `json:"expected_formatted"`
}

type stageCase struct {
	Name             string      `json:"name"`
	Priors           []float64   `json:"priors"`
	PriorsAreSeconds bool        `json:"priors_are_seconds"`
	Smoothness       float64     `json:"smoothness"`
	Steps            []stageStep `json:"steps"`
}

type stageStep struct {
	Action            string   `json:"action"`
	Index             int      `json:"index"`
	Total             float64  `json:"total"`
	Completed         float64  `json:"completed"`
	Timestamp         float64  `json:"timestamp"`
	ExpectedEta       *float64 `json:"expected_eta"`
	ExpectedFormatted string   `json:"expected_formatted"`
}

func loadV12Spec(t *testing.T) v12SpecFile {
	t.Helper()
	specPath := filepath.Join("..", "spec", "test_vectors.json")
	data, err := os.ReadFile(specPath)
	if err != nil {
		t.Fatalf("failed to read %s: %v", specPath, err)
	}
	var sf v12SpecFile
	if err := json.Unmarshal(data, &sf); err != nil {
		t.Fatalf("failed to parse test_vectors.json: %v", err)
	}
	return sf
}

func TestMultiFactorParityAgainstSpecVectors(t *testing.T) {
	sf := loadV12Spec(t)
	if len(sf.MultiFactorCases) == 0 {
		t.Fatal("test_vectors.json contains no multifactor_cases")
	}

	for _, tc := range sf.MultiFactorCases {
		t.Run(tc.Name, func(t *testing.T) {
			st := tc.StartTime
			est, err := smarteta.NewMultiFactor(tc.Totals, smarteta.MultiFactorOptions{
				Smoothness: tc.Smoothness,
				StartTime:  &st,
			})
			if err != nil {
				t.Fatalf("NewMultiFactor failed: %v", err)
			}
			for i, step := range tc.Steps {
				eta, ok, err := est.UpdateAt(step.Completed, step.Timestamp)
				if err != nil {
					t.Fatalf("step %d (t=%v): UpdateAt error: %v", i, step.Timestamp, err)
				}
				if step.ExpectedEta == nil {
					if ok {
						t.Fatalf("step %d (t=%v): expected nil eta, got %v", i, step.Timestamp, eta)
					}
				} else {
					if !ok || math.Abs(eta-*step.ExpectedEta) > 1e-6 {
						t.Fatalf("step %d (t=%v): eta mismatch got=%v (ok=%v) want=%v", i, step.Timestamp, eta, ok, *step.ExpectedEta)
					}
				}
				if gotFmt := est.FormatETA(); gotFmt != step.ExpectedFormatted {
					t.Fatalf("step %d (t=%v): formatted got=%q want=%q", i, step.Timestamp, gotFmt, step.ExpectedFormatted)
				}
			}
		})
	}
}

func TestStageParityAgainstSpecVectors(t *testing.T) {
	sf := loadV12Spec(t)
	if len(sf.StageCases) == 0 {
		t.Fatal("test_vectors.json contains no stage_cases")
	}

	for _, tc := range sf.StageCases {
		t.Run(tc.Name, func(t *testing.T) {
			est, err := smarteta.NewStage(tc.Priors, smarteta.StageOptions{
				PriorsAreSeconds: tc.PriorsAreSeconds,
				Smoothness:       tc.Smoothness,
			})
			if err != nil {
				t.Fatalf("NewStage failed: %v", err)
			}
			for i, step := range tc.Steps {
				switch step.Action {
				case "start":
					if err := est.StartStageAt(step.Index, step.Total, step.Timestamp); err != nil {
						t.Fatalf("step %d (start %d): %v", i, step.Index, err)
					}
				case "update":
					eta, ok, err := est.UpdateAt(step.Completed, step.Timestamp)
					if err != nil {
						t.Fatalf("step %d (update): %v", i, err)
					}
					if step.ExpectedEta == nil {
						if ok {
							t.Fatalf("step %d (t=%v): expected nil eta, got %v", i, step.Timestamp, eta)
						}
					} else {
						if !ok || math.Abs(eta-*step.ExpectedEta) > 1e-6 {
							t.Fatalf("step %d (t=%v): eta mismatch got=%v (ok=%v) want=%v", i, step.Timestamp, eta, ok, *step.ExpectedEta)
						}
					}
					if gotFmt := est.FormatETA(); gotFmt != step.ExpectedFormatted {
						t.Fatalf("step %d (t=%v): formatted got=%q want=%q", i, step.Timestamp, gotFmt, step.ExpectedFormatted)
					}
				case "finish":
					if err := est.FinishStageAt(step.Timestamp); err != nil {
						t.Fatalf("step %d (finish): %v", i, err)
					}
					eta, ok := est.ETASeconds()
					if step.ExpectedEta != nil {
						if !ok || math.Abs(eta-*step.ExpectedEta) > 1e-6 {
							t.Fatalf("step %d (finish t=%v): eta mismatch got=%v (ok=%v) want=%v", i, step.Timestamp, eta, ok, *step.ExpectedEta)
						}
					}
					if step.ExpectedFormatted != "" {
						if gotFmt := est.FormatETA(); gotFmt != step.ExpectedFormatted {
							t.Fatalf("step %d (finish t=%v): formatted got=%q want=%q", i, step.Timestamp, gotFmt, step.ExpectedFormatted)
						}
					}
				default:
					t.Fatalf("step %d: unknown action %q", i, step.Action)
				}
			}
		})
	}
}

func TestMultiFactorLifecycleAndValidation(t *testing.T) {
	if _, err := smarteta.NewMultiFactor(nil); !errors.Is(err, smarteta.ErrEmptyTotals) {
		t.Fatalf("expected ErrEmptyTotals, got %v", err)
	}
	if _, err := smarteta.NewMultiFactor([]float64{100.0, 0.0}); !errors.Is(err, smarteta.ErrInvalidDimension) {
		t.Fatalf("expected ErrInvalidDimension, got %v", err)
	}
	if _, err := smarteta.NewMultiFactor([]float64{100.0}, smarteta.MultiFactorOptions{Smoothness: 1.5}); !errors.Is(err, smarteta.ErrInvalidSmoothRange) {
		t.Fatalf("expected ErrInvalidSmoothRange, got %v", err)
	}
	if _, err := smarteta.NewMultiFactor([]float64{100.0, 200.0}, smarteta.MultiFactorOptions{Initial: []float64{10.0}}); !errors.Is(err, smarteta.ErrDimensionMismatch) {
		t.Fatalf("expected ErrDimensionMismatch, got %v", err)
	}

	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("expected MustNewMultiFactor(nil) to panic")
			}
		}()
		smarteta.MustNewMultiFactor(nil)
	}()

	st := 0.0
	est := smarteta.MustNewMultiFactor([]float64{100.0, 200.0}, smarteta.MultiFactorOptions{
		StartTime: &st,
	})
	if _, _, err := est.UpdateAt([]float64{10.0}, 1.0); !errors.Is(err, smarteta.ErrDimensionMismatch) {
		t.Fatalf("expected ErrDimensionMismatch on UpdateAt, got %v", err)
	}

	eta1, ok1, err := est.UpdateAt([]float64{25.0, 50.0}, 2.0)
	if err != nil || !ok1 || eta1 <= 0.0 {
		t.Fatalf("UpdateAt failed: eta=%v ok=%v err=%v", eta1, ok1, err)
	}

	// PredictAt counts down without mutating state.
	pred, predOk := est.PredictAt(3.0)
	if !predOk || math.Abs(pred-(eta1-1.0)) > 1e-9 {
		t.Fatalf("PredictAt mismatch: got=%v want=%v", pred, eta1-1.0)
	}

	// Pause and Resume exclude paused duration.
	if err := est.PauseAt(3.0); err != nil {
		t.Fatalf("PauseAt error: %v", err)
	}
	if !est.IsPaused() {
		t.Fatal("expected IsPaused() == true")
	}
	if err := est.ResumeAt(13.0); err != nil {
		t.Fatalf("ResumeAt error: %v", err)
	}
	if est.IsPaused() {
		t.Fatal("expected IsPaused() == false")
	}

	// AdvanceAt after resume (effective t = 15 - 10 = 5, dt = 3).
	eta2, ok2, err := est.AdvanceAt([]float64{25.0, 50.0}, 15.0)
	if err != nil || !ok2 || eta2 <= 0.0 {
		t.Fatalf("AdvanceAt failed: eta=%v ok=%v err=%v", eta2, ok2, err)
	}

	// Stall detection.
	if _, _, err := est.UpdateAt([]float64{50.0, 100.0}, 18.0); err != nil {
		t.Fatalf("stall UpdateAt error: %v", err)
	}
	if !est.IsStalled() {
		t.Fatal("expected IsStalled() == true after 3s stall")
	}

	// Weights copy is independent of internal state.
	w := est.Weights()
	if len(w) != 2 || w[0] <= 0.0 || w[1] <= 0.0 {
		t.Fatalf("unexpected Weights: %v", w)
	}

	// SetTotals dynamically rescales.
	if err := est.SetTotals([]float64{200.0, 400.0}); err != nil {
		t.Fatalf("SetTotals error: %v", err)
	}
	if est.IsDone() {
		t.Fatal("expected IsDone() == false after increasing totals")
	}

	// Complete and check IsDone.
	etaDone, okDone, err := est.UpdateAt([]float64{200.0, 400.0}, 30.0)
	if err != nil || !okDone || etaDone != 0.0 || !est.IsDone() || est.Progress() != 1.0 {
		t.Fatalf("done state unexpected: eta=%v ok=%v err=%v done=%v prog=%v", etaDone, okDone, err, est.IsDone(), est.Progress())
	}

	// Monotonic Update/Advance/Predict/Pause/Resume smoke check.
	live := smarteta.MustNewMultiFactor([]float64{100.0, 100.0})
	time.Sleep(10 * time.Millisecond)
	if _, ok, err := live.Update([]float64{10.0, 10.0}); err != nil || !ok {
		t.Fatalf("live Update failed: ok=%v err=%v", ok, err)
	}
	live.Pause()
	live.Resume()
	if _, ok := live.Predict(); !ok {
		t.Fatal("live Predict failed")
	}
}

func TestStageLifecycleAndValidation(t *testing.T) {
	if _, err := smarteta.NewStage(nil); !errors.Is(err, smarteta.ErrEmptyPriors) {
		t.Fatalf("expected ErrEmptyPriors, got %v", err)
	}
	if _, err := smarteta.NewStage([]float64{1.0, -2.0}); !errors.Is(err, smarteta.ErrInvalidPrior) {
		t.Fatalf("expected ErrInvalidPrior, got %v", err)
	}
	if _, err := smarteta.NewStage([]float64{1.0}, smarteta.StageOptions{Smoothness: -0.1}); !errors.Is(err, smarteta.ErrInvalidSmoothRange) {
		t.Fatalf("expected ErrInvalidSmoothRange, got %v", err)
	}

	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("expected MustNewStage(nil) to panic")
			}
		}()
		smarteta.MustNewStage(nil)
	}()

	est := smarteta.MustNewStage([]float64{10.0, 20.0}, smarteta.StageOptions{
		PriorsAreSeconds: true,
	})
	if _, _, err := est.UpdateAt(10.0, 1.0); !errors.Is(err, smarteta.ErrNoActiveStage) {
		t.Fatalf("expected ErrNoActiveStage before StartStage, got %v", err)
	}
	if err := est.SetStageTotal(50.0); !errors.Is(err, smarteta.ErrNoActiveStage) {
		t.Fatalf("expected ErrNoActiveStage on SetStageTotal, got %v", err)
	}
	if err := est.StartStageAt(2, 100.0, 0.0); !errors.Is(err, smarteta.ErrInvalidStageIndex) {
		t.Fatalf("expected ErrInvalidStageIndex, got %v", err)
	}

	if err := est.StartStageAt(0, 100.0, 0.0); err != nil {
		t.Fatalf("StartStageAt(0) error: %v", err)
	}
	if est.StageIndex() != 0 || est.StageCount() != 2 {
		t.Fatalf("unexpected stage index/count: %d/%d", est.StageIndex(), est.StageCount())
	}

	eta1, ok1, err := est.UpdateAt(50.0, 5.0)
	if err != nil || !ok1 || eta1 <= 0.0 {
		t.Fatalf("UpdateAt failed: eta=%v ok=%v err=%v", eta1, ok1, err)
	}
	if stageEta, ok := est.StageETASeconds(); !ok || stageEta <= 0.0 {
		t.Fatalf("StageETASeconds failed: %v (%v)", stageEta, ok)
	}
	if pred, ok := est.PredictAt(6.0); !ok || pred <= 0.0 {
		t.Fatalf("PredictAt failed: %v (%v)", pred, ok)
	}

	// Pause/Resume and SetStageTotal.
	if err := est.PauseAt(6.0); err != nil || !est.IsPaused() {
		t.Fatalf("PauseAt failed: err=%v paused=%v", err, est.IsPaused())
	}
	if err := est.ResumeAt(16.0); err != nil || est.IsPaused() {
		t.Fatalf("ResumeAt failed: err=%v paused=%v", err, est.IsPaused())
	}
	if err := est.SetStageTotal(120.0); err != nil {
		t.Fatalf("SetStageTotal error: %v", err)
	}
	if _, ok, err := est.AdvanceAt(70.0, 22.0); err != nil || !ok {
		t.Fatalf("AdvanceAt error: ok=%v err=%v", ok, err)
	}

	// Start stage 1 auto-finishes stage 0.
	if err := est.StartStageAt(1, 100.0, 22.0); err != nil {
		t.Fatalf("StartStageAt(1) error: %v", err)
	}
	durs := est.StageDurations()
	if len(durs) != 2 || durs[0] == nil || math.Abs(*durs[0]-12.0) > 1e-9 || durs[1] != nil {
		t.Fatalf("unexpected StageDurations after stage 0: %+v", durs)
	}

	if _, _, err := est.UpdateAt(100.0, 42.0); err != nil {
		t.Fatalf("stage 1 UpdateAt error: %v", err)
	}
	if err := est.FinishStageAt(42.0); err != nil {
		t.Fatalf("FinishStageAt error: %v", err)
	}
	if !est.IsDone() || est.Progress() != 1.0 {
		t.Fatalf("expected done pipeline: done=%v progress=%v", est.IsDone(), est.Progress())
	}
	durs2 := est.StageDurations()
	if durs2[1] == nil || math.Abs(*durs2[1]-20.0) > 1e-9 {
		t.Fatalf("unexpected stage 1 duration: %+v", durs2)
	}

	// Monotonic smoke test.
	live := smarteta.MustNewStage([]float64{1.0, 1.0})
	if err := live.StartStage(0, 10.0); err != nil {
		t.Fatalf("live StartStage error: %v", err)
	}
	time.Sleep(10 * time.Millisecond)
	if _, ok, err := live.Advance(5.0); err != nil || !ok {
		t.Fatalf("live Advance failed: ok=%v err=%v", ok, err)
	}
	live.Pause()
	live.Resume()
	live.FinishStage()
}

func TestV13OutlierRejectionAndStageColdStart(t *testing.T) {
	// MultiFactor Student-t EKF: single outlier tick should not blow up ETA.
	st := 0.0
	mf := smarteta.MustNewMultiFactor([]float64{1000.0, 1000.0}, smarteta.MultiFactorOptions{
		StartTime: &st,
	})
	for i := 1; i <= 5; i++ {
		if _, ok, err := mf.UpdateAt([]float64{float64(i * 50), float64(i * 50)}, float64(i)); err != nil || !ok {
			t.Fatalf("steady step %d failed: ok=%v err=%v", i, ok, err)
		}
	}
	etaBefore, _ := mf.ETASeconds()
	// Single 10x slow tick (av lock / GC pause): 1-tick outlier stays below 2-streak deadzone.
	etaSpike, okSpike, err := mf.UpdateAt([]float64{300.0, 300.0}, 15.0)
	if err != nil || !okSpike || etaSpike > etaBefore*3.0 {
		t.Fatalf("single outlier inflated ETA too much: before=%v after=%v err=%v", etaBefore, etaSpike, err)
	}

	// Stage cold-start prior smoothly anchors very early active-stage progress.
	stg := smarteta.MustNewStage([]float64{20.0, 30.0}, smarteta.StageOptions{
		PriorsAreSeconds: true,
	})
	if err := stg.StartStageAt(0, 1000.0, 0.0); err != nil {
		t.Fatalf("StartStageAt error: %v", err)
	}
	// Very early noisy spike (1% done in 0.01s -> raw stage ETA ~1s, prior says ~20s).
	etaEarly, okEarly, err := stg.UpdateAt(10.0, 0.01)
	if err != nil || !okEarly || etaEarly < 35.0 || etaEarly > 55.0 {
		t.Fatalf("cold-start prior did not anchor early stage ETA: got=%v ok=%v err=%v", etaEarly, okEarly, err)
	}
}
