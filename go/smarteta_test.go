package smarteta_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	smarteta "github.com/QubaPra/smart-eta/go"
)

type testVectorFile struct {
	Cases []testVectorCase `json:"cases"`
}

type testVectorCase struct {
	Name              string           `json:"name"`
	Total             float64          `json:"total"`
	StartTime         float64          `json:"start_time"`
	Smoothness        float64          `json:"smoothness"`
	MinUpdateInterval float64          `json:"min_update_interval"`
	Steps             []testVectorStep `json:"steps"`
}

type testVectorStep struct {
	Timestamp         float64  `json:"timestamp"`
	Completed         float64  `json:"completed"`
	ExpectedEta       *float64 `json:"expected_eta"`
	ExpectedFormatted string   `json:"expected_formatted"`
	ExpectedP10       *float64 `json:"expected_p10"`
	ExpectedP90       *float64 `json:"expected_p90"`
	ExpectedRange     string   `json:"expected_range"`
}

func TestExactParityAgainstSpecVectors(t *testing.T) {
	specPath := filepath.Join("..", "spec", "test_vectors.json")
	data, err := os.ReadFile(specPath)
	if err != nil {
		t.Fatalf("failed to read %s: %v", specPath, err)
	}
	var vf testVectorFile
	if err := json.Unmarshal(data, &vf); err != nil {
		t.Fatalf("failed to parse test_vectors.json: %v", err)
	}
	if len(vf.Cases) == 0 {
		t.Fatal("test_vectors.json contains no cases")
	}

	for _, tc := range vf.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			est, err := smarteta.New(
				tc.Total,
				smarteta.WithStartTime(tc.StartTime),
				smarteta.WithSmoothness(tc.Smoothness),
				smarteta.WithMinUpdateInterval(tc.MinUpdateInterval),
			)
			if err != nil {
				t.Fatalf("New failed: %v", err)
			}
			for i, step := range tc.Steps {
				eta, ok := est.UpdateAt(step.Completed, step.Timestamp)
				if step.ExpectedEta == nil {
					if ok {
						t.Fatalf("step %d (t=%v): expected nil eta, got %v", i, step.Timestamp, eta)
					}
					if p10, p10Ok := est.ETAP10(); p10Ok {
						t.Fatalf("step %d (t=%v): expected nil p10, got %v", i, step.Timestamp, p10)
					}
					if p90, p90Ok := est.ETAP90(); p90Ok {
						t.Fatalf("step %d (t=%v): expected nil p90, got %v", i, step.Timestamp, p90)
					}
					if lo, hi, bOk := est.ETABounds(); bOk {
						t.Fatalf("step %d (t=%v): expected nil bounds, got (%v, %v)", i, step.Timestamp, lo, hi)
					}
				} else {
					if !ok || math.Abs(eta-*step.ExpectedEta) > 1e-6 {
						t.Fatalf("step %d (t=%v): eta mismatch got=%v (ok=%v) want=%v", i, step.Timestamp, eta, ok, *step.ExpectedEta)
					}
					if step.ExpectedP10 != nil {
						p10, p10Ok := est.ETAP10()
						if !p10Ok || math.Abs(p10-*step.ExpectedP10) > 1e-6 {
							t.Fatalf("step %d (t=%v): p10 mismatch got=%v (ok=%v) want=%v", i, step.Timestamp, p10, p10Ok, *step.ExpectedP10)
						}
					}
					if step.ExpectedP90 != nil {
						p90, p90Ok := est.ETAP90()
						if !p90Ok || math.Abs(p90-*step.ExpectedP90) > 1e-6 {
							t.Fatalf("step %d (t=%v): p90 mismatch got=%v (ok=%v) want=%v", i, step.Timestamp, p90, p90Ok, *step.ExpectedP90)
						}
					}
					if step.ExpectedP10 != nil && step.ExpectedP90 != nil {
						lo, hi, bOk := est.ETABounds()
						if !bOk || math.Abs(lo-*step.ExpectedP10) > 1e-6 || math.Abs(hi-*step.ExpectedP90) > 1e-6 || lo > hi {
							t.Fatalf("step %d (t=%v): bounds mismatch got=(%v, %v, %v) want=(%v, %v)", i, step.Timestamp, lo, hi, bOk, *step.ExpectedP10, *step.ExpectedP90)
						}
					}
				}

				if gotFmt := est.FormatEta(); gotFmt != step.ExpectedFormatted {
					t.Fatalf("step %d (t=%v): formatted got=%q want=%q", i, step.Timestamp, gotFmt, step.ExpectedFormatted)
				}
				if gotRange := est.FormatETARange(); gotRange != step.ExpectedRange {
					t.Fatalf("step %d (t=%v): range got=%q want=%q", i, step.Timestamp, gotRange, step.ExpectedRange)
				}
			}
		})
	}
}

func TestValidationAndAtomicReset(t *testing.T) {
	if _, err := smarteta.New(-1.0); !errors.Is(err, smarteta.ErrInvalidTotal) {
		t.Fatalf("expected ErrInvalidTotal, got %v", err)
	}
	if _, err := smarteta.New(math.NaN()); !errors.Is(err, smarteta.ErrInvalidTotal) {
		t.Fatalf("expected ErrInvalidTotal for NaN, got %v", err)
	}
	if _, err := smarteta.New(math.Inf(1)); !errors.Is(err, smarteta.ErrInvalidTotal) {
		t.Fatalf("expected ErrInvalidTotal for Inf, got %v", err)
	}
	if _, err := smarteta.New(100.0, smarteta.WithStartTime(math.NaN())); !errors.Is(err, smarteta.ErrInvalidStartTime) {
		t.Fatalf("expected ErrInvalidStartTime, got %v", err)
	}
	if _, err := smarteta.New(100.0, smarteta.WithSmoothness(math.Inf(1))); !errors.Is(err, smarteta.ErrInvalidSmoothness) {
		t.Fatalf("expected ErrInvalidSmoothness, got %v", err)
	}
	if _, err := smarteta.New(100.0, smarteta.WithMinUpdateInterval(-0.1)); !errors.Is(err, smarteta.ErrInvalidMinUpdateInterval) {
		t.Fatalf("expected ErrInvalidMinUpdateInterval, got %v", err)
	}

	est := smarteta.MustNew(100.0, smarteta.WithStartTime(0.0))
	est.UpdateAt(40.0, 2.0)
	prevEta, prevOk := est.EtaSeconds()
	if !prevOk {
		t.Fatal("expected valid eta before failed reset")
	}

	// Failed Reset must not corrupt existing state.
	if err := est.Reset(-5.0); !errors.Is(err, smarteta.ErrInvalidTotal) {
		t.Fatalf("expected ErrInvalidTotal on Reset, got %v", err)
	}
	if est.Completed() != 40.0 {
		t.Fatalf("Reset corrupted Completed: %v", est.Completed())
	}
	afterEta, afterOk := est.EtaSeconds()
	if !afterOk || afterEta != prevEta {
		t.Fatalf("Reset corrupted EtaSeconds: got=%v want=%v", afterEta, prevEta)
	}

	// Valid Reset preserves non-zero Smoothness/MinUpdateInterval unless overridden.
	est2 := smarteta.MustNew(100.0, smarteta.WithSmoothness(0.5), smarteta.WithMinUpdateInterval(0.25))
	if err := est2.Reset(300.0, smarteta.WithStartTime(math.NaN())); !errors.Is(err, smarteta.ErrInvalidStartTime) {
		t.Fatalf("expected ErrInvalidStartTime on Reset, got %v", err)
	}
	if est2.Total() != 100.0 || est2.Smoothness() != 0.5 || est2.MinUpdateInterval() != 0.25 {
		t.Fatal("failed Reset mutated estimator state")
	}
	if err := est2.Reset(300.0); err != nil {
		t.Fatalf("unexpected Reset error: %v", err)
	}
	if est2.Smoothness() != 0.5 || est2.MinUpdateInterval() != 0.25 {
		t.Fatalf("Reset did not preserve options: smooth=%v interval=%v", est2.Smoothness(), est2.MinUpdateInterval())
	}
	if err := est2.Reset(400.0, smarteta.WithSmoothness(0.8)); err != nil {
		t.Fatalf("unexpected Reset override error: %v", err)
	}
	if est2.Smoothness() != 0.8 || est2.MinUpdateInterval() != 0.25 {
		t.Fatalf("Reset override unexpected: smooth=%v interval=%v", est2.Smoothness(), est2.MinUpdateInterval())
	}

	// MustNew panics on invalid input.
	func() {
		defer func() {
			if recover() == nil {
				t.Fatal("expected MustNew(-1) to panic")
			}
		}()
		smarteta.MustNew(-1.0)
	}()
}

func TestMonotonicUpdateAndAdvanceWithStartTime(t *testing.T) {
	est := smarteta.MustNew(1000.0, smarteta.WithStartTime(100.0))
	time.Sleep(15 * time.Millisecond)
	eta, ok := est.Update(100.0)
	if !ok || eta <= 0.0 {
		t.Fatalf("Update() with WithStartTime(100) failed: eta=%v ok=%v", eta, ok)
	}
	if est.Remaining() != 900.0 {
		t.Fatalf("Remaining unexpected: %v", est.Remaining())
	}
	time.Sleep(15 * time.Millisecond)
	eta2, ok2 := est.Advance(100.0)
	if !ok2 || eta2 <= 0.0 || est.Completed() != 200.0 {
		t.Fatalf("Advance() failed: eta=%v ok=%v completed=%v", eta2, ok2, est.Completed())
	}
}

func TestEdgeCasesNaNInfBackwardAndZeroTotal(t *testing.T) {
	z := smarteta.MustNew(0.0, smarteta.WithStartTime(0.0))
	if !z.IsFinished() || z.Progress() != 1.0 {
		t.Fatal("total=0 should start finished with progress=1.0")
	}
	if eta, ok := z.EtaSeconds(); !ok || eta != 0.0 {
		t.Fatalf("total=0 expected eta=0, got %v (%v)", eta, ok)
	}

	est := smarteta.MustNew(100.0, smarteta.WithStartTime(0.0))
	eta1, ok := est.UpdateAt(20.0, 2.0)
	if !ok {
		t.Fatal("expected valid eta1")
	}

	// NaN, Inf, backward timestamps, and regressive completed must be ignored safely.
	for _, pair := range [][2]float64{
		{math.NaN(), 3.0},
		{math.Inf(1), 3.0},
		{30.0, math.NaN()},
		{30.0, math.Inf(-1)},
		{30.0, 1.0}, // backward timestamp
	} {
		got, gotOk := est.UpdateAt(pair[0], pair[1])
		if !gotOk || got != eta1 {
			t.Fatalf("bad input %v changed eta: got=%v want=%v", pair, got, eta1)
		}
	}

	// Advance with NaN or negative delta must not crash or regress completed.
	est.AdvanceAt(math.NaN(), 3.0)
	est.AdvanceAt(-10.0, 3.0)
	if est.Completed() != 30.0 {
		t.Fatalf("Completed regressed: %v", est.Completed())
	}

	// Long sleep / huge dt should not overflow or produce NaN.
	etaSleep, okSleep := est.UpdateAt(25.0, 1e6)
	if !okSleep || math.IsNaN(etaSleep) || math.IsInf(etaSleep, 0) {
		t.Fatalf("huge dt produced invalid eta: %v (%v)", etaSleep, okSleep)
	}
}

func TestMinUpdateIntervalFastPath(t *testing.T) {
	est := smarteta.MustNew(1000.0, smarteta.WithStartTime(0.0), smarteta.WithMinUpdateInterval(1.0))
	eta1, ok1 := est.UpdateAt(100.0, 1.0)
	if !ok1 {
		t.Fatal("expected valid eta1")
	}
	// Fast-path call (dt = 0.25 < 1.0)
	etaFast, okFast := est.UpdateAt(125.0, 1.25)
	if !okFast || math.Abs(etaFast-(eta1-0.25)) > 1e-9 {
		t.Fatalf("fast-path mismatch: got=%v want=%v", etaFast, eta1-0.25)
	}
	if est.ElapsedSeconds() != 1.25 {
		t.Fatalf("ElapsedSeconds not updated on fast-path: %v", est.ElapsedSeconds())
	}
	// Subsequent full recalculation at t=2.0
	eta2, ok2 := est.UpdateAt(200.0, 2.0)
	if !ok2 || math.IsNaN(eta2) {
		t.Fatalf("full recalc after fast-path failed: %v (%v)", eta2, ok2)
	}
}

func TestSmoothnessNoLagAndNoNegativeDebt(t *testing.T) {
	est := smarteta.MustNew(100.0, smarteta.WithStartTime(0.0), smarteta.WithSmoothness(0.7))
	for i := 1; i <= 9; i++ {
		eta, ok := est.UpdateAt(float64(i*10), float64(i))
		if !ok || eta < 0.0 {
			t.Fatalf("step %d invalid eta=%v", i, eta)
		}
	}
	etaDone, ok := est.UpdateAt(100.0, 10.0)
	if !ok || etaDone != 0.0 || !est.IsFinished() {
		t.Fatalf("finished state wrong: eta=%v ok=%v finished=%v", etaDone, ok, est.IsFinished())
	}
}

func TestFormattingDurationSnapshotAndNegativeZero(t *testing.T) {
	cases := []struct {
		sec  float64
		ok   bool
		want string
	}{
		{0, false, "--:--"},
		{math.NaN(), true, "--:--"},
		{math.Inf(1), true, "--:--"},
		{math.MaxFloat64, true, "--:--"},
		{-5.0, true, "0s"},
		{44.5, true, "45s"},
		{59.5, true, "1m 00s"},
		{3599.9, true, "1h 00m"},
		{86399.9, true, "1d 00h"},
		{90000.0, true, "1d 01h"},
	}
	for _, tc := range cases {
		if got := smarteta.FormatEta(tc.sec, tc.ok); got != tc.want {
			t.Fatalf("FormatEta(%v, %v) = %q, want %q", tc.sec, tc.ok, got, tc.want)
		}
	}

	negZero := math.Copysign(0.0, -1.0)
	if got := smarteta.FormatSpeed(negZero, true, "B"); got != "0.0 B/s" {
		t.Fatalf("FormatSpeed(-0.0) = %q", got)
	}
	if got := smarteta.FormatSpeed(2.5*math.Pow(1024, 4), true, "B"); got != "2.5 TB/s" {
		t.Fatalf("FormatSpeed(TB) = %q", got)
	}
	if got := smarteta.FormatSpeed(12.34, true, "items"); got != "12.3 items/s" {
		t.Fatalf("FormatSpeed(items) = %q", got)
	}
	if got := smarteta.FormatSpeed(0, false, "B"); got != "-- B/s" {
		t.Fatalf("FormatSpeed(false, B) = %q", got)
	}
	if got := smarteta.FormatSpeed(0, false, "items"); got != "-- items/s" {
		t.Fatalf("FormatSpeed(false, items) = %q", got)
	}

	est := smarteta.MustNew(
		100.0,
		smarteta.WithStartTime(negZero),
		smarteta.WithSmoothness(negZero),
		smarteta.WithMinUpdateInterval(negZero),
	)
	if math.Signbit(est.Smoothness()) || math.Signbit(est.MinUpdateInterval()) {
		t.Fatal("-0.0 was not normalized")
	}
	est.UpdateAt(negZero, 0.0)
	if math.Signbit(est.Completed()) || strings.Contains(est.String(), "-0.0%") {
		t.Fatalf("-0.0 leaked into Completed/String: %q", est.String())
	}

	// Huge ETA should return ok=false from EtaDuration instead of overflowing int64.
	huge := smarteta.MustNew(1e30, smarteta.WithStartTime(0.0))
	huge.UpdateAt(1.0, 1.0)
	if _, durOk := huge.EtaDuration(); durOk {
		t.Fatal("expected EtaDuration to return ok=false on int64 overflow")
	}

	est.UpdateAt(50.0, 1.0)
	dur, ok := est.EtaDuration()
	if !ok || dur < 500*time.Millisecond {
		t.Fatalf("EtaDuration unexpected: %v (%v)", dur, ok)
	}
	if !strings.Contains(est.String(), "50.0%") {
		t.Fatalf("String() unexpected: %q", est.String())
	}

	snap := est.Snapshot()
	if snap.EtaSeconds == nil || snap.Speed == nil || !snap.HasBounds || snap.ETAP10 > snap.ETAP90 || !strings.Contains(snap.String(), "50.0%") {
		t.Fatalf("Snapshot unexpected: %+v", snap)
	}
	if _, err := json.Marshal(snap); err != nil {
		t.Fatalf("json.Marshal(Snapshot) failed: %v", err)
	}

	var zeroSnap smarteta.Snapshot
	if zeroSnap.HasBounds || !strings.Contains(zeroSnap.String(), "--:--") {
		t.Fatalf("zero Snapshot.String() unexpected: %q", zeroSnap.String())
	}

	// FormatETARange package helper edge cases.
	if got := smarteta.FormatETARange(10.0, 20.0, false); got != "--:--" {
		t.Fatalf("FormatETARange(invalid) = %q", got)
	}
	if got := smarteta.FormatETARange(math.NaN(), 20.0, true); got != "--:--" {
		t.Fatalf("FormatETARange(NaN) = %q", got)
	}
	if got := smarteta.FormatETARange(10.0, math.Inf(1), true); got != "--:--" {
		t.Fatalf("FormatETARange(Inf) = %q", got)
	}
	if got := smarteta.FormatETARange(0.0, 0.0, true); got != "0s" {
		t.Fatalf("FormatETARange(0, 0) = %q", got)
	}
	if got := smarteta.FormatETARange(75.0, 130.0, true); got != "1m 15s - 2m 10s" {
		t.Fatalf("FormatETARange(75, 130) = %q", got)
	}
}

func BenchmarkUpdateAt(b *testing.B) {
	est := smarteta.MustNew(1e9, smarteta.WithStartTime(0.0))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 1; i <= b.N; i++ {
		est.UpdateAt(float64(i)*10.0, float64(i))
	}
}

func ExampleEstimator() {
	est := smarteta.MustNew(1000.0, smarteta.WithStartTime(0.0))
	est.UpdateAt(200.0, 20.0)
	fmt.Printf("%.0f%% | ETA: %s\n", est.Progress()*100.0, est.FormatEta())
	// Output:
	// 20% | ETA: 1m 20s
}
