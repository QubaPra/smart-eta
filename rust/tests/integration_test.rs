//! Self-contained unit & edge-case tests for crates.io packaging.

use smart_eta::{
    format_eta, format_eta_range, format_speed, EtaSnapshot, MultiFactorEta,
    MultiFactorEtaOptions, SmartEta, SmartEtaError, SmartEtaOptions, StageEta, StageEtaOptions,
};
use std::time::{Duration, Instant};

#[test]
fn types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SmartEta>();
    assert_send_sync::<SmartEtaOptions>();
    assert_send_sync::<EtaSnapshot>();
    assert_send_sync::<SmartEtaError>();
    assert_send_sync::<MultiFactorEta>();
    assert_send_sync::<MultiFactorEtaOptions>();
    assert_send_sync::<StageEta>();
    assert_send_sync::<StageEtaOptions>();
}

#[test]
fn rejects_invalid_options_and_try_reset_is_atomic() {
    assert_eq!(
        SmartEta::try_new(-1.0, SmartEtaOptions::new()).unwrap_err(),
        SmartEtaError::InvalidTotal
    );
    assert_eq!(
        SmartEta::try_new(f64::NAN, SmartEtaOptions::new()).unwrap_err(),
        SmartEtaError::InvalidTotal
    );
    assert_eq!(
        SmartEta::try_new(100.0, SmartEtaOptions::new().with_smoothness(f64::NAN)).unwrap_err(),
        SmartEtaError::InvalidSmoothness
    );
    assert_eq!(
        SmartEta::try_new(100.0, SmartEtaOptions::new().with_min_update_interval(-0.1)).unwrap_err(),
        SmartEtaError::InvalidMinUpdateInterval
    );
    assert_eq!(
        SmartEta::try_new(100.0, SmartEtaOptions::new().with_start_time(f64::INFINITY)).unwrap_err(),
        SmartEtaError::InvalidStartTime
    );

    // Atomic try_reset: failing reset must leave existing state untouched
    let mut eta = SmartEta::try_new(1000.0, SmartEtaOptions::new().with_start_time(0.0)).unwrap();
    let e1 = eta.update_at(200.0, 2.0).unwrap();
    assert_eq!(
        eta.try_reset(Some(500.0), Some(f64::NAN)).unwrap_err(),
        SmartEtaError::InvalidStartTime
    );
    assert_eq!(eta.total(), 1000.0);
    assert_eq!(eta.completed(), 200.0);
    assert_eq!(eta.eta_seconds(), Some(e1));

    // Valid reset reuses total and preserves smoothness & min_update_interval
    let mut eta2 = SmartEta::try_new(
        1000.0,
        SmartEtaOptions::new().with_smoothness(0.4).with_min_update_interval(0.2),
    )
    .unwrap();
    eta2.update_at(500.0, 5.0);
    eta2.reset();
    assert_eq!(eta2.total(), 1000.0);
    assert_eq!(eta2.completed(), 0.0);
    assert_eq!(eta2.smoothness(), 0.4);
    assert_eq!(eta2.min_update_interval(), 0.2);
    assert_eq!(eta2.eta_seconds(), None);
}

#[test]
fn handles_zero_total_overshoot_and_wall_clock() {
    let mut z = SmartEta::new(0.0);
    assert_eq!(z.progress(), 1.0);
    assert!(z.is_finished());
    assert_eq!(z.update_at(0.0, 1.0), Some(0.0));
    assert_eq!(z.format_eta(), "0s");

    let mut w = SmartEta::new(100.0);
    let _ = w.update(10.0);
    let _ = w.advance(15.0);
    assert_eq!(w.completed(), 25.0);
    assert_eq!(w.update(150.0), Some(0.0));
    assert!(w.is_finished());
    assert_eq!(w.remaining(), 0.0);
}

#[test]
fn handles_nan_inf_backward_timestamps_and_sleep_resume() {
    let mut eta = SmartEta::try_new(1000.0, SmartEtaOptions::new().with_start_time(0.0)).unwrap();
    let e1 = eta.update_at(100.0, 1.0).unwrap();
    assert!(e1.is_finite());

    assert_eq!(eta.update_at(f64::NAN, 2.0), Some(e1));
    assert_eq!(eta.update_at(200.0, f64::INFINITY), Some(e1));
    assert_eq!(eta.advance_at(f64::NAN, 2.0), Some(e1));
    assert_eq!(eta.update_at(150.0, 0.5), Some(e1));
    assert_eq!(eta.update_at(150.0, 1.0), Some(e1));

    let wake = eta.update_at(250.0, 3601.0).unwrap();
    assert!(wake.is_finite() && wake > 0.0);
    assert_ne!(eta.format_eta(), "--:--");
}

#[test]
fn min_update_interval_maintains_state_consistency() {
    let mut eta = SmartEta::try_new(
        1000.0,
        SmartEtaOptions::new()
            .with_start_time(0.0)
            .with_min_update_interval(1.0),
    )
    .unwrap();

    let e1 = eta.update_at(100.0, 1.0).unwrap();
    let f1 = eta.advance_at(20.0, 1.3).unwrap();
    assert_eq!(Some(f1), eta.eta_seconds());
    assert_eq!(Some(f1), eta.snapshot().eta_seconds);
    assert!((eta.elapsed_seconds() - 1.3).abs() < 1e-9);
    assert_eq!(eta.completed(), 120.0);

    let f2 = eta.advance_at(30.0, 1.6).unwrap();
    assert_eq!(Some(f2), eta.eta_seconds());
    assert!(f2 < f1 && f1 < e1);
    assert_eq!(eta.completed(), 150.0);

    eta.update_at(110.0, 1.8);
    assert_eq!(eta.completed(), 150.0);

    let prev = eta.eta_seconds();
    assert_eq!(eta.update_at(160.0, 1.5), prev);

    let e_full = eta.update_at(200.0, 2.0).unwrap();
    assert_eq!(Some(e_full), eta.eta_seconds());
}

#[test]
fn smoothness_avoids_steady_lag_and_negative_debt() {
    let mut steady = SmartEta::try_new(
        1000.0,
        SmartEtaOptions::new().with_start_time(0.0).with_smoothness(0.6),
    )
    .unwrap();
    for t in 1..50 {
        let p = steady.update_at(10.0 * t as f64, t as f64).unwrap();
        assert!((p - (100.0 - t as f64)).abs() < 1.0);
    }

    let mut slow = SmartEta::try_new(
        100.0,
        SmartEtaOptions::new().with_start_time(0.0).with_smoothness(1.0),
    )
    .unwrap();
    for t in 1..10 {
        slow.update_at((t * 10) as f64, t as f64);
    }
    for t in 10..30 {
        let p = slow.update_at(95.0, t as f64).unwrap();
        assert!(p >= 0.0);
    }
    assert!(slow.is_stalled());
    assert!(slow.eta_seconds().unwrap() > 0.0);
}

#[test]
fn formatting_boundaries_negative_zero_and_display() {
    assert_eq!(format_eta(None), "--:--");
    assert_eq!(format_eta(Some(f64::INFINITY)), "--:--");
    assert_eq!(format_eta(Some(f64::NAN)), "--:--");
    assert_eq!(format_eta(Some(f64::MAX)), "--:--");
    assert_eq!(format_eta(Some(u64::MAX as f64)), "--:--");
    assert_eq!(format_eta(Some(-5.0)), "0s");
    assert_eq!(format_eta(Some(44.5)), "45s");
    assert_eq!(format_eta(Some(59.5)), "1m 00s");
    assert_eq!(format_eta(Some(3599.9)), "1h 00m");
    assert_eq!(format_eta(Some(86399.9)), "1d 00h");
    assert_eq!(format_eta(Some(90000.0)), "1d 01h");

    assert_eq!(format_eta_range(None, Some(10.0)), "--:--");
    assert_eq!(format_eta_range(Some(10.0), None), "--:--");
    assert_eq!(format_eta_range(Some(f64::NAN), Some(10.0)), "--:--");
    assert_eq!(format_eta_range(Some(10.0), Some(f64::INFINITY)), "--:--");
    assert_eq!(format_eta_range(Some(0.0), Some(0.0)), "0s");
    assert_eq!(format_eta_range(Some(10.1), Some(10.4)), "10s");
    assert_eq!(format_eta_range(Some(30.8), Some(204.7)), "31s - 3m 25s");

    assert_eq!(format_speed(None, "B"), "-- B/s");
    assert_eq!(format_speed(Some(-0.0), "B"), "0.0 B/s");
    assert_eq!(format_speed(Some(2.5 * 1024_f64.powi(4)), "B"), "2.5 TB/s");
    assert_eq!(format_speed(Some(12.34), "items"), "12.3 items/s");

    let mut eta = SmartEta::try_new(100.0, SmartEtaOptions::new().with_start_time(0.0)).unwrap();
    eta.update_at(50.0, 1.0);
    assert!(eta.eta_duration().unwrap() > Duration::from_millis(500));
    assert!(eta.to_string().contains("SmartEta("));
}

#[test]
fn perf_sanity_nanoseconds_per_update() {
    let mut eta = SmartEta::try_new(1_000_000.0, SmartEtaOptions::new().with_start_time(0.0)).unwrap();
    let t0 = Instant::now();
    let n = 10_000usize;
    for i in 1..=n {
        let _ = eta.update_at((i * 50) as f64, i as f64);
    }
    let ns_per_op = t0.elapsed().as_nanos() as f64 / n as f64;
    println!("Rust SmartEta: {ns_per_op:.1} ns/update");
    assert!(ns_per_op < 50_000.0);
}

#[test]
fn multifactor_lifecycle_validation_pause_and_totals() {
    // Validation errors
    assert_eq!(
        MultiFactorEta::new(&[]).unwrap_err(),
        SmartEtaError::EmptyDimensions
    );
    assert_eq!(
        MultiFactorEta::new(&[100.0, 0.0]).unwrap_err(),
        SmartEtaError::InvalidTotal
    );
    assert_eq!(
        MultiFactorEta::try_new(&[100.0], MultiFactorEtaOptions::new().with_smoothness(1.5))
            .unwrap_err(),
        SmartEtaError::InvalidSmoothness
    );
    assert_eq!(
        MultiFactorEta::try_new(
            &[100.0, 200.0],
            MultiFactorEtaOptions::new().with_initial([10.0])
        )
        .unwrap_err(),
        SmartEtaError::DimensionMismatch
    );

    let mut mf = MultiFactorEta::try_new(
        &[1000.0, 500.0],
        MultiFactorEtaOptions::new().with_start_time(0.0),
    )
    .unwrap();
    assert_eq!(mf.dimensions(), 2);
    assert!(!mf.is_done());
    assert!(!mf.is_paused());
    assert!(!mf.is_stalled());
    assert_eq!(mf.eta_seconds(), None);
    assert_eq!(mf.predict_at(1.0), None);
    assert_eq!(mf.format_eta(), "--:--");

    // Advance and pause/resume
    let e1 = mf.advance_at(&[100.0, 50.0], 2.0).unwrap().unwrap();
    assert!(e1 > 0.0);
    assert_eq!(mf.weights().len(), 2);
    assert!((mf.progress() - 0.1).abs() < 1e-9);

    let p1 = mf.predict_at(3.0).unwrap();
    assert!((p1 - (e1 - 1.0)).abs() < 1e-9);

    mf.pause_at(3.0).unwrap();
    assert!(mf.is_paused());
    assert_eq!(mf.predict_at(10.0), Some(p1));
    mf.resume_at(13.0).unwrap();
    assert!(!mf.is_paused());

    // After 10s pause, timestamp 15.0 corresponds to effective time 5.0 (dt = 3.0 from t=2.0)
    let e2 = mf.update_at(&[200.0, 100.0], 15.0).unwrap().unwrap();
    assert!(e2.is_finite() && e2 > 0.0);

    // Dynamic set_totals and stall detection
    mf.set_totals(&[2000.0, 1000.0]).unwrap();
    assert_eq!(mf.totals(), &[2000.0, 1000.0]);
    let _ = mf.update_at(&[200.0, 100.0], 18.0).unwrap();
    assert!(mf.is_stalled());

    // Reset atomicity
    assert_eq!(
        mf.reset(Some(&[100.0]), Some(&[1.0, 2.0]), Some(0.0)).unwrap_err(),
        SmartEtaError::DimensionMismatch
    );
    assert_eq!(mf.dimensions(), 2);

    // Finish
    let done = mf.update_at(&[2000.0, 1000.0], 20.0).unwrap();
    assert_eq!(done, Some(0.0));
    assert!(mf.is_done());
    assert_eq!(mf.predict_at(25.0), Some(0.0));
    assert!(mf.to_string().contains("MultiFactorEta("));
}

#[test]
fn stage_eta_lifecycle_validation_pause_and_dynamic_total() {
    assert_eq!(StageEta::new(&[]).unwrap_err(), SmartEtaError::EmptyDimensions);
    assert_eq!(
        StageEta::new(&[10.0, -5.0]).unwrap_err(),
        SmartEtaError::InvalidPrior
    );
    assert_eq!(
        StageEta::try_new(&[10.0], StageEtaOptions::new().with_smoothness(-0.1)).unwrap_err(),
        SmartEtaError::InvalidSmoothness
    );

    let mut st = StageEta::try_new(
        &[10.0, 20.0],
        StageEtaOptions::new().with_priors_are_seconds(true),
    )
    .unwrap();
    assert_eq!(st.stage_count(), 2);
    assert_eq!(st.stage_index(), None);
    assert!(!st.is_done());
    assert_eq!(st.update_at(10.0, 1.0).unwrap_err(), SmartEtaError::NoActiveStage);
    assert_eq!(
        st.start_stage_at(2, 100.0, 0.0).unwrap_err(),
        SmartEtaError::InvalidStageIndex
    );

    st.start_stage_at(0, 100.0, 0.0).unwrap();
    assert_eq!(st.stage_index(), Some(0));
    let e1 = st.update_at(50.0, 5.0).unwrap().unwrap();
    assert!(e1 > 0.0);
    assert!(st.stage_eta_seconds().unwrap() > 0.0);
    assert!(st.predict_at(6.0).unwrap() < e1);

    // Pause / resume should not inflate stage duration
    st.pause_at(5.0).unwrap();
    assert!(st.is_paused());
    st.resume_at(15.0).unwrap();
    assert!(!st.is_paused());

    // Advance and dynamically resize stage total
    let _ = st.advance_at(25.0, 17.5).unwrap();
    st.set_stage_total(150.0).unwrap();
    let _ = st.update_at(150.0, 20.0).unwrap();

    // Starting stage 1 auto-finishes stage 0 with effective duration 10.0 (20.0 - 10.0 paused)
    st.start_stage_at(1, 100.0, 20.0).unwrap();
    assert_eq!(st.stage_index(), Some(1));
    assert!((st.stage_durations()[0].unwrap() - 10.0).abs() < 1e-9);
    assert_eq!(st.stage_durations()[1], None);

    let _ = st.update_at(100.0, 40.0).unwrap();
    st.finish_stage_at(40.0).unwrap();
    assert!(st.is_done());
    assert_eq!(st.eta_seconds(), Some(0.0));
    assert_eq!(st.predict_at(45.0), Some(0.0));
    assert_eq!(st.progress(), 1.0);
    assert!((st.stage_durations()[1].unwrap() - 20.0).abs() < 1e-9);
    assert!(st.to_string().contains("StageEta("));
}

#[test]
fn uncertainty_bounds_lifecycle_stall_pause_and_set_total() {
    let mut eta = SmartEta::try_new(1000.0, SmartEtaOptions::new().with_start_time(0.0)).unwrap();
    assert_eq!(eta.eta_p10(), None);
    assert_eq!(eta.eta_p90(), None);
    assert_eq!(eta.eta_bounds(), None);
    assert_eq!(eta.format_eta_range(), "--:--");

    let e1 = eta.update_at(100.0, 10.0).unwrap();
    let (p10, p90) = eta.eta_bounds().unwrap();
    assert!(p10 > 0.0 && p10 < e1 && e1 < p90);
    assert_eq!(eta.eta_p10(), Some(p10));
    assert_eq!(eta.eta_p90(), Some(p90));
    let snap = eta.snapshot();
    assert_eq!(snap.eta_p10, Some(p10));
    assert_eq!(snap.eta_p90, Some(p90));
    assert!(eta.format_eta_range().contains(" - "));

    // Dynamic set_total updates bounds
    let e_resized = eta.set_total(2000.0).unwrap().unwrap();
    let (rp10, rp90) = eta.eta_bounds().unwrap();
    assert!(rp10 > 0.0 && rp10 < e_resized && e_resized < rp90);

    // Pause and resume shifts ACI slots cleanly
    eta.pause_at(12.0);
    eta.resume_at(22.0);
    let _ = eta.update_at(200.0, 30.0).unwrap();
    assert!(eta.eta_bounds().is_some());

    // Stall uses Lomax quantiles
    let _ = eta.update_at(200.0, 35.0).unwrap();
    assert!(eta.is_stalled());
    let (sp10, sp90) = eta.eta_bounds().unwrap();
    assert!(sp10 > 0.0 && sp90 > sp10);

    // Finish collapses bounds to 0s
    let _ = eta.update_at(2000.0, 60.0).unwrap();
    assert_eq!(eta.eta_bounds(), Some((0.0, 0.0)));
    assert_eq!(eta.format_eta_range(), "0s");

    // Reset clears bounds
    eta.reset();
    assert_eq!(eta.eta_bounds(), None);
    assert_eq!(eta.format_eta_range(), "--:--");
}

#[test]
fn multifactor_student_t_outlier_suppression_and_stage_drift() {
    // Student-t suppresses single-tick stall/spike without blowing up alpha
    let mut mf = MultiFactorEta::try_new(
        &[1000.0, 1000.0],
        MultiFactorEtaOptions::new().with_start_time(0.0),
    )
    .unwrap();
    for step in 1..=10 {
        let t = step as f64;
        let _ = mf.update_at(&[t * 10.0, t * 10.0], t).unwrap();
    }
    let before = mf.eta_seconds().unwrap();
    // Single 10x slower outlier tick
    let after_outlier = mf.update_at(&[110.0, 110.0], 20.0).unwrap().unwrap();
    assert!(after_outlier < before * 2.5);

    // StageEta relative weights with thermal throttling drift across 6 epochs
    let mut st = StageEta::new(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).unwrap();
    let durs = [10.0, 11.0, 12.1, 13.3];
    let mut t = 0.0;
    for (idx, &d) in durs.iter().enumerate() {
        st.start_stage_at(idx, 100.0, t).unwrap();
        let _ = st.update_at(50.0, t + d * 0.5).unwrap();
        let _ = st.update_at(100.0, t + d).unwrap();
        t += d;
    }
    st.start_stage_at(4, 100.0, t).unwrap();
    let est = st.update_at(50.0, t + 7.3).unwrap().unwrap();
    assert!(est.is_finite() && est > 15.0);
}
