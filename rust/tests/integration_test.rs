//! Self-contained unit & edge-case tests for crates.io packaging.

use smart_eta::{format_eta, format_speed, EtaSnapshot, SmartEta, SmartEtaError, SmartEtaOptions};
use std::time::{Duration, Instant};

#[test]
fn types_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SmartEta>();
    assert_send_sync::<SmartEtaOptions>();
    assert_send_sync::<EtaSnapshot>();
    assert_send_sync::<SmartEtaError>();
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
