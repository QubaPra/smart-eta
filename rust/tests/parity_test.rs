//! Cross-language 1:1 parity test against `../spec/test_vectors.json` (excluded from crates.io tarball).

use smart_eta::{
    format_eta_range, MultiFactorEta, MultiFactorEtaOptions, SmartEta, SmartEtaOptions, StageEta,
    StageEtaOptions,
};
use std::fs;
use std::path::PathBuf;

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a),
            _ => None,
        }
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn parse_str(&mut self) -> String {
        assert_eq!(self.b[self.i], b'"');
        self.i += 1;
        let start = self.i;
        while self.b[self.i] != b'"' {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).unwrap().to_string();
        self.i += 1;
        s
    }
    fn parse_val(&mut self) -> JsonVal {
        self.skip_ws();
        match self.b[self.i] {
            b'"' => JsonVal::Str(self.parse_str()),
            b'n' => {
                self.i += 4;
                JsonVal::Null
            }
            b't' => {
                self.i += 4;
                JsonVal::Bool(true)
            }
            b'f' => {
                self.i += 5;
                JsonVal::Bool(false)
            }
            b'[' => {
                self.i += 1;
                let mut arr = Vec::new();
                loop {
                    self.skip_ws();
                    if self.b[self.i] == b']' {
                        self.i += 1;
                        break;
                    }
                    arr.push(self.parse_val());
                    self.skip_ws();
                    if self.b[self.i] == b',' {
                        self.i += 1;
                    }
                }
                JsonVal::Arr(arr)
            }
            b'{' => {
                self.i += 1;
                let mut pairs = Vec::new();
                loop {
                    self.skip_ws();
                    if self.b[self.i] == b'}' {
                        self.i += 1;
                        break;
                    }
                    let k = self.parse_str();
                    self.skip_ws();
                    assert_eq!(self.b[self.i], b':');
                    self.i += 1;
                    let v = self.parse_val();
                    pairs.push((k, v));
                    self.skip_ws();
                    if self.b[self.i] == b',' {
                        self.i += 1;
                    }
                }
                JsonVal::Obj(pairs)
            }
            _ => {
                let start = self.i;
                while self.i < self.b.len()
                    && (self.b[self.i].is_ascii_digit()
                        || matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E'))
                {
                    self.i += 1;
                }
                let s = std::str::from_utf8(&self.b[start..self.i]).unwrap();
                JsonVal::Num(s.parse::<f64>().unwrap())
            }
        }
    }
}

#[test]
fn exact_1_to_1_parity_with_python_and_ts_vectors() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("..");
    path.push("spec");
    path.push("test_vectors.json");
    let raw = fs::read_to_string(&path).expect("spec/test_vectors.json must exist");
    let mut p = Parser {
        b: raw.as_bytes(),
        i: 0,
    };
    let root = p.parse_val();
    let cases = root.get("cases").unwrap().as_arr().unwrap();
    assert!(cases.len() >= 5);

    for c in cases {
        let name = c.get("name").unwrap().as_str().unwrap();
        let total = c.get("total").unwrap().as_f64().unwrap();
        let start_time = c.get("start_time").unwrap().as_f64().unwrap();
        let smoothness = c.get("smoothness").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let min_update_interval = c
            .get("min_update_interval")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);

        let mut eta = SmartEta::try_new(
            total,
            SmartEtaOptions::new()
                .with_start_time(start_time)
                .with_smoothness(smoothness)
                .with_min_update_interval(min_update_interval),
        )
        .unwrap();

        for step in c.get("steps").unwrap().as_arr().unwrap() {
            let completed = step.get("completed").unwrap().as_f64().unwrap();
            let ts = step.get("timestamp").unwrap().as_f64().unwrap();
            let expected_fmt = step.get("expected_formatted").unwrap().as_str().unwrap();
            let out = eta.update_at(completed, ts);

            match step.get("expected_eta").unwrap() {
                JsonVal::Null => assert!(out.is_none(), "{name} @ t={ts}"),
                JsonVal::Num(exp) => {
                    let got = out.unwrap_or_else(|| panic!("{name} @ t={ts} returned None"));
                    let diff = (got - exp).abs();
                    let tol = (exp.abs() * 1e-6).max(1e-6);
                    assert!(diff <= tol, "{name} @ t={ts}: got {got}, expected {exp}");
                }
                _ => panic!("unexpected expected_eta type"),
            }
            assert_eq!(eta.format_eta(), expected_fmt, "{name} format @ t={ts}");

            let p10 = eta.eta_p10();
            let p90 = eta.eta_p90();
            let snap = eta.snapshot();
            assert_eq!(snap.eta_p10, p10, "{name} snapshot p10 @ t={ts}");
            assert_eq!(snap.eta_p90, p90, "{name} snapshot p90 @ t={ts}");

            match step.get("expected_p10").unwrap() {
                JsonVal::Null => assert!(p10.is_none(), "{name} p10 @ t={ts}"),
                JsonVal::Num(exp) => {
                    let got = p10.unwrap_or_else(|| panic!("{name} p10 @ t={ts} returned None"));
                    let diff = (got - exp).abs();
                    let tol = (exp.abs() * 1e-6).max(1e-6);
                    assert!(diff <= tol, "{name} p10 @ t={ts}: got {got}, expected {exp}");
                }
                _ => panic!("unexpected expected_p10 type"),
            }

            match step.get("expected_p90").unwrap() {
                JsonVal::Null => assert!(p90.is_none(), "{name} p90 @ t={ts}"),
                JsonVal::Num(exp) => {
                    let got = p90.unwrap_or_else(|| panic!("{name} p90 @ t={ts} returned None"));
                    let diff = (got - exp).abs();
                    let tol = (exp.abs() * 1e-6).max(1e-6);
                    assert!(diff <= tol, "{name} p90 @ t={ts}: got {got}, expected {exp}");
                }
                _ => panic!("unexpected expected_p90 type"),
            }

            let expected_bounds = match (p10, p90) {
                (Some(lo), Some(hi)) => Some((lo, hi)),
                _ => None,
            };
            assert_eq!(eta.eta_bounds(), expected_bounds, "{name} bounds @ t={ts}");

            let expected_range = step.get("expected_range").unwrap().as_str().unwrap();
            assert_eq!(
                eta.format_eta_range(),
                expected_range,
                "{name} range @ t={ts}"
            );
            assert_eq!(
                format_eta_range(p10, p90),
                expected_range,
                "{name} standalone range @ t={ts}"
            );
        }
    }
}

fn load_vectors() -> JsonVal {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("..");
    path.push("spec");
    path.push("test_vectors.json");
    let raw = fs::read_to_string(&path).expect("spec/test_vectors.json must exist");
    let mut p = Parser {
        b: raw.as_bytes(),
        i: 0,
    };
    p.parse_val()
}

#[test]
fn exact_1_to_1_parity_multifactor_vectors() {
    let root = load_vectors();
    let cases = root.get("multifactor_cases").unwrap().as_arr().unwrap();
    assert!(cases.len() >= 3);

    for c in cases {
        let name = c.get("name").unwrap().as_str().unwrap();
        let totals: Vec<f64> = c
            .get("totals")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let smoothness = c.get("smoothness").and_then(JsonVal::as_f64).unwrap_or(0.0);
        let start_time = c.get("start_time").and_then(JsonVal::as_f64).unwrap_or(0.0);

        let mut eta = MultiFactorEta::try_new(
            &totals,
            MultiFactorEtaOptions::new()
                .with_smoothness(smoothness)
                .with_start_time(start_time),
        )
        .unwrap();

        for step in c.get("steps").unwrap().as_arr().unwrap() {
            let completed: Vec<f64> = step
                .get("completed")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let ts = step.get("timestamp").unwrap().as_f64().unwrap();
            let expected_fmt = step.get("expected_formatted").unwrap().as_str().unwrap();
            let out = eta.update_at(&completed, ts).unwrap();

            match step.get("expected_eta").unwrap() {
                JsonVal::Null => assert!(out.is_none(), "{name} @ t={ts}"),
                JsonVal::Num(exp) => {
                    let got = out.unwrap_or_else(|| panic!("{name} @ t={ts} returned None"));
                    let diff = (got - exp).abs();
                    let tol = (exp.abs() * 1e-6).max(1e-6);
                    assert!(diff <= tol, "{name} @ t={ts}: got {got}, expected {exp}");
                }
                _ => panic!("unexpected expected_eta type"),
            }
            assert_eq!(eta.format_eta(), expected_fmt, "{name} format @ t={ts}");
        }
    }
}

#[test]
fn exact_1_to_1_parity_stage_vectors() {
    let root = load_vectors();
    let cases = root.get("stage_cases").unwrap().as_arr().unwrap();
    assert!(cases.len() >= 3);

    for c in cases {
        let name = c.get("name").unwrap().as_str().unwrap();
        let priors: Vec<f64> = c
            .get("priors")
            .unwrap()
            .as_arr()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let priors_are_seconds = c
            .get("priors_are_seconds")
            .and_then(JsonVal::as_bool)
            .unwrap_or(false);
        let smoothness = c.get("smoothness").and_then(JsonVal::as_f64).unwrap_or(0.0);

        let mut eta = StageEta::try_new(
            &priors,
            StageEtaOptions::new()
                .with_priors_are_seconds(priors_are_seconds)
                .with_smoothness(smoothness),
        )
        .unwrap();

        for step in c.get("steps").unwrap().as_arr().unwrap() {
            let action = step.get("action").unwrap().as_str().unwrap();
            let ts = step.get("timestamp").unwrap().as_f64().unwrap();
            match action {
                "start" => {
                    let idx = step.get("index").unwrap().as_f64().unwrap() as usize;
                    let total = step.get("total").unwrap().as_f64().unwrap();
                    eta.start_stage_at(idx, total, ts).unwrap();
                }
                "update" => {
                    let completed = step.get("completed").unwrap().as_f64().unwrap();
                    let out = eta.update_at(completed, ts).unwrap();
                    let expected_fmt = step.get("expected_formatted").unwrap().as_str().unwrap();
                    match step.get("expected_eta").unwrap() {
                        JsonVal::Null => assert!(out.is_none(), "{name} @ t={ts}"),
                        JsonVal::Num(exp) => {
                            let got =
                                out.unwrap_or_else(|| panic!("{name} @ t={ts} returned None"));
                            let diff = (got - exp).abs();
                            let tol = (exp.abs() * 1e-6).max(1e-6);
                            assert!(diff <= tol, "{name} @ t={ts}: got {got}, expected {exp}");
                        }
                        _ => panic!("unexpected expected_eta type"),
                    }
                    assert_eq!(eta.format_eta(), expected_fmt, "{name} format @ t={ts}");
                }
                "finish" => {
                    eta.finish_stage_at(ts).unwrap();
                    if let Some(exp_val) = step.get("expected_eta") {
                        let out = eta.eta_seconds();
                        match exp_val {
                            JsonVal::Null => assert!(out.is_none(), "{name} finish @ t={ts}"),
                            JsonVal::Num(exp) => {
                                let got = out.unwrap_or_else(|| {
                                    panic!("{name} finish @ t={ts} returned None")
                                });
                                let diff = (got - exp).abs();
                                let tol = (exp.abs() * 1e-6).max(1e-6);
                                assert!(
                                    diff <= tol,
                                    "{name} finish @ t={ts}: got {got}, expected {exp}"
                                );
                            }
                            _ => panic!("unexpected expected_eta type"),
                        }
                    }
                    if let Some(expected_fmt) =
                        step.get("expected_formatted").and_then(JsonVal::as_str)
                    {
                        assert_eq!(
                            eta.format_eta(),
                            expected_fmt,
                            "{name} finish format @ t={ts}"
                        );
                    }
                }
                other => panic!("unexpected stage action: {other}"),
            }
        }
    }
}
