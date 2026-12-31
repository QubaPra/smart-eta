//! Cross-language 1:1 parity test against `../spec/test_vectors.json` (excluded from crates.io tarball).

use smart_eta::{SmartEta, SmartEtaOptions};
use std::fs;
use std::path::PathBuf;

#[derive(Debug)]
enum JsonVal {
    Null,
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
        }
    }
}
