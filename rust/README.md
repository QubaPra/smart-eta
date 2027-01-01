# smart-eta (Rust)

[![CI](https://img.shields.io/github/actions/workflow/status/QubaPra/smart-eta/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](https://github.com/QubaPra/smart-eta/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/smart-eta?logo=rust&logoColor=white&color=DEA584)](https://crates.io/crates/smart-eta)
[![docs.rs](https://img.shields.io/docsrs/smart-eta?logo=docsdotrs&logoColor=white)](https://docs.rs/smart-eta)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?logo=opensourceinitiative&logoColor=white)](https://github.com/QubaPra/smart-eta/blob/main/LICENSE)

Zero-dependency, empirically tuned ETA and speed estimator for Rust CLIs, downloaders, and progress bars (MSRV `1.70`, `O(1)` memory, `~117 ns/update`).

![Benchmark comparison](https://raw.githubusercontent.com/QubaPra/smart-eta/main/assets/benchmark.png)

## Install

```bash
cargo add smart-eta
```

## Quick start

```rust
use smart_eta::{SmartEta, SmartEtaOptions, MultiFactorEta, StageEta, StageEtaOptions};

let opts = SmartEtaOptions::new().with_smoothness(0.35);
let mut eta = SmartEta::with_options(5_000_000_000.0, opts);
eta.advance(50_000_000.0);
println!("{:.1}% | ETA: {} (range: {}) | {}", eta.progress() * 100.0, eta.format_eta(), eta.format_eta_range(), eta.format_speed("B"));

// Multi-factor (e.g. [bytes, files]) in O(K) time (2-Streak Student-t Log-EKF)
let mut mf = MultiFactorEta::new(&[total_bytes, total_files]).unwrap();
mf.advance(&[chunk_bytes, files_done]).unwrap();

// Multi-stage pipeline or ML epochs
let mut st = StageEta::new(&[20.0, 35.0, 15.0], StageEtaOptions::new().with_priors_are_seconds(true)).unwrap();
st.start_stage(0, download_bytes).unwrap();
st.update(bytes_done).unwrap();
```

## Benchmark results

Blind evaluation on 1,333 real-world traces across 8 global networks (3G, 4G, 5G, broadband, Starlink):

| Estimator | MdAPE (lower is better) | MALE (lower is better) |
| :--- | :---: | :---: |
| **SmartETA** | **23.8%** | **0.263** |
| Cumulative mean | 28.8% | 0.286 |
| 3s EMA (`tqdm`-style) | 34.8% | 0.407 |
| Instantaneous (`rem / speed`) | 51.0% | 0.661 |

## Options

- **`with_smoothness(0.0..=1.0)`**: Optional UI display damping applied to the predicted finish timestamp without adding steady-state lag (`0.0` default = lowest raw error).
- **`with_min_update_interval(secs)`**: Uses an `O(1)` countdown fast-path when called faster than this interval.
- **`with_start_time(secs)`**: Explicit monotonic timestamp for deterministic tests.

---

Also available with 1:1 numerical parity for Python, TypeScript/JS, C#/.NET/Unity, Go, C99/C++17, Java, and Kotlin at [github.com/QubaPra/smart-eta](https://github.com/QubaPra/smart-eta).
