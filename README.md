# smart-eta

[![CI](https://img.shields.io/github/actions/workflow/status/QubaPra/smart-eta/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](https://github.com/QubaPra/smart-eta/actions/workflows/ci.yml)
[![OpenSSF Scorecard](https://img.shields.io/ossf-scorecard/github.com/QubaPra/smart-eta?label=OpenSSF%20Scorecard&logo=openssf&logoColor=white)](https://github.com/QubaPra/smart-eta/actions/workflows/scorecard.yml)
[![PyPI](https://img.shields.io/pypi/v/smart-eta?logo=pypi&logoColor=white&color=3776AB)](https://pypi.org/project/smart-eta/)
[![npm](https://img.shields.io/npm/v/@qubapra/smart-eta?logo=npm&logoColor=white&color=CB3837)](https://www.npmjs.com/package/@qubapra/smart-eta)
[![crates.io](https://img.shields.io/crates/v/smart-eta?logo=rust&logoColor=white&color=DEA584)](https://crates.io/crates/smart-eta)
[![NuGet](https://img.shields.io/nuget/v/SmartEta?logo=nuget&logoColor=white&color=004880)](https://www.nuget.org/packages/SmartEta)
[![Go](https://img.shields.io/badge/go-v1.3.0-00ADD8?logo=go&logoColor=white)](https://pkg.go.dev/github.com/QubaPra/smart-eta/go)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?logo=opensourceinitiative&logoColor=white)](https://github.com/QubaPra/smart-eta/blob/main/LICENSE)

Zero-dependency, empirically tuned ETA estimator for downloads, file transfers, builds, and progress bars.

Most progress bars estimate remaining time with `remaining / current_speed` or a single fixed-window EMA (like `tqdm`'s 3-second smoothing). On real connections, those formulas jump wildly during TCP slow-start, explode to hours during brief 5-second stalls, and lag behind when bandwidth permanently drops.

`smart-eta` replaces that formula with a small, constant-memory (`O(1)`) state machine tuned and blind-tested on thousands of real-world network traces. Every language port is mathematically identical (verified to `1e-6` against [`spec/test_vectors.json`](https://github.com/QubaPra/smart-eta/blob/main/spec/test_vectors.json)), runs in ~100 to 400 ns per update in compiled languages (~4.5 us in Python), and has zero runtime dependencies.

![Benchmark comparison](https://raw.githubusercontent.com/QubaPra/smart-eta/main/assets/benchmark.png)

## Benchmark results

Blind evaluation on 1,333 held-out real-world network traces across 8 global datasets (3G, 4G, 5G, broadband, and Starlink), plus zero-shot tests on unseen Starlink traces (576 traces) and local disk/compression/compute workloads (109 traces):

| Estimator | Blind 8-Network MdAPE | Blind 8-Network MALE | Unseen Starlink MALE | Local Disk / Zip MdAPE |
| :--- | :---: | :---: | :---: | :---: |
| **SmartETA** | **23.8%** | **0.263** | **0.140** | **29.8%** |
| Cumulative mean (`elapsed * rem / done`) | 28.8% | 0.286 | 0.175 | 31.4% |
| `tqdm` EMA (3s window) | 34.8% | 0.407 | 0.266 | 38.2% |
| Instantaneous (`rem / v_inst`) | 51.0% | 0.661 | 0.491 | 52.7% |

*Lower is better. MdAPE = Median Absolute Percentage Error; MALE = Mean Absolute Log Error (`|log((eta+1)/(true+1))|`).*

Additional zero-shot validation on 6 unseen domains (no retraining): **Solis Wi-Fi 4/5/6** (8.65% vs 8.99% `tqdm` / 10.99% cum), **ABRBench 350 km/h High-Speed Rail + Lab + Lumos 4G** (28.99% vs 32.01% cum / 34.68% `tqdm`), **BT Sport UK Live CDN** (18.91% vs 20.33% cum), **HPC SDumont Lustre Storage I/O** (MALE 1.117 vs 1.655 cum), **Mahimahi US LTE** at both `1s` and `10 Hz` (29.0% / 28.2%), and 4 real physical/virtual devices (Android Termux, Google Colab, VirtualBox, PC NVMe).

## Three estimators + calibrated uncertainty bounds (v1.3+)

1. **`SmartETA` (1D transfers & progress bars)**: Constant-memory `O(1)` estimator for downloads, chunked uploads, streaming, and builds. Supports `initial`, `pause()`/`resume()`, `set_total()`, `predict()`, `from smart_eta.tqdm import smart_tqdm`, and **calibrated `O(1)` uncertainty bounds (`eta_p10`, `eta_p90`, `eta_bounds()`, `format_eta_range()`)** achieving **89.2% blind empirical coverage** (target 90%) across 8 unseen network and hardware suites.
2. **`MultiFactorETA` (N-dimensional transfers)**: `O(K)` matrix-free **2-Streak Student-t Log-Space EKF** for file copies (`[bytes, files]`), multi-class compression (`[text, binary, media]`), or DB migrations (`[rows, blobs]`). Cuts error **4.0x** vs 1D `SmartETA` on 4 real devices (31.1% vs 123.9% MdAPE) and **5.3x** on 250 multi-factor stress traces (12.4% vs 65.4% MdAPE).
3. **`StageETA` (multi-stage pipelines & ML epochs)**: Runs `SmartETA` inside the active stage with **Pure James-Stein SNR Empirical Bayes + Fenton-Wilkinson** sum correction (16.0% MdAPE on 300 real GitHub Actions CI/CD workflow pairs) and JIT-warmup + thermal-drift tracking for ML epochs.

## Install

- **Python:** `pip install smart-eta`
- **TypeScript / JS:** `npm install @qubapra/smart-eta`
- **Rust:** `cargo add smart-eta`
- **C# (.NET / Unity / Godot):** `dotnet add package SmartEta`
- **Go:** `go get github.com/QubaPra/smart-eta/go`
- **C99 / C++17 / Java / Kotlin:** Download single-file assets from [GitHub Releases](https://github.com/QubaPra/smart-eta/releases/latest)

## Drop-in with existing progress bars (Python)

You do not need to replace `tqdm` or `rich`. Feed your progress into `SmartETA` and display its formatted ETA in 2 lines:

### With `tqdm`

```python
from tqdm import tqdm
from smart_eta import SmartETA

total_bytes = 500_000_000
eta = SmartETA(total=total_bytes)

with tqdm(total=total_bytes, unit="B", unit_scale=True, bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{postfix}]") as bar:
    for chunk in stream:
        eta.advance(len(chunk))
        bar.set_postfix_str(f"{eta.format_eta()}, {eta.format_speed()}", refresh=False)
        bar.update(len(chunk))
```

### With `rich`

```python
from rich.progress import Progress, TextColumn, BarColumn, DownloadColumn
from smart_eta import SmartETA

eta = SmartETA(total=total_bytes, smoothness=0.35)

with Progress(TextColumn("{task.description}"), BarColumn(), DownloadColumn(), TextColumn("ETA {task.fields[eta]}")) as progress:
    task = progress.add_task("Downloading", total=total_bytes, eta="--:--")
    for chunk in stream:
        eta.advance(len(chunk))
        progress.update(task, advance=len(chunk), eta=eta.format_eta())
```

## Language ports (1:1 numerical parity)

All ports share the exact same 19 tuned constants, edge-case handling (NaN/Inf, backward clocks, stalls, `-0.0`), and locale-independent formatting (`1m 39s`, `42.5 MB/s`):

| Language | Directory | Notes |
| :--- | :--- | :--- |
| **Python** (`>=3.8`) | [`python/`](https://github.com/QubaPra/smart-eta/tree/main/python) | Zero deps, `__slots__`, `py.typed`, ~4.5 us/update |
| **TypeScript / JS** | [`ts/`](https://github.com/QubaPra/smart-eta/tree/main/ts) | Zero deps, dual ESM + CJS build, browser & Node |
| **Rust** (MSRV 1.70) | [`rust/`](https://github.com/QubaPra/smart-eta/tree/main/rust) | Zero deps, `clippy`-clean, ~117 ns/update |
| **C#** (`netstandard2.0`) | [`csharp/`](https://github.com/QubaPra/smart-eta/tree/main/csharp) | Zero deps, Unity 2021+ / Godot / .NET 6-11, ~266 ns/update |
| **Go** (`go 1.21+`) | [`go/`](https://github.com/QubaPra/smart-eta/tree/main/go) | Zero deps, `0 B/op`, `0 allocs/op`, ~346 ns/update |
| **C99 & C++17** | [`c/`](https://github.com/QubaPra/smart-eta/tree/main/c) | Single header (`smart_eta.h`), `-fno-exceptions` / Unreal safe |
| **Java** (`8+`) | [`java/`](https://github.com/QubaPra/smart-eta/tree/main/java) | Zero deps, Android API 21+ (no desugaring), ~266 ns/update |
| **Kotlin** (KMP) | [`kotlin/`](https://github.com/QubaPra/smart-eta/tree/main/kotlin) | Pure Kotlin stdlib (Android, JVM, Native/iOS, JS) |

## Quick start by language

### Python

```python
from smart_eta import SmartETA

eta = SmartETA(total=5_000_000_000, smoothness=0.0)
eta.update(50_000_000)
print(f"{eta.progress * 100:.1f}% | ETA: {eta.format_eta()} | {eta.format_speed()}")
```

### TypeScript / JavaScript

```ts
import { SmartETA } from "@qubapra/smart-eta";

const eta = new SmartETA(5_000_000_000, { smoothness: 0.0 });
eta.update(50_000_000);
console.log(`${(eta.progress * 100).toFixed(1)}% | ETA: ${eta.formatEta()} | ${eta.formatSpeed()}`);
```

### Rust

```rust
use smart_eta::SmartEta;

let mut eta = SmartEta::new(5_000_000_000.0);
eta.update(50_000_000.0);
println!("{:.1}% | ETA: {} | {}", eta.progress() * 100.0, eta.format_eta(), eta.format_speed("B"));
```

### C# (.NET / Unity / Godot)

```csharp
using SmartEta;

var eta = new SmartEtaEstimator(5_000_000_000.0);
eta.Update(50_000_000.0);
Console.WriteLine($"{eta.Progress * 100:F1}% | ETA: {eta.FormatEta()} | {eta.FormatSpeed()}");
```

### Go

```go
import (
    "fmt"
    smarteta "github.com/QubaPra/smart-eta/go"
)

est := smarteta.MustNew(5_000_000_000.0)
est.Update(50_000_000.0)
fmt.Printf("%.1f%% | ETA: %s | %s\n", est.Progress()*100, est.FormatEta(), est.FormatSpeed("B"))
```

### C99 / C++17 (single header)

```cpp
#include "smart_eta.h"
#include <iostream>

smart_eta::Estimator est(5e9);
est.update(5e7);
std::cout << est.format_eta() << " | " << est.format_speed() << "\n";
```

### Java 8+ / Android API 21+

```java
import io.smarteta.SmartEta;

SmartEta eta = new SmartEta(5_000_000_000.0);
eta.update(50_000_000.0);
System.out.println(eta.formatEta() + " | " + eta.formatSpeed());
```

### Kotlin / Android / KMP

```kotlin
import io.smarteta.SmartEta

val eta = SmartEta(total = 5_000_000_000.0)
eta.update(50_000_000.0)
println("${eta.formatEta()} | ${eta.formatSpeed()}")
```

## Options and lifecycle helpers

- **`smoothness`** (`0.0` to `1.0`, default `0.0`): Optional UI display damping applied to the predicted finish timestamp `t + eta`, so steady-state countdowns stay accurate without lag. Use `0.0` for lowest raw error, or `0.3` to `0.6` for calmer UI text.
- **`min_update_interval`** (seconds, default `0.0`): Skips full math recalculation when called faster than this interval and serves an `O(1)` countdown fast-path instead.
- **`initial`** (default `0.0`): Starting completed work offset for resuming downloads or ML checkpoints without an artificial speed spike.
- **`pause()` / `resume()`**: Excludes user pauses, OS sleep, or ML validation pauses from elapsed time and EMAs.
- **`set_total(total)`**: Updates total work mid-run without resetting learned speed.
- **`predict()`**: Side-effect-free countdown for high-frequency UI rendering (e.g. 60 FPS in Unity or browsers) without triggering false stalls.
- **`start_time`** (optional float seconds): Explicit monotonic clock for deterministic tests or replaying recorded logs.

## How it works

Instead of trusting a single speed window, `SmartETA` combines five small online estimators in `O(1)` time:

1. **Multi-scale continuous-time EMAs** (0.81s, 21.8s, 45.0s) plus cumulative mean, bias-corrected for irregular update intervals.
2. **Horizon and slow-start gates**: favors fast windows near completion or during early TCP slow-start ramps, and leans on long-term averages when a lot of time remains.
3. **Volatility and lag-1 autocorrelation gating**: measures how noisy vs persistent the current throughput is and down-weights short windows when speed fluctuates randomly.
4. **Asymmetric CUSUM regime-shift detector**: detects sustained bandwidth drops or boosts so the estimate adapts quickly instead of lagging behind an old cumulative average.
5. **Lomax residual stall life**: when throughput drops near zero, blends active speed (adjusted by historical stall duty cycle) with an expected remaining stall duration instead of spiking to infinity.

## License

[MIT](https://github.com/QubaPra/smart-eta/blob/main/LICENSE)
