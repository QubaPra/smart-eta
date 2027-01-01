# SmartEta (.NET / Unity / Godot)

[![CI](https://img.shields.io/github/actions/workflow/status/QubaPra/smart-eta/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](https://github.com/QubaPra/smart-eta/actions/workflows/ci.yml)
[![NuGet](https://img.shields.io/nuget/v/SmartEta?logo=nuget&logoColor=white&color=004880)](https://www.nuget.org/packages/SmartEta)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?logo=opensourceinitiative&logoColor=white)](https://github.com/QubaPra/smart-eta/blob/main/LICENSE)

Zero-dependency, empirically tuned ETA and speed estimator for .NET, Unity (`2021+`), and Godot (`netstandard2.0`, C# 9.0, `O(1)` memory, `~266 ns/update`, culture-invariant formatting).

![Benchmark comparison](https://raw.githubusercontent.com/QubaPra/smart-eta/main/assets/benchmark.png)

## Install

```bash
dotnet add package SmartEta
```

## Quick start

```csharp
using SmartEta;

var eta = new SmartEtaEstimator(5_000_000_000.0, new SmartEtaOptions(smoothness: 0.35));
eta.Advance(50_000_000.0);
Console.WriteLine($"{eta.Progress * 100:F1}% | ETA: {eta.FormatEta()} (range: {eta.FormatEtaRange()}) | {eta.FormatSpeed()}");

// Multi-factor (e.g. [bytes, files]) in O(K) time (2-Streak Student-t Log-EKF)
var mf = new MultiFactorEtaEstimator(new[] { totalBytes, totalFiles });
mf.Advance(new[] { chunkBytes, filesDone });

// Multi-stage pipeline or Unity asset-bundle loading
var st = new StageEtaEstimator(new[] { 20.0, 35.0, 15.0 }, priorsAreSeconds: true);
st.StartStage(0, downloadBytes);
st.Update(bytesDone);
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

- **`smoothness`** (`0.0` to `1.0`, default `0.0`): Optional UI display damping applied to the predicted finish timestamp `t + eta` without adding steady-state lag.
- **`minUpdateInterval`** (seconds, default `0.0`): Uses an `O(1)` countdown fast-path when updated faster than this interval.
- **`startTime`** (optional `double`): Explicit monotonic timestamp in seconds for deterministic tests.

---

Also available with 1:1 numerical parity for Python, TypeScript/JS, Rust, Go, C99/C++17, Java, and Kotlin at [github.com/QubaPra/smart-eta](https://github.com/QubaPra/smart-eta).
