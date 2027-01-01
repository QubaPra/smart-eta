# @qubapra/smart-eta

[![CI](https://img.shields.io/github/actions/workflow/status/QubaPra/smart-eta/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](https://github.com/QubaPra/smart-eta/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/@qubapra/smart-eta?logo=npm&logoColor=white&color=CB3837)](https://www.npmjs.com/package/@qubapra/smart-eta)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?logo=opensourceinitiative&logoColor=white)](https://github.com/QubaPra/smart-eta/blob/main/LICENSE)

Zero-dependency, empirically tuned ETA and speed estimator for TypeScript and JavaScript (Node.js `>=18` and browsers, dual ESM + CJS, full `.d.ts` types, `sideEffects: false`).

![Benchmark comparison](https://raw.githubusercontent.com/QubaPra/smart-eta/main/assets/benchmark.png)

## Install

```bash
npm install @qubapra/smart-eta
```

## Quick start

```ts
import { SmartETA, MultiFactorETA, StageETA } from "@qubapra/smart-eta";

const eta = new SmartETA(5_000_000_000, { smoothness: 0.0 });
eta.advance(chunk.byteLength);
console.log(`${(eta.progress * 100).toFixed(1)}% | ETA: ${eta.formatEta()} (range: ${eta.formatEtaRange()}) | ${eta.formatSpeed()}`);

// Multi-factor (e.g. [bytes, files]) in O(K) time (2-Streak Student-t Log-EKF)
const mf = new MultiFactorETA([totalBytes, totalFiles]);
mf.advance([chunkBytes, filesDone]);

// Multi-stage pipeline or ML epochs
const st = new StageETA([20, 35, 15], { priorsAreSeconds: true });
st.startStage(0, downloadBytes);
st.update(bytesDone);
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
- **`startTime`** (optional `number`): Explicit monotonic timestamp in seconds for deterministic tests.

---

Also available with 1:1 numerical parity for Python, Rust, C#/.NET/Unity, Go, C99/C++17, Java, and Kotlin at [github.com/QubaPra/smart-eta](https://github.com/QubaPra/smart-eta).
