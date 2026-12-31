# smart-eta (Python)

[![CI](https://img.shields.io/github/actions/workflow/status/QubaPra/smart-eta/ci.yml?branch=main&label=CI&logo=githubactions&logoColor=white)](https://github.com/QubaPra/smart-eta/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/smart-eta?logo=pypi&logoColor=white&color=3776AB)](https://pypi.org/project/smart-eta/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?logo=opensourceinitiative&logoColor=white)](https://github.com/QubaPra/smart-eta/blob/main/LICENSE)

Zero-dependency, empirically tuned ETA and speed estimator for Python downloads, file transfers, builds, and progress bars (`Python >= 3.8`, pure Python, `py.typed`, `~4.5 us/update`).

![Benchmark comparison](https://raw.githubusercontent.com/QubaPra/smart-eta/main/assets/benchmark.png)

## Install

```bash
pip install smart-eta
```

## Quick start

```python
from smart_eta import SmartETA

eta = SmartETA(total=5_000_000_000, smoothness=0.0)
eta.update(50_000_000)
print(f"{eta.progress * 100:.1f}% | ETA: {eta.format_eta()} | {eta.format_speed()}")
```

## Drop-in with `tqdm` and `rich`

### 1-line `tqdm` adapter

```python
from smart_eta.tqdm import smart_tqdm

for chunk in smart_tqdm(stream, total=total_bytes, unit="B", unit_scale=True):
    process(chunk)
```

### Manual `tqdm` integration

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

## Benchmark results

Blind evaluation on 1,333 real-world traces across 8 global networks (3G, 4G, 5G, broadband, Starlink):

| Estimator | MdAPE (lower is better) | MALE (lower is better) |
| :--- | :---: | :---: |
| **SmartETA** | **23.8%** | **0.263** |
| Cumulative mean | 28.8% | 0.286 |
| `tqdm` EMA (3s) | 34.8% | 0.407 |
| Instantaneous (`rem / speed`) | 51.0% | 0.661 |

## Options

- **`smoothness`** (`0.0` to `1.0`, default `0.0`): Optional UI display damping applied to the predicted finish timestamp `t + eta` without adding steady-state lag.
- **`min_update_interval`** (seconds, default `0.0`): Uses an `O(1)` countdown fast-path when updated faster than this interval.
- **`start_time`** (optional `float`): Explicit monotonic timestamp for deterministic tests or log replay.

---

Also available with 1:1 numerical parity for TypeScript/JS, Rust, C#/.NET/Unity, Go, C99/C++17, Java, and Kotlin at [github.com/QubaPra/smart-eta](https://github.com/QubaPra/smart-eta).
