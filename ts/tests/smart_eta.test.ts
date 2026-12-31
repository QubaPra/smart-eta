import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { SmartETA, formatEta, formatSpeed } from "../src/index.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const VECTORS_PATH = resolve(__dirname, "../../spec/test_vectors.json");

interface VectorStep {
  completed: number;
  timestamp: number;
  expected_eta: number | null;
  expected_formatted: string;
}

interface VectorCase {
  name: string;
  total: number;
  start_time: number;
  smoothness?: number;
  min_update_interval?: number;
  steps: VectorStep[];
}

test("exact 1:1 parity against spec/test_vectors.json (Python <-> TypeScript)", () => {
  const payload = JSON.parse(readFileSync(VECTORS_PATH, "utf-8")) as { cases: VectorCase[] };
  assert.ok(payload.cases.length >= 5);

  for (const c of payload.cases) {
    const eta = new SmartETA(c.total, {
      startTime: c.start_time,
      smoothness: c.smoothness ?? 0.0,
      minUpdateInterval: c.min_update_interval ?? 0.0,
    });

    for (const step of c.steps) {
      const out = eta.update(step.completed, step.timestamp);
      if (step.expected_eta === null) {
        assert.equal(out, null, `${c.name} @ t=${step.timestamp}`);
      } else {
        assert.notEqual(out, null, `${c.name} @ t=${step.timestamp}`);
        const diff = Math.abs((out as number) - step.expected_eta);
        const tol = Math.max(1e-6, Math.abs(step.expected_eta) * 1e-6);
        assert.ok(diff <= tol, `${c.name} @ t=${step.timestamp}: got ${out}, expected ${step.expected_eta}`);
      }
      assert.equal(eta.formatEta(), step.expected_formatted, `${c.name} format @ t=${step.timestamp}`);
    }
  }
});

test("rejects invalid constructor, options, and reset parameters", () => {
  assert.throws(() => new SmartETA(-1), RangeError);
  assert.throws(() => new SmartETA(Number.NaN), RangeError);
  assert.throws(() => new SmartETA(Number.POSITIVE_INFINITY), RangeError);
  assert.throws(() => new SmartETA(100, { smoothness: Number.NaN }), RangeError);
  assert.throws(() => new SmartETA(100, { minUpdateInterval: -0.1 }), RangeError);
  assert.throws(() => new SmartETA(100, { startTime: Number.POSITIVE_INFINITY }), RangeError);
  // Plain JS callers passing null / number / array as options
  assert.throws(() => new SmartETA(100, null as unknown as Record<string, never>), TypeError);
  assert.throws(() => new SmartETA(100, 0 as unknown as Record<string, never>), TypeError);
  assert.throws(() => new SmartETA(100, [] as unknown as Record<string, never>), TypeError);
});

test("handles zero total, completion, and reset reuse", () => {
  const eta = new SmartETA(0, { startTime: 0 });
  assert.equal(eta.progress, 1.0);
  assert.equal(eta.isFinished, true);
  assert.equal(eta.remaining, 0.0);
  assert.equal(eta.update(0, 1.0), 0.0);
  assert.equal(eta.formatEta(), "0s");

  const eta2 = new SmartETA(1000, { startTime: 0, smoothness: 0.4, minUpdateInterval: 0.2 });
  assert.equal(eta2.update(1000, 5.0), 0.0);
  assert.equal(eta2.isFinished, true);

  eta2.reset(undefined, 10.0);
  assert.equal(eta2.total, 1000);
  assert.equal(eta2.completed, 0);
  assert.equal(eta2.smoothness, 0.4);
  assert.equal(eta2.minUpdateInterval, 0.2);
  assert.equal(eta2.etaSeconds, null);
});

test("handles NaN, Infinity, backward timestamps, and laptop sleep", () => {
  const eta = new SmartETA(1000, { startTime: 0 });
  const e1 = eta.update(100, 1.0);
  assert.ok(e1 !== null && Number.isFinite(e1));

  assert.equal(eta.update(Number.NaN, 2.0), e1);
  assert.equal(eta.update(200, Number.POSITIVE_INFINITY), e1);
  assert.equal(eta.advance(Number.NaN, 2.0), e1);
  assert.equal(eta.update(150, 0.5), e1);
  assert.equal(eta.update(150, 1.0), e1);

  const wake = eta.update(250, 3601.0);
  assert.ok(wake !== null && Number.isFinite(wake) && wake > 0);
  assert.notEqual(eta.formatEta(), "--:--");
});

test("minUpdateInterval maintains strict state consistency", () => {
  const eta = new SmartETA(1000, { startTime: 0, minUpdateInterval: 1.0 });
  const e1 = eta.update(100, 1.0);
  assert.ok(e1 !== null);

  const f1 = eta.advance(20, 1.3);
  assert.equal(f1, eta.etaSeconds);
  assert.equal(eta.snapshot().etaSeconds, f1);
  assert.ok(Math.abs(eta.elapsed - 1.3) < 1e-9);
  assert.equal(eta.completed, 120);

  const f2 = eta.advance(30, 1.6);
  assert.equal(f2, eta.etaSeconds);
  assert.ok((f2 as number) < (f1 as number));
  assert.equal(eta.completed, 150);

  eta.update(110, 1.8);
  assert.equal(eta.completed, 150);

  const prev = eta.etaSeconds;
  assert.equal(eta.update(160, 1.5), prev);

  const eFull = eta.update(200, 2.0);
  assert.ok(eFull !== null && eFull === eta.etaSeconds);
});

test("smoothness avoids steady-state lag and negative debt near completion", () => {
  const steady = new SmartETA(1000, { startTime: 0, smoothness: 0.6 });
  for (let t = 1; t < 50; t++) {
    const p = steady.update(10 * t, t);
    assert.ok(p !== null && Math.abs(p - (100 - t)) < 1.0);
  }

  const slow = new SmartETA(100, { startTime: 0, smoothness: 1.0 });
  for (let t = 1; t < 10; t++) {
    slow.update(t * 10, t);
  }
  for (let t = 10; t < 30; t++) {
    const p = slow.update(95, t);
    assert.ok(p !== null && p >= 0.0);
  }
  assert.ok(slow.etaSeconds !== null && slow.etaSeconds > 0.0);
});

test("standalone formatEta / formatSpeed boundaries, toJSON, and toString", () => {
  assert.equal(formatEta(null), "--:--");
  assert.equal(formatEta(Number.POSITIVE_INFINITY), "--:--");
  assert.equal(formatEta(44.5), "45s");
  assert.equal(formatEta(59.5), "1m 00s");
  assert.equal(formatEta(3599.9), "1h 00m");
  assert.equal(formatEta(86399.9), "1d 00h");
  assert.equal(formatEta(90000), "1d 01h");

  assert.equal(formatSpeed(null), "-- B/s");
  assert.equal(formatSpeed(Number.NaN), "-- B/s");
  assert.equal(formatSpeed(500), "500.0 B/s");
  assert.equal(formatSpeed(2048), "2.0 KB/s");
  assert.equal(formatSpeed(5 * 1024 * 1024), "5.0 MB/s");
  assert.equal(formatSpeed(2.5 * 1024 ** 4), "2.5 TB/s");
  assert.equal(formatSpeed(12.34, "items"), "12.3 items/s");

  const eta = new SmartETA(100, { startTime: 0 });
  eta.update(50, 1.0);
  assert.ok(eta.toString().includes("SmartETA("));
  assert.equal(Object.isFrozen(eta.snapshot()), true);
  // toJSON exposes clean snapshot, never private _numF/_denF fields
  const serialized = JSON.parse(JSON.stringify(eta)) as Record<string, unknown>;
  assert.equal(serialized.completed, 50);
  assert.equal("_numF" in serialized, false);
});

test("v1.1.0: initial offset, pause/resume, setTotal, and side-effect-free predict", () => {
  const resumed = new SmartETA(1000, { startTime: 0, initial: 600 });
  assert.equal(resumed.completed, 600);
  const eRes = resumed.update(610, 1);
  assert.ok(eRes !== null && eRes >= 35 && eRes <= 43);

  const eta = new SmartETA(1000, { startTime: 0, smoothness: 0.4 });
  const e1 = eta.update(100, 10);
  assert.ok(e1 !== null);
  assert.ok(Math.abs((eta.predict(13) ?? 0) - (e1 - 3)) < 1e-9);
  assert.equal(eta.isStalled, false);

  eta.pause(10);
  assert.equal(eta.isPaused, true);
  assert.equal(eta.update(150, 200), e1);
  assert.equal(eta.predict(300), e1);
  eta.resume(510);
  assert.equal(eta.isPaused, false);
  const e2 = eta.update(200, 520);
  assert.ok(e2 !== null && e2 >= 75 && e2 <= 85);

  const dyn = new SmartETA(null, { startTime: 0 });
  assert.equal(dyn.update(100, 10), null);
  const eDyn = dyn.setTotal(500);
  assert.ok(eDyn !== null && eDyn >= 35 && eDyn <= 45);
  assert.equal(dyn.setTotal(50), 0);
  assert.equal(dyn.isFinished, true);
});
