import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { MultiFactorETA, StageETA } from "../src/index.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const VECTORS_PATH = resolve(__dirname, "../../spec/test_vectors.json");

interface MultiFactorStep {
  completed: number[];
  timestamp: number;
  expected_eta: number | null;
  expected_formatted: string;
}

interface MultiFactorCase {
  name: string;
  totals: number[];
  smoothness?: number;
  start_time: number;
  steps: MultiFactorStep[];
}

interface StageStep {
  action: "start" | "update" | "finish";
  index?: number;
  total?: number;
  completed?: number;
  timestamp: number;
  expected_eta?: number | null;
  expected_formatted?: string;
}

interface StageCase {
  name: string;
  priors: number[];
  priors_are_seconds: boolean;
  smoothness?: number;
  steps: StageStep[];
}

interface SpecPayload {
  multifactor_cases: MultiFactorCase[];
  stage_cases: StageCase[];
}

const SPEC = JSON.parse(readFileSync(VECTORS_PATH, "utf-8")) as SpecPayload;

test("MultiFactorETA exact 1:1 parity against spec/test_vectors.json", () => {
  assert.ok(SPEC.multifactor_cases.length >= 3);

  for (const c of SPEC.multifactor_cases) {
    const eta = new MultiFactorETA(c.totals, {
      smoothness: c.smoothness ?? 0.0,
      startTime: c.start_time,
    });

    for (const step of c.steps) {
      const out = eta.update(step.completed, step.timestamp);
      if (step.expected_eta === null) {
        assert.equal(out, null, `${c.name} @ t=${step.timestamp}`);
      } else {
        assert.notEqual(out, null, `${c.name} @ t=${step.timestamp}`);
        const diff = Math.abs((out as number) - step.expected_eta);
        const tol = Math.max(1e-6, Math.abs(step.expected_eta) * 1e-6);
        assert.ok(
          diff <= tol,
          `${c.name} @ t=${step.timestamp}: got ${out}, expected ${step.expected_eta} (diff=${diff})`,
        );
      }
      assert.equal(eta.formatEta(), step.expected_formatted, `${c.name} format @ t=${step.timestamp}`);
    }
    assert.equal(eta.isDone, true, `${c.name} should finish`);
  }
});

test("StageETA exact 1:1 parity against spec/test_vectors.json", () => {
  assert.ok(SPEC.stage_cases.length >= 3);

  for (const c of SPEC.stage_cases) {
    const eta = new StageETA(c.priors, {
      priorsAreSeconds: c.priors_are_seconds,
      smoothness: c.smoothness ?? 0.0,
    });

    for (const step of c.steps) {
      if (step.action === "start") {
        eta.startStage(step.index!, step.total!, { timestamp: step.timestamp });
      } else if (step.action === "update") {
        const out = eta.update(step.completed!, step.timestamp);
        if (step.expected_eta === null) {
          assert.equal(out, null, `${c.name} @ t=${step.timestamp}`);
        } else {
          assert.notEqual(out, null, `${c.name} @ t=${step.timestamp}`);
          const diff = Math.abs((out as number) - (step.expected_eta as number));
          const tol = Math.max(1e-6, Math.abs(step.expected_eta as number) * 1e-6);
          assert.ok(
            diff <= tol,
            `${c.name} @ t=${step.timestamp}: got ${out}, expected ${step.expected_eta} (diff=${diff})`,
          );
        }
        assert.equal(eta.formatEta(), step.expected_formatted, `${c.name} format @ t=${step.timestamp}`);
      } else if (step.action === "finish") {
        eta.finishStage(step.timestamp);
        assert.equal(eta.etaSeconds, step.expected_eta);
        assert.equal(eta.formatEta(), step.expected_formatted, `${c.name} finish format`);
      }
    }
    assert.equal(eta.isDone, true, `${c.name} should finish`);
  }
});

test("MultiFactorETA validation and lifecycle (initial, advance, pause/resume, predict, setTotals, reset)", () => {
  // Validation
  assert.throws(() => new MultiFactorETA([]), RangeError);
  assert.throws(() => new MultiFactorETA([0, 10]), RangeError);
  assert.throws(() => new MultiFactorETA([-5]), RangeError);
  assert.throws(() => new MultiFactorETA([Number.NaN]), RangeError);
  assert.throws(() => new MultiFactorETA([100], { smoothness: -0.1 }), RangeError);
  assert.throws(() => new MultiFactorETA([100], { smoothness: 1.1 }), RangeError);
  assert.throws(() => new MultiFactorETA([100, 200], { initial: [10] }), RangeError);
  assert.throws(() => new MultiFactorETA([100], { initial: [-1] }), RangeError);
  assert.throws(() => new MultiFactorETA([100], { startTime: Number.POSITIVE_INFINITY }), RangeError);
  assert.throws(() => new MultiFactorETA([100], null as unknown as Record<string, never>), TypeError);

  // Initial offset already done
  const doneInit = new MultiFactorETA([100, 50], { initial: [100, 60], startTime: 0 });
  assert.equal(doneInit.isDone, true);
  assert.equal(doneInit.etaSeconds, 0.0);
  assert.equal(doneInit.predict(5.0), 0.0);
  assert.equal(doneInit.progress, 1.0);
  assert.equal(doneInit.formatEta(), "0s");

  // Initial offset partial + advance + predict + pause/resume
  const eta = new MultiFactorETA([1000, 500], { initial: [200, 100], startTime: 0 });
  assert.equal(eta.isDone, false);
  assert.equal(eta.etaSeconds, null);
  assert.equal(eta.predict(1.0), null);
  assert.ok(Math.abs(eta.progress - 0.2) < 1e-12);

  const e1 = eta.advance([100, 50], 2.0);
  assert.ok(e1 !== null && e1 > 0);
  assert.equal(eta.elapsed, 2.0);
  assert.ok(Math.abs(eta.progress - 0.3) < 1e-12);
  assert.equal(eta.isStalled, false);

  // Weights returns a defensive copy
  const wCopy = eta.weights as number[];
  assert.equal(wCopy.length, 2);
  const w0 = wCopy[0]!;
  wCopy[0] = -999;
  assert.equal(eta.weights[0], w0);

  // Side-effect-free predict countdown
  const p1 = eta.predict(3.5);
  assert.ok(p1 !== null && Math.abs(p1 - Math.max(e1 - 1.5, 0.0)) < 1e-9);
  assert.equal(eta.etaSeconds, e1);

  // Pause & resume excludes paused time
  eta.pause(4.0);
  assert.equal(eta.isPaused, true);
  const pPaused = eta.predict(100.0);
  assert.ok(pPaused !== null && Math.abs(pPaused - Math.max(e1 - 2.0, 0.0)) < 1e-9);
  eta.resume(104.0);
  assert.equal(eta.isPaused, false);

  const e2 = eta.advance([100, 50], 106.0);
  assert.ok(e2 !== null && Math.abs(eta.elapsed - 6.0) < 1e-9);

  // Stall detection
  eta.advance([0, 0], 109.0);
  assert.equal(eta.isStalled, true);

  // Dynamic setTotals
  assert.throws(() => eta.setTotals([1000]), RangeError);
  eta.setTotals([2000, 1000]);
  assert.equal(eta.isDone, false);
  eta.setTotals([400, 200]);
  assert.equal(eta.isDone, true);
  assert.equal(eta.etaSeconds, 0.0);

  // Reset with new totals and startTime
  eta.reset([100, 100, 100], { initial: [10, 20, 30], startTime: 50.0 });
  assert.equal(eta.isDone, false);
  assert.equal(eta.isPaused, false);
  assert.equal(eta.isStalled, false);
  assert.equal(eta.etaSeconds, null);
  assert.equal(eta.weights.length, 3);
  assert.ok(Math.abs(eta.progress - 0.2) < 1e-12);
  assert.throws(() => eta.advance([1, 2], 51.0), RangeError);
});

test("StageETA validation and lifecycle (startStage, advance, pause/resume, predict, setStageTotal, finishStage)", () => {
  // Validation
  assert.throws(() => new StageETA([]), RangeError);
  assert.throws(() => new StageETA([10, 0]), RangeError);
  assert.throws(() => new StageETA([-1]), RangeError);
  assert.throws(() => new StageETA([10], { smoothness: 1.5 }), RangeError);
  assert.throws(() => new StageETA([10], { startTime: Number.NaN }), RangeError);
  assert.throws(() => new StageETA([10], null as unknown as Record<string, never>), TypeError);

  const eta = new StageETA([10.0, 20.0, 10.0], { priorsAreSeconds: true, startTime: 0.0 });
  assert.equal(eta.stageCount, 3);
  assert.equal(eta.stageIndex, -1);
  assert.equal(eta.stageEtaSeconds, null);
  assert.equal(eta.etaSeconds, null);
  assert.equal(eta.isDone, false);
  assert.equal(eta.progress, 0.0);
  assert.deepEqual(eta.stageDurations, [null, null, null]);

  // Operations before startStage throw
  assert.throws(() => eta.update(10, 1.0), Error);
  assert.throws(() => eta.advance(10, 1.0), Error);
  assert.throws(() => eta.setStageTotal(200), Error);
  assert.throws(() => eta.startStage(-1, 100, { timestamp: 0 }), RangeError);
  assert.throws(() => eta.startStage(3, 100, { timestamp: 0 }), RangeError);
  assert.throws(() => eta.startStage(0.5, 100, { timestamp: 0 }), RangeError);

  // Start stage 0 with initial offset
  eta.startStage(0, 100.0, { initial: 20.0, timestamp: 0.0 });
  assert.equal(eta.stageIndex, 0);
  assert.ok(Math.abs(eta.progress - (10 * 0.2) / 40) < 1e-12);

  // Advance + setStageTotal
  const e1 = eta.advance(20.0, 2.0);
  assert.ok(e1 !== null && e1 > 0);
  assert.ok(eta.stageEtaSeconds !== null && eta.stageEtaSeconds > 0);

  eta.setStageTotal(200.0);
  const e2 = eta.update(100.0, 6.0);
  assert.ok(e2 !== null && e2 > 0);

  // Predict is side-effect-free
  const pred = eta.predict(7.0);
  assert.ok(pred !== null && pred < e2);
  assert.equal(eta.etaSeconds, e2);

  // Pause and resume excludes paused duration from stage duration
  eta.pause(6.0);
  assert.equal(eta.isPaused, true);
  eta.resume(56.0);
  assert.equal(eta.isPaused, false);

  eta.update(200.0, 60.0);
  // Auto-finish stage 0 by starting stage 1
  eta.startStage(1, 100.0, { timestamp: 60.0 });
  assert.equal(eta.stageIndex, 1);
  // Elapsed active time for stage 0 was 60 - 50 (paused) = 10s
  assert.equal(eta.stageDurations[0], 10.0);
  assert.equal(eta.stageDurations[1], null);

  // Defensive copy on stageDurations
  const durs = eta.stageDurations as (number | null)[];
  durs[0] = -1;
  assert.equal(eta.stageDurations[0], 10.0);

  // Finish remaining stages
  eta.update(100.0, 80.0);
  eta.startStage(2, 50.0, { timestamp: 80.0 });
  eta.advance(50.0, 90.0);
  eta.finishStage(90.0);

  assert.equal(eta.isDone, true);
  assert.equal(eta.etaSeconds, 0.0);
  assert.equal(eta.predict(100.0), 0.0);
  assert.equal(eta.progress, 1.0);
  assert.equal(eta.formatEta(), "0s");
  assert.deepEqual(eta.stageDurations, [10.0, 20.0, 10.0]);
});
