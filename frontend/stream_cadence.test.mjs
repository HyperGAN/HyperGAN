import assert from "node:assert/strict";
import { test } from "node:test";
import {
  AdaptiveRenderScheduler,
  buildStreamQuery,
  classifyGapRecovery,
  createGapTracker,
} from "./src/stream_cadence.js";

test("buildStreamQuery uses control-only mode before ready or with no metrics", () => {
  const preReady = buildStreamQuery({
    mapRevision: "a".repeat(64),
    ready: false,
    controlsOnly: false,
    cursor: "c1",
    series: ["loss/g_total"],
    supportsAdaptive: true,
  });
  assert.equal(preReady.get("frames"), "0");
  assert.equal(preReady.get("framing"), null);
  assert.equal(preReady.get("cursor"), null);

  const controlsOnly = buildStreamQuery({
    mapRevision: "a".repeat(64),
    ready: true,
    controlsOnly: true,
    cursor: "c1",
    series: [],
    supportsAdaptive: true,
  });
  assert.equal(controlsOnly.get("frames"), "0");
});

test("buildStreamQuery enables adaptive framing with sorted unique series when ready", () => {
  const q = buildStreamQuery({
    mapRevision: "b".repeat(64),
    ready: true,
    controlsOnly: false,
    cursor: "cur-42",
    series: ["loss/g_total", "loss/d_total", "loss/g_total"],
    supportsAdaptive: true,
  });
  assert.equal(q.get("stream_id"), `projection:${"b".repeat(64)}`);
  assert.equal(q.get("cursor"), "cur-42");
  assert.equal(q.get("framing"), "adaptive");
  assert.equal(q.get("series"), "loss/d_total,loss/g_total");
  assert.equal(q.get("frames"), null);

  const legacy = buildStreamQuery({
    mapRevision: "b".repeat(64),
    ready: true,
    controlsOnly: false,
    cursor: "cur-42",
    series: ["loss/g_total"],
    supportsAdaptive: false,
  });
  assert.equal(legacy.get("framing"), null);
  assert.equal(legacy.get("cursor"), "cur-42");
});

test("classifyGapRecovery reconnects on forward progress but re-bootstraps on stall or server hint", () => {
  let tracker = createGapTracker();
  // First gap at cursor:4 -> preserve state and reconnect.
  const first = classifyGapRecovery(
    { reason: "replay_budget_exceeded", recover: "request_fresh_bootstrap" },
    "cursor:4",
    tracker,
  );
  assert.equal(first.action, "reconnect");
  tracker = first.tracker;

  // Forward progress to cursor:8 before next gap -> still reconnects without re-bootstrap.
  const progressed = classifyGapRecovery(
    { reason: "replay_budget_exceeded", recover: "request_fresh_bootstrap" },
    "cursor:8",
    tracker,
  );
  assert.equal(progressed.action, "reconnect");
  tracker = progressed.tracker;

  // Second consecutive gap stuck at cursor:8 -> breaks infinite reconnect loop via rebootstrap.
  const stuck = classifyGapRecovery(
    { reason: "replay_budget_exceeded", recover: "request_fresh_bootstrap" },
    "cursor:8",
    tracker,
  );
  assert.equal(stuck.action, "rebootstrap");

  // Explicit catchup_bootstrap_recommended immediately re-bootstraps.
  const hugeLag = classifyGapRecovery(
    { reason: "catchup_bootstrap_recommended", recover: "request_fresh_bootstrap" },
    "cursor:9",
    createGapTracker(),
  );
  assert.equal(hugeLag.action, "rebootstrap");
});

test("AdaptiveRenderScheduler backs off on slow renders, recovers on fast renders, and pauses while hidden", () => {
  let clock = 0;
  let hidden = false;
  let renderDuration = 50;
  let renders = 0;
  const queued = [];
  const scheduler = new AdaptiveRenderScheduler(
    () => {
      renders++;
      clock += renderDuration;
    },
    {
      minIntervalMs: 120,
      maxIntervalMs: 500,
      slowRenderMs: 28,
      fastRenderMs: 10,
      now: () => clock,
      isHidden: () => hidden,
      scheduleTimeout: (fn, ms) => {
        const id = queued.length + 1;
        queued.push({ id, fn, ms, cancelled: false });
        return id;
      },
      cancelTimeout: (id) => {
        const entry = queued.find((q) => q.id === id);
        if (entry) entry.cancelled = true;
      },
      scheduleRaf: null,
      cancelRaf: null,
    },
  );

  // First slow render backs interval off from 120 -> 180.
  scheduler.schedule();
  assert.equal(queued.length, 1);
  queued[0].fn();
  assert.equal(renders, 1);
  assert.equal(scheduler.intervalMs, 180);

  // Second slow render backs off further -> 270.
  clock += 200;
  scheduler.schedule();
  queued[1].fn();
  assert.equal(renders, 2);
  assert.equal(scheduler.intervalMs, 270);

  // Fast renders recover smoothly toward minIntervalMs.
  renderDuration = 4;
  clock += 300;
  scheduler.schedule();
  queued[2].fn();
  assert.equal(renders, 3);
  assert.ok(scheduler.intervalMs < 270);

  // Hidden tab suppresses redraws until visible again.
  hidden = true;
  const beforeHidden = queued.length;
  scheduler.schedule();
  assert.equal(queued.length, beforeHidden);
  assert.equal(renders, 3);

  hidden = false;
  scheduler.onVisible();
  assert.equal(renders, 4);
});
