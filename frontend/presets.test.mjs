import assert from "node:assert/strict";
import { test } from "node:test";
import {
  PRESET_NAMES,
  buildViewSearch,
  collectHealthAlerts,
  defaultMetrics,
  formatBatchPill,
  formatEvalDuration,
  formatEvalHeaderPill,
  formatEvalModeLabel,
  formatHostPill,
  formatMirrorPill,
  formatTopologyPill,
  groupCatalogMetrics,
  parseViewQuery,
  presetMetrics,
  reducedSelection,
} from "./src/presets.js";
import {
  SWARM_MARKER_MODES,
  buildDeltaScatterOption,
  buildSwarmMarkLines,
  buildWorkerSpeedStalenessOption,
  mergeSwarmEvents,
  resolveEventStepDeltaNorm,
  resolveWorkerStepDeltaNorm,
  stepNormalizeDeltaNorm,
} from "./src/swarm.js";
import { chartOptions, palette } from "./src/chart.js";

const STANDARD_GAN_CATALOG = {
  "loss/g_total": { kind: "scalar", label: "Generator total" },
  "loss/d_total": { kind: "scalar", label: "Discriminator total" },
  "loss/d_adversarial": { kind: "scalar", label: "D adversarial" },
  "loss/g_adversarial": { kind: "scalar", label: "G adversarial" },
  "loss/gradient_penalty": { kind: "scalar", label: "Gradient penalty" },
  "loss/prior_regularizer": { kind: "scalar", label: "Prior regularizer" },
  "critic/accuracy": { kind: "scalar", label: "Critic accuracy" },
  "critic/margin": { kind: "scalar", label: "Critic margin" },
  "critic/real_mean": { kind: "scalar", label: "Critic real mean" },
  "critic/fake_mean": { kind: "scalar", label: "Critic fake mean" },
  "grad_norm/critic": { kind: "scalar", label: "Critic grad norm" },
  "grad_norm/generator": { kind: "scalar", label: "Generator grad norm" },
  "grad_norm/prior": { kind: "scalar", label: "Prior grad norm" },
  "diversity/generated_rms": { kind: "scalar", label: "Generated RMS" },
  "diversity/reference_rms": { kind: "scalar", label: "Reference RMS" },
  "diversity/ratio": { kind: "scalar", label: "Diversity ratio" },
  "diversity/pooled4_generated_rms": { kind: "scalar", label: "Pooled4 generated RMS" },
  "diversity/pooled4_reference_rms": { kind: "scalar", label: "Pooled4 reference RMS" },
  "diversity/pooled4_ratio": { kind: "scalar", label: "Pooled4 ratio" },
  "throughput/steps_per_second": { kind: "scalar", label: "Steps per second" },
  fid50k_train: { kind: "scalar", scope: "snapshot", label: "FID-50k" },
};

test("defaultMetrics returns 4 core series for a clean 2x2 grid and excludes throughput/snapshots", () => {
  const defaults = defaultMetrics(STANDARD_GAN_CATALOG);
  assert.equal(defaults.length, 4);
  assert.ok(!defaults.includes("throughput/steps_per_second"));
  assert.ok(!defaults.includes("fid50k_train"));
  assert.deepEqual(defaults, [
    "loss/g_total",
    "loss/d_total",
    "critic/accuracy",
    "diversity/ratio",
  ]);
});

test("defaultMetrics falls back to critic/margin and loss/gradient_penalty when primary slots are absent", () => {
  const withoutAccuracy = { ...STANDARD_GAN_CATALOG };
  delete withoutAccuracy["critic/accuracy"];
  assert.deepEqual(defaultMetrics(withoutAccuracy), [
    "loss/g_total",
    "loss/d_total",
    "critic/margin",
    "diversity/ratio",
  ]);

  const withoutDiversity = { ...STANDARD_GAN_CATALOG };
  delete withoutDiversity["diversity/ratio"];
  assert.deepEqual(defaultMetrics(withoutDiversity), [
    "loss/g_total",
    "loss/d_total",
    "critic/accuracy",
    "loss/gradient_penalty",
  ]);

  const minimalCatalog = {
    "loss/g_total": { kind: "scalar" },
    "loss/d_total": { kind: "scalar" },
    "loss/gradient_penalty": { kind: "scalar" },
  };
  assert.deepEqual(defaultMetrics(minimalCatalog), [
    "loss/g_total",
    "loss/d_total",
    "loss/gradient_penalty",
  ]);

  assert.deepEqual(defaultMetrics({}), []);
});

test("groupCatalogMetrics categorizes scalar metrics into deterministic ordered groups and omits empties", () => {
  const richCatalog = {
    "custom/extra": { kind: "scalar", label: "Custom extra" },
    "progress/epoch": { kind: "scalar", label: "Epoch" },
    "throughput/steps_per_second": { kind: "scalar", label: "Steps/s" },
    "timing/step_ms": { kind: "scalar", label: "Step ms" },
    "optimizer/lr": { kind: "scalar", label: "LR" },
    "critic/aux/real_mean": { kind: "scalar", label: "Aux real mean" },
    "critic/primary/margin": { kind: "scalar", label: "Primary margin" },
    "loss/critics/primary/d_total": { kind: "scalar", label: "Primary D total" },
    "loss/critics/aux/d_total": { kind: "scalar", label: "Aux D total" },
    "diversity/pooled4_ratio": { kind: "scalar", label: "Pooled4 ratio" },
    "diversity/generated_rms": { kind: "scalar", label: "Generated RMS" },
    "prior/sigma": { kind: "scalar", label: "Prior sigma" },
    "health/nan_count": { kind: "scalar", label: "NaN count" },
    "gradients/g_norm": { kind: "scalar", label: "G norm" },
    "grad_norm/generator": { kind: "scalar", label: "Generator grad norm" },
    "critic/real_mean": { kind: "scalar", label: "Critic real mean" },
    "loss/g_adversarial": { kind: "scalar", label: "G adversarial" },
    "loss/d_adversarial": { kind: "scalar", label: "D adversarial" },
    "loss/objectives/l1": { kind: "scalar", label: "L1 objective" },
    "loss/objectives/aux": { kind: "scalar", label: "Aux objective" },
    "diversity/ratio": { kind: "scalar", label: "Diversity ratio" },
    "critic/margin": { kind: "scalar", label: "Critic margin" },
    "critic/accuracy": { kind: "scalar", label: "Critic accuracy" },
    "loss/prior_regularizer": { kind: "scalar", label: "Prior regularizer" },
    "loss/gradient_penalty": { kind: "scalar", label: "Gradient penalty" },
    "loss/d_total": { kind: "scalar", label: "Discriminator total" },
    "loss/g_total": { kind: "scalar", label: "Generator total" },
    fid50k_train: { kind: "scalar", scope: "snapshot", label: "FID-50k" },
    "hist/weights": { kind: "histogram", label: "Weights" },
  };

  const groups = groupCatalogMetrics(richCatalog);
  assert.deepEqual(
    groups.map((g) => ({
      key: g.key,
      title: g.title,
      defaultOpen: g.defaultOpen,
      ids: g.metrics.map((m) => m.id),
    })),
    [
      {
        key: "core",
        title: "Core",
        defaultOpen: true,
        ids: [
          "loss/g_total",
          "loss/d_total",
          "loss/gradient_penalty",
          "loss/prior_regularizer",
          "critic/accuracy",
          "critic/margin",
          "diversity/ratio",
          "loss/objectives/aux",
          "loss/objectives/l1",
        ],
      },
      {
        key: "losses",
        title: "Losses",
        defaultOpen: false,
        ids: ["loss/d_adversarial", "loss/g_adversarial"],
      },
      {
        key: "diagnostics",
        title: "Critic & Gradients",
        defaultOpen: false,
        ids: [
          "critic/real_mean",
          "grad_norm/generator",
          "gradients/g_norm",
          "health/nan_count",
          "prior/sigma",
        ],
      },
      {
        key: "diversity",
        title: "Diversity",
        defaultOpen: false,
        ids: ["diversity/generated_rms", "diversity/pooled4_ratio"],
      },
      {
        key: "per_critic",
        title: "Per-critic",
        defaultOpen: false,
        ids: [
          "critic/aux/real_mean",
          "critic/primary/margin",
          "loss/critics/aux/d_total",
          "loss/critics/primary/d_total",
        ],
      },
      {
        key: "runtime",
        title: "Runtime & Progress",
        defaultOpen: false,
        ids: [
          "optimizer/lr",
          "timing/step_ms",
          "throughput/steps_per_second",
          "progress/epoch",
          "custom/extra",
        ],
      },
    ],
  );

  // Omits empty groups and handles reversed key order identically.
  const reversed = Object.fromEntries(Object.entries(richCatalog).reverse());
  assert.deepEqual(groupCatalogMetrics(reversed), groups);

  const sparse = groupCatalogMetrics({
    "loss/g_total": { kind: "scalar" },
    "throughput/steps_per_second": { kind: "scalar" },
  });
  assert.deepEqual(
    sparse.map((g) => g.key),
    ["core", "runtime"],
  );
  assert.deepEqual(groupCatalogMetrics(null), []);
});

test("presetMetrics covers losses, health, and diversity bounded to 8 scalar training metrics", () => {
  const losses = presetMetrics("losses", STANDARD_GAN_CATALOG);
  assert.equal(losses.length, 8);
  assert.ok(losses.every((id) => id.startsWith("loss/") || id.startsWith("critic/")));
  assert.ok(losses.includes("loss/g_total") && losses.includes("loss/d_total"));

  const healthReal = presetMetrics("health", STANDARD_GAN_CATALOG);
  assert.equal(healthReal.length, 8);
  assert.ok(healthReal.includes("grad_norm/generator"));
  assert.ok(healthReal.includes("grad_norm/critic"));
  assert.ok(healthReal.includes("loss/gradient_penalty"));
  assert.ok(healthReal.includes("critic/accuracy"));

  const syntheticHealthCatalog = {
    "gradients/g_norm": { kind: "scalar" },
    "gradients/d_norm": { kind: "scalar" },
    "health/nan_count": { kind: "scalar" },
    "critic/margin": { kind: "scalar" },
    "loss/gradient_penalty": { kind: "scalar" },
    "throughput/steps_per_second": { kind: "scalar" },
  };
  const healthSynthetic = presetMetrics("health", syntheticHealthCatalog);
  assert.deepEqual(healthSynthetic, [
    "gradients/g_norm",
    "gradients/d_norm",
    "health/nan_count",
    "loss/gradient_penalty",
    "critic/margin",
  ]);

  const diversity = presetMetrics("diversity", STANDARD_GAN_CATALOG);
  assert.equal(diversity.length, 6);
  assert.ok(diversity.every((id) => id.startsWith("diversity/")));

  const multiCriticCatalog = {
    ...STANDARD_GAN_CATALOG,
    "loss/critics/primary/d_total": { kind: "scalar", label: "Discriminator total (primary)" },
    "loss/critics/aux/d_total": { kind: "scalar", label: "Discriminator total (aux)" },
    "critic/primary/margin": { kind: "scalar", label: "Critic score margin (primary) E[D(x)] - E[D(G(z))]" },
    "critic/aux/margin": { kind: "scalar", label: "Critic score margin (aux) E[D(x)] - E[D(G(z))]" },
  };
  const multiLosses = presetMetrics("losses", multiCriticCatalog);
  assert.ok(multiLosses.includes("loss/g_total"));
  assert.ok(multiLosses.includes("loss/d_total"));
  assert.ok(multiLosses.includes("loss/critics/primary/d_total"));
  assert.ok(multiLosses.includes("loss/critics/aux/d_total"));
  const multiHealth = presetMetrics("health", multiCriticCatalog);
  assert.ok(multiHealth.includes("critic/primary/margin"));
  assert.ok(multiHealth.includes("critic/aux/margin"));
});

test("reducedSelection pins loss/g_total and loss/d_total when selected is non-empty and returns [] when empty", () => {
  assert.deepEqual(reducedSelection(new Set(), STANDARD_GAN_CATALOG), []);
  assert.deepEqual(reducedSelection([], STANDARD_GAN_CATALOG), []);

  const diversityOnly = new Set(["diversity/ratio", "diversity/pooled4_ratio"]);
  const reduced = reducedSelection(diversityOnly, STANDARD_GAN_CATALOG);
  assert.deepEqual(reduced, [
    "diversity/ratio",
    "diversity/pooled4_ratio",
    "loss/g_total",
    "loss/d_total",
  ]);

  // Does not pin metrics absent from catalog or marked snapshot
  const partialCatalog = {
    "diversity/ratio": { kind: "scalar" },
    "loss/g_total": { kind: "scalar" },
    "loss/d_total": { kind: "scalar", scope: "snapshot" },
  };
  assert.deepEqual(
    reducedSelection(new Set(["diversity/ratio"]), partialCatalog),
    ["diversity/ratio", "loss/g_total"],
  );
});

test("parseViewQuery and buildViewSearch persist non-default state and keep default URLs clean", () => {
  const initial = parseViewQuery("", STANDARD_GAN_CATALOG);
  assert.deepEqual(initial.selected, defaultMetrics(STANDARD_GAN_CATALOG));
  assert.equal(initial.scale, "linear");
  assert.equal(initial.smooth, "0");
  assert.equal(initial.stepFrom, null);
  assert.equal(initial.stepTo, null);
  assert.equal(buildViewSearch(initial, STANDARD_GAN_CATALOG), "");

  const cleared = parseViewQuery("?metrics=", STANDARD_GAN_CATALOG);
  assert.deepEqual(cleared.selected, []);
  assert.equal(buildViewSearch(cleared, STANDARD_GAN_CATALOG), "?metrics=");

  const custom = parseViewQuery(
    "?metrics=diversity/ratio,fid50k_train,unknown/x&scale=symlog&smooth=0.2&from=100&to=500",
    STANDARD_GAN_CATALOG,
  );
  assert.deepEqual(custom, {
    selected: ["diversity/ratio"],
    scale: "symlog",
    smooth: "0.2",
    stepFrom: 100,
    stepTo: 500,
  });
  assert.equal(
    buildViewSearch(custom, STANDARD_GAN_CATALOG),
    "?metrics=diversity%2Fratio&scale=symlog&smooth=0.2&from=100&to=500",
  );
});

test("header pill and health alert helpers deduplicate topology and filter noisy tracebacks", () => {
  assert.equal(
    formatTopologyPill({ label: "2 GPUs", detail: "2× RTX A6000" }),
    "2 GPUs · 2× RTX A6000",
  );
  assert.equal(formatTopologyPill({ label: "CPU", detail: null }), "CPU");
  assert.equal(formatTopologyPill({ label: "CPU", detail: "CPU" }), "CPU");
  assert.equal(
    formatBatchPill({ batch_label: "Batch 256", batch_detail: "128 / GPU" }),
    "Batch 256 · 128 / GPU",
  );
  assert.equal(
    formatHostPill({ hostname: "dgx-01", remote: true }),
    "Remote · dgx-01",
  );
  assert.deepEqual(formatMirrorPill({ hostname: "dgx-01", remote: true }), {
    text: "",
    title: "",
    state: "",
  });

  const liveMirrorRun = {
    hostname: "colab-t4",
    remote: true,
    mirror: {
      state: "live",
      connected: true,
      remote_host: "colab-t4",
      last_sync_at: "2026-12-24T12:00:00+00:00",
      checkpoints_mirrored: 3,
    },
  };
  assert.deepEqual(formatMirrorPill(liveMirrorRun), {
    text: "Mirror · colab-t4 · Live",
    title: "Mirrored from colab-t4 · Live · Last sync: 2026-12-24T12:00:00+00:00 · 3 checkpoints mirrored",
    state: "live",
  });
  assert.equal(formatHostPill(liveMirrorRun), "Mirror · colab-t4 · Live");

  const disconnectedMirrorRun = {
    mirror: {
      state: "disconnected",
      connected: false,
      remote_host: "colab-a100",
      last_sync_at: "2026-12-24T12:05:00+00:00",
      checkpoints_mirrored: 1,
    },
  };
  assert.deepEqual(formatMirrorPill(disconnectedMirrorRun), {
    text: "Mirror · colab-a100 · Disconnected",
    title: "Mirrored from colab-a100 · Disconnected · Last sync: 2026-12-24T12:05:00+00:00 · 1 checkpoint mirrored",
    state: "disconnected",
  });
  assert.equal(formatHostPill(disconnectedMirrorRun), "Mirror · colab-a100 · Disconnected");

  const finishedMirrorRun = {
    mirror: {
      state: "finished",
      connected: false,
      remote_host: "colab-l4",
      checkpoints_mirrored: 0,
    },
  };
  assert.deepEqual(formatMirrorPill(finishedMirrorRun), {
    text: "Mirror · colab-l4 · Finished",
    title: "Mirrored from colab-l4 · Finished · 0 checkpoints mirrored",
    state: "finished",
  });
  assert.deepEqual(formatMirrorPill({ mirror: { state: "live", connected: true } }), {
    text: "Mirror · Live",
    title: "Mirrored run · Live",
    state: "live",
  });

  const noisyCompile =
    "torch.compile dynamo warning with memory reference: Traceback (most recent call last): " +
    'File "/opt/torch/_inductor/compile_fx.py", line 1024, in compile_fx ' +
    "x".repeat(220);
  const alerts = collectHealthAlerts({
    health_alerts: ["Mode collapse risk: diversity/ratio dropped to 0.12"],
    warnings: [
      "Interval evaluation of fid50k_train uses evaluation device cuda:1, which may be the training device cuda:1: the evaluator then shares that GPU with training and slows it down. Name a separate visible GPU to avoid that contention.",
      "Snapshot evaluator fid50k_train is sharing device cuda:0 with training (GPU contention)",
      "CUDA out of memory while allocating generator activations",
      "Unrelated benign configuration note",
      noisyCompile,
    ],
  });
  assert.deepEqual(alerts, [
    "Mode collapse risk: diversity/ratio dropped to 0.12",
    "CUDA out of memory while allocating generator activations",
  ]);
});

test("evaluation duration, mode label, and header pill format paused, parallel, external, and queued states", () => {
  assert.equal(formatEvalDuration(42), "42s");
  assert.equal(formatEvalDuration(125), "2m 05s");
  assert.equal(formatEvalDuration(3720), "1h 02m");
  assert.equal(formatEvalDuration(null), "");

  assert.equal(
    formatEvalModeLabel("pause", { configured: "auto", trainingPaused: true }),
    "Auto · paused training",
  );
  assert.equal(
    formatEvalModeLabel("parallel", { configured: "parallel", sharedGpu: true }),
    "Parallel (shared GPU)",
  );
  assert.equal(formatEvalModeLabel("external"), "External evaluator");

  assert.deepEqual(
    formatEvalHeaderPill({
      active_evaluations: [
        {
          metric_id: "fid50k_train",
          execution_mode: "pause",
          training_paused: true,
          phase: "evaluating",
          progress: 0.43,
          eta_seconds: 90,
          device: "cuda:1",
        },
      ],
      evaluation_schedule: {
        dinov2_fd: { status: "pending", queued: true, queued_step: 7500 },
      },
    }),
    {
      text: "Evaluating fid50k_train · 43% · training paused · ETA 1m 30s · +1 more",
      mode: "pause",
    },
  );

  assert.deepEqual(
    formatEvalHeaderPill({
      active_evaluations: [
        {
          metric_id: "dinov2_fd",
          execution_mode: "external",
          phase: "finalizing",
          hostname: "eval-node-02",
        },
      ],
    }),
    {
      text: "Evaluating dinov2_fd · finalizing · external · eval-node-02",
      mode: "external",
    },
  );

  assert.deepEqual(
    formatEvalHeaderPill({
      evaluation_schedule: {
        fid50k_train: { status: "pending", queued: true, queued_step: 5000 },
      },
    }),
    { text: "1 eval queued", mode: "queued" },
  );

  assert.deepEqual(formatEvalHeaderPill({}), { text: "", mode: "" });
});

test("federated swarm catalog group, presetMetrics('swarm'), and quarantined worker health alerts", () => {
  assert.ok(PRESET_NAMES.includes("swarm"));

  const fedCatalog = {
    ...STANDARD_GAN_CATALOG,
    "federated/version": { kind: "scalar", label: "Federated master version" },
    "federated/syncs": { kind: "scalar", label: "Federated worker syncs" },
    "federated/effective_steps": { kind: "scalar", label: "Federated effective steps" },
    "federated/merged_worker_steps": { kind: "scalar", label: "Federated merged worker steps" },
    "federated/active_workers": { kind: "scalar", label: "Federated active workers" },
    "federated/staleness": { kind: "scalar", label: "Federated merge staleness" },
    "federated/wire_mb_in": { kind: "scalar", label: "Federated wire MB received" },
    "federated/wire_mb_out": { kind: "scalar", label: "Federated wire MB sent" },
    "federated/rejected": { kind: "scalar", label: "Federated rejected syncs" },
    "federated/total_gpus": { kind: "scalar", label: "Federated active GPUs" },
    "federated/effective_steps_per_second": { kind: "scalar", label: "Federated effective steps/s" },
    "federated/speedup_ratio": { kind: "scalar", label: "Federated speedup vs master" },
    "federated/delta_norm": { kind: "scalar", label: "Federated latest delta L2 norm" },
    "federated/delta_norm_median": { kind: "scalar", label: "Federated rolling delta norm median" },
    "federated/queue_depth": { kind: "scalar", label: "Federated pending sync queue" },
    "federated/workers_dropped": { kind: "scalar", label: "Federated dropped workers" },
    "federated/workers_quarantined": { kind: "scalar", label: "Federated quarantined workers" },
    "federated/mean_worker_rtt_ms": { kind: "scalar", label: "Federated mean worker RTT" },
  };

  // Non-federated catalogs omit the swarm group and return [] for the swarm preset
  assert.equal(
    groupCatalogMetrics(STANDARD_GAN_CATALOG).some((g) => g.key === "swarm"),
    false,
  );
  assert.deepEqual(presetMetrics("swarm", STANDARD_GAN_CATALOG), []);

  // Federated catalogs classify all federated/* metrics under the swarm group
  const groups = groupCatalogMetrics(fedCatalog);
  const swarmGroup = groups.find((g) => g.key === "swarm");
  assert.ok(swarmGroup);
  assert.equal(swarmGroup.title, "Federated Swarm");
  assert.equal(swarmGroup.defaultOpen, false);
  assert.equal(swarmGroup.metrics.length, 18);
  assert.ok(swarmGroup.metrics.every((m) => m.id.startsWith("federated/")));

  assert.deepEqual(presetMetrics("swarm", fedCatalog), [
    "federated/active_workers",
    "federated/effective_steps_per_second",
    "federated/speedup_ratio",
    "federated/staleness",
    "federated/delta_norm",
    "federated/rejected",
    "federated/total_gpus",
    "federated/queue_depth",
  ]);

  // Quarantined workers surface in collectHealthAlerts
  const alertsOne = collectHealthAlerts({ federated: { quarantined_workers: 1 } });
  assert.equal(alertsOne.length, 1);
  assert.match(alertsOne[0], /1 federated worker quarantined/i);

  const alertsTwo = collectHealthAlerts({ federated: { quarantined_workers: 2 } });
  assert.equal(alertsTwo.length, 1);
  assert.match(alertsTwo[0], /2 federated workers quarantined/i);

  assert.deepEqual(collectHealthAlerts({ federated: { quarantined_workers: 0 } }), []);
});

test("swarm event markers, scatter/speed chart options, and chartOptions markLine overlays", () => {
  assert.deepEqual(SWARM_MARKER_MODES, ["off", "churn", "all"]);

  const events = mergeSwarmEvents(
    [
      { ts: 100, step: 50, kind: "worker_joined", worker_id: "w1", worker_label: "rig-4090" },
      { ts: 110, step: 100, kind: "sync_merged", worker_id: "w1", worker_label: "rig-4090", delta_norm: 0.85, staleness: 1 },
    ],
    [
      { ts: 110, step: 100, kind: "sync_merged", worker_id: "w1", worker_label: "rig-4090", delta_norm: 0.85, staleness: 1 },
      { ts: 120, step: 140, kind: "sync_rejected", worker_id: "w2", worker_label: "rig-l4", delta_norm: 4.7, staleness: 3, reason: "outlier" },
      { ts: 130, step: 180, kind: "worker_dropped", worker_id: "w2", worker_label: "rig-l4" },
      { ts: 140, step: 220, kind: "worker_quarantined", worker_id: "w2", worker_label: "rig-l4" },
    ],
  );
  assert.equal(events.length, 5);

  assert.deepEqual(buildSwarmMarkLines(events, "off"), []);

  const churnLines = buildSwarmMarkLines(events, "churn", { minStep: 0, maxStep: 250 });
  assert.equal(churnLines.length, 4);
  assert.equal(churnLines[0].xAxis, 50);
  assert.equal(churnLines[0].lineStyle.color, palette.live);
  assert.equal(churnLines[1].xAxis, 140);
  assert.equal(churnLines[1].lineStyle.color, palette.danger);
  assert.equal(churnLines[2].xAxis, 180);
  assert.equal(churnLines[2].lineStyle.color, palette.warn);

  const allLines = buildSwarmMarkLines(events, "all", { minStep: 0, maxStep: 250 });
  assert.equal(allLines.length, 5);

  const rangedLines = buildSwarmMarkLines(events, "churn", { minStep: 100, maxStep: 200 });
  assert.deepEqual(rangedLines.map((l) => l.xAxis), [140, 180]);

  // chartOptions overlays do not mutate caller series and support symlog + markLines
  const baseSeries = [{ name: "G loss", type: "line", data: [[0, 1.0], [100, 0.8], [200, 0.6]] }];
  const snapshot = structuredClone(baseSeries);
  const overlaid = chartOptions(baseSeries, true, { markLines: churnLines });
  assert.deepEqual(baseSeries, snapshot);
  assert.equal(overlaid.series[0].markLine.data.length, 4);
  assert.equal(overlaid.tooltip.formatter({ data: { tooltipText: "Step 50 · worker joined" } }), "Step 50 · worker joined");

  // Delta-norm scatter chart includes per-worker accepted series, red × rejected series, and guard lines
  const scatter = buildDeltaScatterOption(
    events,
    { median_norm: 0.8, mad_sigma: 0.12, soft_threshold: 2.0, reject_threshold: 3.5 },
    [{ worker_id: "w1", label: "rig-4090" }],
  );
  assert.equal(scatter.series.length, 2);
  assert.equal(scatter.series[0].name, "rig-4090");
  assert.equal(scatter.series[1].name, "Rejected sync");
  assert.equal(scatter.series[0].markLine.data.length, 3);

  // Worker speed & staleness view includes Master + workers (including numeric worker_ids from master.py)
  const speedOpt = buildWorkerSpeedStalenessOption(
    [
      { worker_id: "w1", label: "rig-4090", state: "training", local_steps_per_second: 2.5, mean_staleness: 1.2 },
      { worker_id: 2, state: "training", local_steps_per_second: 1.9, mean_staleness: 0.8 },
    ],
    { hostname: "master", steps_per_second: 1.4, gpu_name: "NVIDIA RTX A6000", gpu_count: 2 },
  );
  assert.deepEqual(speedOpt.xAxis.data, ["Master", "rig-4090", "worker-2"]);
  assert.equal(speedOpt.series.length, 2);
  assert.equal(speedOpt.series[0].data[0].value, 1.4);
  assert.equal(speedOpt.series[1].data[1], 1.2);
  assert.equal(speedOpt.series[1].data[2], 0.8);

  const numericLines = buildSwarmMarkLines(
    [{ ts: 200, step: 300, kind: "worker_joined", worker_id: 7 }],
    "churn",
    { minStep: 0, maxStep: 400 },
  );
  assert.equal(numericLines.length, 1);
  assert.match(numericLines[0].tooltipText, /worker-7/);
});

test("swarm delta-norm scatter, markers, and worker roster normalize raw norms by sqrt(local_steps)", () => {
  assert.equal(stepNormalizeDeltaNorm(6.35, 100), 0.635);
  assert.equal(stepNormalizeDeltaNorm(3.0, 25), 0.6);
  assert.equal(stepNormalizeDeltaNorm(12.0, 400), 0.6);
  assert.equal(stepNormalizeDeltaNorm(0.85, null), 0.85);
  assert.equal(stepNormalizeDeltaNorm(-1, 100), null);

  // Explicit step_delta_norm takes precedence; otherwise normalize raw delta_norm by sqrt(local_steps)
  assert.equal(
    resolveEventStepDeltaNorm({ delta_norm: 6.35, local_steps: 100 }),
    0.635,
  );
  assert.equal(
    resolveEventStepDeltaNorm({ delta_norm: 6.35, local_steps: 100, step_delta_norm: 0.7 }),
    0.7,
  );

  // Healthy syncs on sync_every=100 (raw ~6.35 -> 0.635/sqrt(step)) plot well below guard lines (median=0.635, soft=2.97, reject=5.74)
  const guard = { median_norm: 0.635, mad_sigma: 0.44, soft_threshold: 2.97, reject_threshold: 5.74 };
  const swarmEvents = [
    { ts: 100, step: 300, kind: "sync_merged", worker_id: 1, worker_label: "gpu-1", local_steps: 100, delta_norm: 6.35, staleness: 1, rtt_ms: 12.4 },
    { ts: 110, step: 350, kind: "sync_merged", worker_id: 2, worker_label: "fast-25", local_steps: 25, delta_norm: 3.0, staleness: 0 },
    { ts: 120, step: 400, kind: "sync_merged", worker_id: 3, worker_label: "deep-400", local_steps: 400, delta_norm: 12.0, staleness: 2 },
    { ts: 130, step: 450, kind: "sync_rejected", worker_id: 4, worker_label: "bad-100", local_steps: 100, delta_norm: 60.0, staleness: 1, reason: "delta_norm_outlier:all" },
  ];
  const scatter = buildDeltaScatterOption(swarmEvents, guard, []);
  const gpu1Point = scatter.series.find((s) => s.name === "gpu-1").data[0];
  const fastPoint = scatter.series.find((s) => s.name === "fast-25").data[0];
  const deepPoint = scatter.series.find((s) => s.name === "deep-400").data[0];
  const badPoint = scatter.series.find((s) => s.name === "Rejected sync").data[0];

  assert.equal(gpu1Point.value[1], 0.635);
  assert.ok(gpu1Point.value[1] < guard.soft_threshold && gpu1Point.value[1] < guard.reject_threshold);
  assert.equal(fastPoint.value[1], 0.6);
  assert.equal(deepPoint.value[1], 0.6);
  assert.equal(badPoint.value[1], 6.0);
  assert.ok(badPoint.value[1] >= guard.reject_threshold);

  // Tooltip shows step-normalized norm AND raw delta norm with local_steps context
  const tip = scatter.tooltip.formatter({ data: gpu1Point });
  assert.match(tip, /Δ-norm \(\/√step\): 0\.635/);
  assert.match(tip, /Raw Δ-norm \(100 steps\): 6\.350/);
  assert.match(tip, /Local steps: 100/);

  // Event markers also display step-normalized norm alongside raw norm
  const allMarkers = buildSwarmMarkLines(swarmEvents, "all", { minStep: 0, maxStep: 500 });
  assert.match(allMarkers[0].tooltipText, /Δ\/√s=0\.635 \(raw 6\.350\)/);

  // Worker resolution prefers explicit last_step_delta_norm, then last_local_steps, then latest event local_steps, then round_target_steps, then defaultSyncSteps
  const latestMap = new Map([[2, 25]]);
  assert.deepEqual(
    resolveWorkerStepDeltaNorm(
      { worker_id: 1, last_delta_norm: 6.35, last_local_steps: 100, round_target_steps: 200 },
      { latestLocalStepsByWorker: latestMap, defaultSyncSteps: 50 },
    ),
    { norm: 0.635, rawNorm: 6.35, localSteps: 100 },
  );
  assert.deepEqual(
    resolveWorkerStepDeltaNorm(
      { worker_id: 2, last_delta_norm: 3.0, round_target_steps: 100 },
      { latestLocalStepsByWorker: latestMap, defaultSyncSteps: 100 },
    ),
    { norm: 0.6, rawNorm: 3.0, localSteps: 25 },
  );
  assert.deepEqual(
    resolveWorkerStepDeltaNorm(
      { worker_id: 9, last_delta_norm: 6.35, round_target_steps: 100 },
      { latestLocalStepsByWorker: latestMap, defaultSyncSteps: 50 },
    ),
    { norm: 0.635, rawNorm: 6.35, localSteps: 100 },
  );
  assert.deepEqual(
    resolveWorkerStepDeltaNorm(
      { worker_id: 10, last_delta_norm: 6.35, last_step_delta_norm: 0.635, last_local_steps: 100 },
      {},
    ),
    { norm: 0.635, rawNorm: 6.35, localSteps: 100 },
  );
});
