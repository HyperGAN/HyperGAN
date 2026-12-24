// Metric presets, FoldliteDB pinned-loss view selection, URL view-state
// persistence, and run header/health formatting helpers for the Show page.

export const MAX_CHART_SERIES = 8;
export const PINNED_HEADLINE_METRICS = ["loss/g_total", "loss/d_total"];
export const VALID_SCALES = ["linear", "symlog"];
export const VALID_SMOOTHING = ["0", "0.2", "0.5"];
export const PRESET_NAMES = ["defaults", "losses", "health", "diversity", "swarm"];

export function isScalarTrainingMetric(definition) {
  if (!definition || typeof definition !== "object") return false;
  if (definition.scope === "snapshot") return false;
  return definition.kind === undefined || definition.kind === "scalar";
}

export function defaultMetrics(catalogMetrics = {}) {
  const metrics = catalogMetrics || {};
  const has = (id) => isScalarTrainingMetric(metrics[id]);
  const criticSlot = has("critic/accuracy") ? "critic/accuracy" : "critic/margin";
  const fourthSlot = has("diversity/ratio")
    ? "diversity/ratio"
    : "loss/gradient_penalty";
  const preferred = [
    "loss/g_total",
    "loss/d_total",
    criticSlot,
    fourthSlot,
  ];
  return preferred.filter(has).slice(0, MAX_CHART_SERIES);
}

const CORE_METRIC_ORDER = [
  "loss/g_total",
  "loss/d_total",
  "loss/gradient_penalty",
  "loss/prior_regularizer",
  "critic/accuracy",
  "critic/margin",
  "diversity/ratio",
];
const CORE_METRIC_SET = new Set(CORE_METRIC_ORDER);

const CATALOG_GROUP_DEFS = [
  { key: "core", title: "Core", defaultOpen: true },
  { key: "losses", title: "Losses", defaultOpen: false },
  { key: "diagnostics", title: "Critic & Gradients", defaultOpen: false },
  { key: "diversity", title: "Diversity", defaultOpen: false },
  { key: "per_critic", title: "Per-critic", defaultOpen: false },
  { key: "swarm", title: "Federated Swarm", defaultOpen: false },
  { key: "runtime", title: "Runtime & Progress", defaultOpen: false },
];

const RUNTIME_PREFIXES = ["optimizer/", "timing/", "throughput/", "progress/"];

function compareMetricIds(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function isPerCriticMetric(id) {
  if (id.startsWith("loss/critics/")) return true;
  return id.startsWith("critic/") && id.split("/").length >= 3;
}

function classifyCatalogGroup(id) {
  if (CORE_METRIC_SET.has(id) || id.startsWith("loss/objectives/")) {
    return "core";
  }
  if (isPerCriticMetric(id)) {
    return "per_critic";
  }
  if (id.startsWith("loss/")) {
    return "losses";
  }
  if (
    id.startsWith("critic/") ||
    id.startsWith("grad_norm/") ||
    id.startsWith("gradients/") ||
    id.startsWith("health/") ||
    id.startsWith("prior/")
  ) {
    return "diagnostics";
  }
  if (id.startsWith("diversity/")) {
    return "diversity";
  }
  if (id.startsWith("federated/")) {
    return "swarm";
  }
  return "runtime";
}

export function groupCatalogMetrics(catalogMetrics = {}) {
  const metrics = catalogMetrics || {};
  const buckets = new Map(CATALOG_GROUP_DEFS.map((def) => [def.key, []]));

  for (const [id, definition] of Object.entries(metrics)) {
    if (!isScalarTrainingMetric(definition)) continue;
    buckets.get(classifyCatalogGroup(id)).push({ id, definition });
  }

  const coreRank = new Map(CORE_METRIC_ORDER.map((id, idx) => [id, idx]));
  buckets.get("core").sort((a, b) => {
    const ra = coreRank.has(a.id) ? coreRank.get(a.id) : CORE_METRIC_ORDER.length;
    const rb = coreRank.has(b.id) ? coreRank.get(b.id) : CORE_METRIC_ORDER.length;
    return ra - rb || compareMetricIds(a.id, b.id);
  });

  for (const key of ["losses", "diagnostics", "diversity", "per_critic", "swarm"]) {
    buckets.get(key).sort((a, b) => compareMetricIds(a.id, b.id));
  }

  const runtimeRank = (id) => {
    const idx = RUNTIME_PREFIXES.findIndex((prefix) => id.startsWith(prefix));
    return idx === -1 ? RUNTIME_PREFIXES.length : idx;
  };
  buckets.get("runtime").sort(
    (a, b) => runtimeRank(a.id) - runtimeRank(b.id) || compareMetricIds(a.id, b.id),
  );

  return CATALOG_GROUP_DEFS.filter((def) => buckets.get(def.key).length > 0).map(
    (def) => ({
      ...def,
      metrics: buckets.get(def.key),
    }),
  );
}

export function presetMetrics(presetName, catalogMetrics = {}) {
  const metrics = catalogMetrics || {};
  const allIds = Object.keys(metrics).filter((id) =>
    isScalarTrainingMetric(metrics[id]),
  );
  const has = (id) => isScalarTrainingMetric(metrics[id]);
  const pick = (candidates) =>
    [...new Set(candidates.filter(has))].slice(0, MAX_CHART_SERIES);

  const perCriticTotals = allIds.filter((id) =>
    /^loss\/critics\/[^/]+\/d_total$/.test(id),
  );
  const perCriticMargins = allIds.filter((id) =>
    /^critic\/[^/]+\/margin$/.test(id),
  );
  const multiCritic = perCriticTotals.length > 1 || perCriticMargins.length > 1;

  switch (presetName) {
    case "defaults":
      return defaultMetrics(metrics);
    case "losses": {
      const priority = multiCritic
        ? [
            "loss/g_total",
            "loss/d_total",
            ...perCriticTotals,
            "loss/gradient_penalty",
            "loss/prior_regularizer",
            "loss/g_adversarial",
            "loss/d_adversarial",
            ...perCriticMargins,
            "critic/accuracy",
            "critic/margin",
          ]
        : [
            "loss/g_total",
            "loss/d_total",
            "loss/gradient_penalty",
            "loss/prior_regularizer",
            "loss/g_adversarial",
            "loss/d_adversarial",
            "critic/accuracy",
            "critic/margin",
          ];
      const matching = allIds.filter(
        (id) => id.startsWith("loss/") || id.startsWith("critic/"),
      );
      return pick([...priority, ...matching]);
    }
    case "health": {
      const gradAndHealth = allIds.filter(
        (id) =>
          id.startsWith("gradients/") ||
          id.startsWith("grad_norm/") ||
          id.startsWith("health/"),
      );
      const critic = multiCritic
        ? [
            ...perCriticMargins,
            "critic/accuracy",
            "critic/margin",
            ...allIds.filter((id) => id.startsWith("critic/")),
          ]
        : [
            "critic/accuracy",
            "critic/margin",
            ...allIds.filter((id) => id.startsWith("critic/")),
          ];
      return pick([
        "grad_norm/generator",
        "grad_norm/critic",
        "grad_norm/prior",
        ...gradAndHealth,
        "loss/gradient_penalty",
        ...critic,
      ]);
    }
    case "diversity": {
      const priority = [
        "diversity/generated_rms",
        "diversity/reference_rms",
        "diversity/ratio",
        "diversity/pooled4_generated_rms",
        "diversity/pooled4_reference_rms",
        "diversity/pooled4_ratio",
      ];
      const matching = allIds.filter((id) => id.startsWith("diversity/"));
      return pick([...priority, ...matching]);
    }
    case "swarm": {
      const priority = [
        "federated/active_workers",
        "federated/effective_steps_per_second",
        "federated/speedup_ratio",
        "federated/staleness",
        "federated/delta_norm",
        "federated/rejected",
        "federated/total_gpus",
        "federated/queue_depth",
      ];
      const matching = allIds.filter((id) => id.startsWith("federated/"));
      return pick([...priority, ...matching]);
    }
    case "clear":
    case "none":
      return [];
    default:
      return defaultMetrics(metrics);
  }
}

export function sameMetricSet(a, b) {
  const setA = a instanceof Set ? a : new Set(a);
  const setB = b instanceof Set ? b : new Set(b);
  if (setA.size !== setB.size) return false;
  for (const item of setA) {
    if (!setB.has(item)) return false;
  }
  return true;
}

export function reducedSelection(selected, catalogMetrics = {}) {
  const list = [...(selected || [])];
  if (list.length === 0) return [];
  const metrics = catalogMetrics || {};
  const pinned = PINNED_HEADLINE_METRICS.filter((id) =>
    isScalarTrainingMetric(metrics[id]),
  );
  return [...new Set([...list, ...pinned])];
}

function parseStepBound(raw) {
  if (raw === null || raw === undefined || raw === "") return null;
  const trimmed = String(raw).trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const value = Number(trimmed);
  return Number.isSafeInteger(value) && value >= 0 ? value : null;
}

export function parseViewQuery(searchString, catalogMetrics = {}) {
  const params = new URLSearchParams(searchString || "");
  const metrics = catalogMetrics || {};
  const scaleRaw = params.get("scale");
  const scale = VALID_SCALES.includes(scaleRaw) ? scaleRaw : "linear";
  const smoothRaw = params.get("smooth");
  const smooth = VALID_SMOOTHING.includes(smoothRaw) ? smoothRaw : "0";

  let stepFrom = parseStepBound(params.get("from"));
  let stepTo = parseStepBound(params.get("to"));
  if (stepFrom !== null && stepTo !== null && stepFrom > stepTo) {
    stepFrom = null;
    stepTo = null;
  }

  let selected;
  if (!params.has("metrics")) {
    selected = defaultMetrics(metrics);
  } else {
    const raw = (params.get("metrics") || "").trim();
    if (!raw || raw === "none") {
      selected = [];
    } else {
      const valid = [
        ...new Set(
          raw
            .split(",")
            .map((id) => id.trim())
            .filter((id) => id && isScalarTrainingMetric(metrics[id])),
        ),
      ].slice(0, MAX_CHART_SERIES);
      selected = valid.length > 0 ? valid : defaultMetrics(metrics);
    }
  }

  return { selected, scale, smooth, stepFrom, stepTo };
}

export function buildViewSearch(
  { selected = [], scale = "linear", smooth = "0", stepFrom = null, stepTo = null },
  catalogMetrics = {},
) {
  const params = new URLSearchParams();
  const list = [...selected];
  const defaults = defaultMetrics(catalogMetrics);
  if (!sameMetricSet(list, defaults)) {
    params.set("metrics", list.join(","));
  }
  if (VALID_SCALES.includes(scale) && scale !== "linear") {
    params.set("scale", scale);
  }
  if (VALID_SMOOTHING.includes(smooth) && smooth !== "0") {
    params.set("smooth", smooth);
  }
  if (Number.isSafeInteger(stepFrom) && stepFrom >= 0) {
    params.set("from", String(stepFrom));
  }
  if (Number.isSafeInteger(stepTo) && stepTo >= 0) {
    params.set("to", String(stepTo));
  }
  const encoded = params.toString();
  return encoded ? `?${encoded}` : "";
}

export function deduplicatedTopologyParts(topology) {
  if (!topology || typeof topology !== "object") return [];
  const label = typeof topology.label === "string" ? topology.label.trim() : "";
  const detail = typeof topology.detail === "string" ? topology.detail.trim() : "";
  const parts = [];
  if (label) parts.push(label);
  if (detail && detail.toLowerCase() !== label.toLowerCase()) parts.push(detail);
  return parts;
}

export function formatTopologyPill(topology) {
  return deduplicatedTopologyParts(topology).join(" · ");
}

export function formatBatchPill(run) {
  if (!run || typeof run !== "object") return "";
  const label = typeof run.batch_label === "string" ? run.batch_label.trim() : "";
  const detail = typeof run.batch_detail === "string" ? run.batch_detail.trim() : "";
  return [label, detail].filter(Boolean).join(" · ");
}

function formatMirrorStateLabel(mirror) {
  const raw = typeof mirror.state === "string" ? mirror.state.trim().toLowerCase() : "";
  if (raw === "live" || (!raw && mirror.connected === true)) {
    return { key: "live", label: "Live" };
  }
  if (raw === "disconnected" || (!raw && mirror.connected === false)) {
    return { key: "disconnected", label: "Disconnected" };
  }
  if (raw === "finished") {
    return { key: "finished", label: "Finished" };
  }
  if (raw) {
    return { key: raw, label: raw.charAt(0).toUpperCase() + raw.slice(1) };
  }
  return { key: "disconnected", label: "Disconnected" };
}

export function formatMirrorPill(run) {
  if (!run || typeof run !== "object" || !run.mirror || typeof run.mirror !== "object") {
    return { text: "", title: "", state: "" };
  }
  const mirror = run.mirror;
  const { key, label } = formatMirrorStateLabel(mirror);
  const host =
    (typeof mirror.remote_host === "string" && mirror.remote_host.trim()) ||
    (typeof run.hostname === "string" && run.hostname.trim()) ||
    "";
  const text = host ? `Mirror · ${host} · ${label}` : `Mirror · ${label}`;
  const tipParts = [host ? `Mirrored from ${host}` : "Mirrored run", label];
  if (typeof mirror.last_sync_at === "string" && mirror.last_sync_at.trim()) {
    tipParts.push(`Last sync: ${mirror.last_sync_at.trim()}`);
  }
  if (Number.isInteger(mirror.checkpoints_mirrored) && mirror.checkpoints_mirrored >= 0) {
    const n = mirror.checkpoints_mirrored;
    tipParts.push(`${n} checkpoint${n === 1 ? "" : "s"} mirrored`);
  }
  return { text, title: tipParts.join(" · "), state: key };
}

export function formatHostPill(run) {
  if (!run || typeof run !== "object") return "";
  const mirrorPill = formatMirrorPill(run);
  if (mirrorPill.text) return mirrorPill.text;
  const host = typeof run.hostname === "string" ? run.hostname.trim() : "";
  if (!host) return "";
  return `${run.remote ? "Remote · " : ""}${host}`;
}

const ACTIONABLE_WARNING_RE =
  /collapse|\bnan\b|\binf\b|diverg|out of memory|\boom\b|memory(?:\s+exhaust|\s+error|\s+limit|\s+pressure)/i;
const EVAL_PLACEMENT_WARNING_RE =
  /interval evaluation of .+ uses evaluation device|snapshot evaluator .+ sharing device|shares that gpu with training|name a separate visible gpu/i;
const NOISY_TRACEBACK_RE =
  /torch\.compile|torch\._dynamo|torch\._inductor|inductor|dynamo|traceback \(most recent call last\)|File ".*", line \d+/i;

export function formatEvalDuration(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "";
  const total = Math.round(seconds);
  if (total < 60) return `${total}s`;
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  return `${m}m ${String(s).padStart(2, "0")}s`;
}

export function formatEvalModeLabel(mode, { configured, sharedGpu, trainingPaused } = {}) {
  const effective = mode || (trainingPaused ? "pause" : null);
  if (effective === "pause") {
    return configured === "auto" ? "Auto · paused training" : "Paused training";
  }
  if (effective === "parallel") {
    const base = configured === "auto" ? "Auto · parallel" : "Parallel";
    return sharedGpu ? `${base} (shared GPU)` : base;
  }
  if (effective === "external") return "External evaluator";
  return "";
}

export function formatEvalHeaderPill(run) {
  if (!run || typeof run !== "object") return { text: "", mode: "" };
  const active = Array.isArray(run.active_evaluations) ? run.active_evaluations : [];
  const schedule = run.evaluation_schedule && typeof run.evaluation_schedule === "object"
    ? Object.entries(run.evaluation_schedule)
    : [];
  let primary = active[0] || null;
  if (!primary) {
    const runningEntry = schedule.find(([, entry]) => entry && entry.status === "running");
    if (runningEntry) primary = { metric_id: runningEntry[0], ...runningEntry[1] };
  }
  const queuedCount = schedule.filter(
    ([, entry]) => entry && (entry.queued || (entry.status === "pending" && Number.isSafeInteger(entry.queued_step))),
  ).length;
  if (!primary) {
    if (queuedCount > 0) {
      return { text: `${queuedCount} eval${queuedCount === 1 ? "" : "s"} queued`, mode: "queued" };
    }
    return { text: "", mode: "" };
  }
  const name = primary.metric_id || "evaluation";
  const parts = [`Evaluating ${name}`];
  if (typeof primary.progress === "number" && Number.isFinite(primary.progress) && primary.phase === "evaluating") {
    parts.push(`${Math.round(primary.progress * 100)}%`);
  } else if (primary.phase === "finalizing") {
    parts.push("finalizing");
  } else if (primary.phase === "snapshotting") {
    parts.push("snapshotting");
  }
  const mode = primary.execution_mode || (primary.training_paused ? "pause" : "parallel");
  if (mode === "pause" || primary.training_paused) {
    parts.push("training paused");
  } else if (mode === "external") {
    parts.push(primary.hostname ? `external · ${primary.hostname}` : "external");
  } else {
    parts.push(primary.device ? `parallel · ${primary.device}` : "parallel");
  }
  const eta = formatEvalDuration(primary.eta_seconds);
  if (eta && primary.phase === "evaluating") parts.push(`ETA ${eta}`);
  const extra = Math.max(0, active.length - 1) + queuedCount;
  if (extra > 0) parts.push(`+${extra} more`);
  return { text: parts.join(" · "), mode: mode === "pause" || primary.training_paused ? "pause" : mode };
}

export function collectHealthAlerts(run) {
  if (!run || typeof run !== "object") return [];
  const seen = new Set();
  const result = [];
  const push = (raw) => {
    const clean = String(raw ?? "").replace(/\s+/g, " ").trim();
    if (!clean || seen.has(clean)) return;
    if (EVAL_PLACEMENT_WARNING_RE.test(clean)) return;
    seen.add(clean);
    result.push(clean);
  };
  if (Array.isArray(run.health_alerts)) {
    for (const item of run.health_alerts) {
      if (typeof item === "string") push(item);
    }
  }
  const quarantined = run.federated?.quarantined_workers;
  if (typeof quarantined === "number" && Number.isFinite(quarantined) && quarantined > 0) {
    const countInt = Math.trunc(quarantined);
    push(
      `${countInt} federated ${countInt === 1 ? "worker" : "workers"} quarantined after repeated rejected syncs`,
    );
  }
  if (Array.isArray(run.warnings)) {
    for (const warning of run.warnings) {
      if (typeof warning !== "string") continue;
      if (warning.length > 240 && NOISY_TRACEBACK_RE.test(warning)) continue;
      const clean = warning.replace(/\s+/g, " ").trim();
      if (EVAL_PLACEMENT_WARNING_RE.test(clean)) continue;
      if (clean.length > 240 && !ACTIONABLE_WARNING_RE.test(clean.slice(0, 240))) continue;
      if (ACTIONABLE_WARNING_RE.test(clean)) {
        push(clean.length > 240 ? `${clean.slice(0, 240)}…` : clean);
      }
    }
  }
  return result;
}
