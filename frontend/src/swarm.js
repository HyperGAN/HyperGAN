// Federated Swarm Observatory panel, live worker roster, inline analytics
// charts (delta-norm scatter + worker speed/staleness), and chart event markers.
import { chartColors, init, palette } from "./chart.js";

export const SWARM_MARKER_MODES = ["off", "churn", "all"];

const ACTIVE_WORKER_STATES = new Set(["warmup", "training", "syncing", "stale"]);

const finite = (value) => typeof value === "number" && Number.isFinite(value);
const fmtInt = (value) => (finite(value) ? Math.trunc(value).toLocaleString() : "—");
const fmtRate = (value) => {
  if (!finite(value) || value < 0) return "—";
  return value >= 10 ? value.toFixed(1) : value >= 1 ? value.toFixed(2) : Number(value.toPrecision(3)).toString();
};
const fmtNorm = (value) => {
  if (!finite(value) || value < 0) return "—";
  if (value >= 100) return value.toFixed(1);
  if (value >= 1) return value.toFixed(3);
  return Number(value.toPrecision(3)).toString();
};

export function stepNormalizeDeltaNorm(deltaNorm, localSteps) {
  if (!finite(deltaNorm) || deltaNorm < 0) return null;
  const steps = finite(localSteps) && localSteps >= 1 ? Math.trunc(localSteps) : 1;
  return deltaNorm / Math.sqrt(Math.max(1, steps));
}

export function resolveEventStepDeltaNorm(ev) {
  if (!ev || typeof ev !== "object") return null;
  if (finite(ev.step_delta_norm) && ev.step_delta_norm >= 0) return ev.step_delta_norm;
  return stepNormalizeDeltaNorm(ev.delta_norm, ev.local_steps);
}

function collectLatestSyncSteps(events = []) {
  const byWorker = new Map();
  let latest = null;
  for (const ev of Array.isArray(events) ? events : []) {
    if (!ev || typeof ev !== "object") continue;
    if (ev.kind !== "sync_merged" && ev.kind !== "sync_rejected") continue;
    const hasNorm =
      (finite(ev.step_delta_norm) && ev.step_delta_norm >= 0) ||
      (finite(ev.delta_norm) && ev.delta_norm >= 0);
    if (!hasNorm || !finite(ev.local_steps) || ev.local_steps < 1) continue;
    const steps = Math.trunc(ev.local_steps);
    latest = steps;
    if (ev.worker_id !== undefined && ev.worker_id !== null) {
      byWorker.set(ev.worker_id, steps);
    }
  }
  return { byWorker, latest };
}

export function resolveWorkerStepDeltaNorm(
  worker,
  { latestLocalStepsByWorker = null, defaultSyncSteps = null } = {},
) {
  if (!worker || typeof worker !== "object") {
    return { norm: null, rawNorm: null, localSteps: null };
  }
  const rawNorm = finite(worker.last_delta_norm) && worker.last_delta_norm >= 0 ? worker.last_delta_norm : null;
  const fromWorker =
    finite(worker.last_local_steps) && worker.last_local_steps >= 1 ? Math.trunc(worker.last_local_steps) : null;
  const fromEvents =
    latestLocalStepsByWorker && worker.worker_id !== undefined && worker.worker_id !== null
      ? (latestLocalStepsByWorker.get(worker.worker_id) ?? null)
      : null;
  const fromRound =
    finite(worker.round_target_steps) && worker.round_target_steps >= 1 ? Math.trunc(worker.round_target_steps) : null;
  const fromDefault = finite(defaultSyncSteps) && defaultSyncSteps >= 1 ? Math.trunc(defaultSyncSteps) : null;
  const localSteps = fromWorker ?? fromEvents ?? fromRound ?? fromDefault;

  if (finite(worker.last_step_delta_norm) && worker.last_step_delta_norm >= 0) {
    return { norm: worker.last_step_delta_norm, rawNorm, localSteps };
  }
  if (rawNorm === null) {
    return { norm: null, rawNorm: null, localSteps };
  }
  return {
    norm: stepNormalizeDeltaNorm(rawNorm, localSteps),
    rawNorm,
    localSteps,
  };
}
const fmtBytes = (bytes) => {
  if (!finite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
};
const fmtMegabytes = (bytes) => {
  if (!finite(bytes) || bytes < 0) return "—";
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};
const fmtAge = (seconds) => {
  if (!finite(seconds) || seconds < 0) return "—";
  if (seconds < 10) return `${seconds.toFixed(1)}s`;
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  if (mins < 60) return `${mins}m ${String(secs).padStart(2, "0")}s`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ${String(mins % 60).padStart(2, "0")}m`;
};
const brief = (value, limit = 64) => {
  const text = value === undefined || value === null ? "" : String(value).replace(/\s+/g, " ").trim();
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
};
const cleanGpu = (name) => {
  const text = brief(name, 48);
  return text.toUpperCase().startsWith("NVIDIA ") ? text.slice(7).trim() : text;
};
const formatWorkerId = (workerId) => {
  if (workerId === null || workerId === undefined || workerId === "") return "";
  return typeof workerId === "number" ? `worker-${workerId}` : brief(workerId, 24);
};
const workerDisplayName = (worker) =>
  brief(worker?.label || worker?.hostname || formatWorkerId(worker?.worker_id) || "worker", 28);

const node = (tag, text, className) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
};

const MARKER_STYLES = {
  worker_joined: { label: "Join", color: "live", width: 1.3, type: "dashed", priority: 2 },
  worker_rejoined: { label: "Rejoin", color: "live", width: 1.3, type: "dashed", priority: 2 },
  worker_dropped: { label: "Drop", color: "warn", width: 1.4, type: "dashed", priority: 2 },
  worker_deregistered: { label: "Leave", color: "warn", width: 1.2, type: "dashed", priority: 2 },
  phase_changed: { label: "Phase", color: "warn", width: 1.2, type: "dotted", priority: 2 },
  sync_rejected: { label: "Reject", color: "danger", width: 1.6, type: "solid", priority: 3 },
  worker_quarantined: { label: "Quarantine", color: "danger", width: 1.8, type: "solid", priority: 3 },
  sync_merged: { label: "Merge", color: "blue", opacity: 0.28, width: 1, type: "dotted", priority: 1 },
};

export function mergeSwarmEvents(existing = [], incoming = [], limit = 500) {
  const byKey = new Map();
  const ingest = (list) => {
    if (!Array.isArray(list)) return;
    for (const ev of list) {
      if (!ev || typeof ev !== "object" || typeof ev.kind !== "string") continue;
      const key = `${ev.ts ?? ""}|${ev.step ?? ""}|${ev.kind}|${ev.worker_id ?? ""}|${ev.master_version ?? ""}`;
      byKey.set(key, ev);
    }
  };
  ingest(existing);
  ingest(incoming);
  const merged = [...byKey.values()].sort((a, b) => {
    const sa = finite(a.step) ? a.step : 0;
    const sb = finite(b.step) ? b.step : 0;
    if (sa !== sb) return sa - sb;
    const ta = finite(a.ts) ? a.ts : 0;
    const tb = finite(b.ts) ? b.ts : 0;
    return ta - tb;
  });
  return merged.length > limit ? merged.slice(-limit) : merged;
}

export function buildSwarmMarkLines(
  events = [],
  mode = "churn",
  { minStep = null, maxStep = null, maxMarkers = 120 } = {},
) {
  if (mode === "off" || !Array.isArray(events) || !events.length) return [];
  const includeMerges = mode === "all";
  const selected = [];
  const seen = new Set();

  for (const ev of events) {
    if (!ev || typeof ev !== "object") continue;
    const kind = ev.kind;
    if (kind === "sync_merged" && !includeMerges) continue;
    const style = MARKER_STYLES[kind];
    if (!style) continue;
    const step = ev.step;
    if (!finite(step) || step < 0) continue;
    if (finite(minStep) && step < minStep) continue;
    if (finite(maxStep) && step > maxStep) continue;
    const dedupeKey = `${step}|${kind}|${ev.worker_id || ""}`;
    if (seen.has(dedupeKey)) continue;
    seen.add(dedupeKey);

    const who = brief(ev.worker_label || formatWorkerId(ev.worker_id) || "", 24);
    const shortName = who ? `${style.label} · ${who}` : style.label;
    const stepNorm = resolveEventStepDeltaNorm(ev);
    const normBit = finite(stepNorm)
      ? finite(ev.local_steps) && ev.local_steps > 1 && finite(ev.delta_norm)
        ? `Δ/√s=${fmtNorm(stepNorm)} (raw ${fmtNorm(ev.delta_norm)})`
        : `Δ=${fmtNorm(stepNorm)}`
      : null;
    const detailBits = [
      `Step ${fmtInt(step)}`,
      kind.replace(/_/g, " "),
      who || null,
      ev.gpu_name ? cleanGpu(ev.gpu_name) : null,
      normBit,
      finite(ev.staleness) ? `τ=${ev.staleness}` : null,
      ev.reason ? brief(ev.reason, 48) : null,
    ].filter(Boolean);

    selected.push({
      priority: style.priority,
      step,
      datum: {
        xAxis: step,
        name: shortName,
        tooltipText: detailBits.join(" · "),
        lineStyle: { color: palette[style.color], opacity: style.opacity ?? 1, width: style.width, type: style.type },
      },
    });
  }

  if (selected.length <= maxMarkers) {
    return selected.map((item) => item.datum);
  }
  // Keep higher-priority churn/anomaly events first, then most recent faint merge ticks.
  const churn = selected.filter((item) => item.priority >= 2).slice(-maxMarkers);
  const remaining = Math.max(0, maxMarkers - churn.length);
  const merges = remaining > 0 ? selected.filter((item) => item.priority < 2).slice(-remaining) : [];
  return [...churn, ...merges]
    .sort((a, b) => a.step - b.step)
    .map((item) => item.datum);
}

export function buildDeltaScatterOption(events = [], guard = {}, workers = []) {
  const workerLabels = new Map();
  for (const w of Array.isArray(workers) ? workers : []) {
    if (w && w.worker_id !== undefined && w.worker_id !== null) {
      workerLabels.set(w.worker_id, workerDisplayName(w));
    }
  }

  const acceptedByWorker = new Map();
  const rejectedPoints = [];
  let maxY = 0;

  for (const ev of Array.isArray(events) ? events : []) {
    if (!ev || typeof ev !== "object") continue;
    if (ev.kind !== "sync_merged" && ev.kind !== "sync_rejected") continue;
    const stepNorm = resolveEventStepDeltaNorm(ev);
    if (!finite(ev.step) || !finite(stepNorm) || stepNorm < 0) continue;
    maxY = Math.max(maxY, stepNorm);
    const label = brief(
      ev.worker_label || workerLabels.get(ev.worker_id) || formatWorkerId(ev.worker_id) || "worker",
      28,
    );
    const point = {
      value: [ev.step, stepNorm],
      rawDeltaNorm: finite(ev.delta_norm) && ev.delta_norm >= 0 ? ev.delta_norm : null,
      worker: label,
      kind: ev.kind,
      staleness: ev.staleness,
      localSteps: ev.local_steps,
      rttMs: ev.rtt_ms,
      reason: ev.reason,
    };
    if (ev.kind === "sync_rejected") {
      rejectedPoints.push(point);
    } else {
      if (!acceptedByWorker.has(label)) acceptedByWorker.set(label, []);
      acceptedByWorker.get(label).push(point);
    }
  }

  const series = [];
  let colorIdx = 0;
  for (const [label, pts] of acceptedByWorker.entries()) {
    series.push({
      name: label,
      type: "scatter",
      symbol: "circle",
      symbolSize: 8,
      animation: false,
      itemStyle: { color: chartColors[colorIdx++ % chartColors.length], opacity: 0.9 },
      data: pts,
    });
  }

  if (rejectedPoints.length) {
    series.push({
      name: "Rejected sync",
      type: "scatter",
      symbol: "path://M-5,-5 L5,5 M5,-5 L-5,5",
      symbolSize: 10,
      z: 10,
      animation: false,
      itemStyle: { color: palette.danger, borderColor: palette.danger, borderWidth: 2 },
      data: rejectedPoints,
    });
  }

  const guardLines = [];
  if (finite(guard?.median_norm) && guard.median_norm > 0) {
    maxY = Math.max(maxY, guard.median_norm);
    guardLines.push({
      yAxis: guard.median_norm,
      name: "Median",
      lineStyle: { color: palette.blue, type: "dashed", width: 1.3 },
      label: {
        show: true,
        position: "insideEndTop",
        formatter: `Median ${fmtNorm(guard.median_norm)}`,
        color: palette.blue,
        fontSize: 11,
      },
    });
  }
  if (finite(guard?.soft_threshold) && guard.soft_threshold > 0) {
    maxY = Math.max(maxY, guard.soft_threshold);
    guardLines.push({
      yAxis: guard.soft_threshold,
      name: "Soft clip",
      lineStyle: { color: palette.warn, type: "dotted", width: 1.2 },
      label: {
        show: true,
        position: "insideEndTop",
        formatter: `Soft ${fmtNorm(guard.soft_threshold)}`,
        color: palette.warn,
        fontSize: 11,
      },
    });
  }
  if (finite(guard?.reject_threshold) && guard.reject_threshold > 0) {
    maxY = Math.max(maxY, guard.reject_threshold);
    guardLines.push({
      yAxis: guard.reject_threshold,
      name: "Reject threshold",
      lineStyle: { color: palette.danger, type: "dashed", width: 1.5 },
      label: {
        show: true,
        position: "insideEndTop",
        formatter: `Reject ${fmtNorm(guard.reject_threshold)}`,
        color: palette.danger,
        fontSize: 11,
      },
    });
  }

  if (guardLines.length) {
    if (!series.length) {
      series.push({
        name: "Guard",
        type: "scatter",
        silent: true,
        animation: false,
        data: [],
      });
    }
    series[0] = {
      ...series[0],
      markLine: {
        symbol: ["none", "none"],
        silent: true,
        animation: false,
        data: guardLines,
      },
    };
  }

  let niceMax;
  if (maxY > 0) {
    const raw = maxY * 1.15;
    const mag = 10 ** Math.floor(Math.log10(raw));
    niceMax = Math.ceil(raw / (mag / 2)) * (mag / 2);
  }

  return {
    animation: false,
    color: chartColors,
    grid: { left: 54, right: 20, top: 44, bottom: 36 },
    textStyle: { fontFamily: '"IBM Plex Mono", monospace' },
    legend: {
      top: 4,
      left: 12,
      textStyle: { color: palette.muted, fontSize: 11 },
      itemWidth: 10,
      itemHeight: 8,
    },
    tooltip: {
      trigger: "item",
      renderMode: "richText",
      backgroundColor: palette.surface2,
      borderColor: palette.lineStrong,
      textStyle: { color: palette.ink, fontSize: 12 },
      formatter: (p) => {
        const d = p?.data;
        if (!d || !Array.isArray(d.value)) return p?.name || "";
        const lines = [
          `${d.worker} · Step ${fmtInt(d.value[0])}`,
          `Δ-norm (/√step): ${fmtNorm(d.value[1])}${d.kind === "sync_rejected" ? " (REJECTED)" : ""}`,
        ];
        if (finite(d.rawDeltaNorm) && finite(d.localSteps) && d.localSteps > 1) {
          lines.push(`Raw Δ-norm (${fmtInt(d.localSteps)} steps): ${fmtNorm(d.rawDeltaNorm)}`);
        }
        if (finite(d.staleness)) lines.push(`Staleness τ: ${d.staleness}`);
        if (finite(d.localSteps)) lines.push(`Local steps: ${fmtInt(d.localSteps)}`);
        if (finite(d.rttMs)) lines.push(`RTT: ${d.rttMs.toFixed(1)} ms`);
        if (d.reason) lines.push(`Reason: ${brief(d.reason, 60)}`);
        return lines.join("\n");
      },
    },
    xAxis: {
      type: "value",
      name: "step",
      nameLocation: "end",
      nameGap: 6,
      nameTextStyle: { color: palette.muted, fontSize: 11 },
      axisLabel: { color: palette.muted, fontSize: 11 },
      axisLine: { lineStyle: { color: palette.line } },
      splitLine: { show: false },
      axisTick: { show: false },
    },
    yAxis: {
      type: "value",
      min: 0,
      max: niceMax,
      axisLabel: { color: palette.muted, fontSize: 11 },
      splitLine: { lineStyle: { color: palette.line } },
      axisLine: { show: false },
    },
    series,
  };
}

export function buildWorkerSpeedStalenessOption(workers = [], master = {}) {
  const entries = [];
  if (master && (finite(master.steps_per_second) || master.hostname || master.gpu_name)) {
    entries.push({
      label: "Master",
      state: "master",
      gpu: master.gpu_name ? cleanGpu(master.gpu_name) : "",
      gpuCount: finite(master.gpu_count) ? master.gpu_count : null,
      speed: finite(master.steps_per_second) ? master.steps_per_second : 0,
      meanStaleness: null,
      lastStaleness: null,
      rttMs: null,
      color: palette.blue,
    });
  }

  const orderedWorkers = [...(Array.isArray(workers) ? workers : [])]
    .filter((w) => w && typeof w === "object")
    .sort((a, b) => {
      const aActive = ACTIVE_WORKER_STATES.has(String(a.state || "")) ? 0 : 1;
      const bActive = ACTIVE_WORKER_STATES.has(String(b.state || "")) ? 0 : 1;
      if (aActive !== bActive) return aActive - bActive;
      return (b.local_steps_per_second || 0) - (a.local_steps_per_second || 0);
    })
    .slice(0, 15);

  for (const w of orderedWorkers) {
    const st = String(w.state || "unknown");
    const color =
      st === "quarantined"
        ? palette.danger
        : st === "stale" || st === "dropped"
          ? palette.warn
          : st === "deregistered"
            ? palette.lineStrong
            : palette.accent;
    entries.push({
      label: brief(workerDisplayName(w), 16),
      fullName: workerDisplayName(w),
      state: st,
      gpu: w.gpu_name ? cleanGpu(w.gpu_name) : "",
      gpuCount: finite(w.gpu_count) ? w.gpu_count : null,
      speed: finite(w.local_steps_per_second) ? w.local_steps_per_second : 0,
      meanStaleness: finite(w.mean_staleness) ? w.mean_staleness : finite(w.last_staleness) ? w.last_staleness : null,
      lastStaleness: finite(w.last_staleness) ? w.last_staleness : null,
      rttMs: finite(w.rtt_ms_ema) ? w.rtt_ms_ema : null,
      gpuUtilPct: finite(w.gpu_util_pct) ? w.gpu_util_pct : null,
      syncStallMs: finite(w.sync_stall_ms_ema) ? w.sync_stall_ms_ema : null,
      transportProto: w.transport_proto ? String(w.transport_proto) : null,
      asyncOverlap: Boolean(w.async_overlap_enabled),
      color,
    });
  }

  const categories = entries.map((e) => e.label);
  return {
    animation: false,
    grid: { left: 48, right: 48, top: 48, bottom: 42 },
    textStyle: { fontFamily: '"IBM Plex Mono", monospace' },
    legend: {
      top: 4,
      left: 12,
      textStyle: { color: palette.muted, fontSize: 11 },
      itemWidth: 10,
      itemHeight: 8,
    },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow" },
      renderMode: "richText",
      backgroundColor: palette.surface2,
      borderColor: palette.lineStrong,
      textStyle: { color: palette.ink, fontSize: 12 },
      formatter: (params) => {
        const idx = Array.isArray(params) && params.length ? params[0].dataIndex : -1;
        const item = entries[idx];
        if (!item) return "";
        const lines = [`${item.fullName || item.label} (${item.state})`];
        if (item.gpu) lines.push(`Hardware: ${item.gpuCount > 1 ? `${item.gpuCount}× ` : ""}${item.gpu}`);
        lines.push(`Speed: ${fmtRate(item.speed)} it/s`);
        if (finite(item.meanStaleness)) {
          lines.push(
            `Staleness τ: ${item.meanStaleness.toFixed(2)} avg${finite(item.lastStaleness) ? ` (last ${item.lastStaleness})` : ""}`,
          );
        }
        if (finite(item.rttMs)) lines.push(`RTT: ${item.rttMs.toFixed(1)} ms`);
        if (finite(item.gpuUtilPct)) lines.push(`GPU util: ${item.gpuUtilPct.toFixed(1)}%`);
        if (finite(item.syncStallMs)) lines.push(`Sync stall: ${item.syncStallMs.toFixed(1)} ms`);
        if (item.transportProto) {
          lines.push(`Transport: ${item.transportProto.toUpperCase()}${item.asyncOverlap ? " (async)" : ""}`);
        }
        return lines.join("\n");
      },
    },
    xAxis: {
      type: "category",
      data: categories,
      axisLabel: { color: palette.muted, fontSize: 11, interval: 0, rotate: categories.length > 6 ? 18 : 0 },
      axisLine: { lineStyle: { color: palette.line } },
      axisTick: { show: false },
    },
    yAxis: [
      {
        type: "value",
        name: "it/s",
        nameGap: 8,
        min: 0,
        nameTextStyle: { color: palette.muted, fontSize: 11, align: "right" },
        axisLabel: { color: palette.muted, fontSize: 11 },
        splitLine: { lineStyle: { color: palette.line } },
        axisLine: { show: false },
      },
      {
        type: "value",
        name: "τ",
        nameGap: 8,
        min: 0,
        minInterval: 1,
        nameTextStyle: { color: palette.lilac, fontSize: 11, align: "left" },
        axisLabel: { color: palette.lilac, fontSize: 11 },
        splitLine: { show: false },
        axisLine: { show: false },
      },
    ],
    series: [
      {
        name: "Speed (it/s)",
        type: "bar",
        yAxisIndex: 0,
        barMaxWidth: 28,
        animation: false,
        data: entries.map((e) => ({
          value: e.speed,
          itemStyle: { color: e.color, borderRadius: [3, 3, 0, 0] },
        })),
      },
      {
        name: "Mean staleness (τ)",
        type: "scatter",
        yAxisIndex: 1,
        symbol: "diamond",
        symbolSize: 10,
        z: 10,
        animation: false,
        itemStyle: { color: palette.lilac, borderColor: palette.bg, borderWidth: 1 },
        data: entries.map((e) => e.meanStaleness),
      },
    ],
  };
}

function formatGpuInventory(inventory) {
  if (!inventory || typeof inventory !== "object") return "";
  const parts = [];
  for (const [rawName, rawCount] of Object.entries(inventory)) {
    if (!finite(rawCount) || rawCount <= 0) continue;
    const cleaned = cleanGpu(rawName);
    if (!cleaned) continue;
    parts.push(`${Math.trunc(rawCount)}× ${cleaned}`);
  }
  return parts.join(" + ");
}

function leaseTone(remaining, total) {
  if (!finite(remaining) || !finite(total) || total <= 0) return "muted";
  const ratio = remaining / total;
  if (ratio <= 0.15) return "danger";
  if (ratio <= 0.4) return "warn";
  return "ok";
}

function phaseLabel(phase) {
  const clean = String(phase || "unknown").toLowerCase();
  const labels = {
    warmup: "Warmup",
    active: "Active",
    cooldown: "Cooldown",
    stopped: "Stopped",
  };
  return labels[clean] || clean;
}

export function swarmPanel() {
  let snapshot = null;
  let run = null;
  let allEvents = [];
  let snapshotReceivedAt = Date.now();
  let filterMode = "auto"; // "auto" | "active" | "all"
  let deltaChart = null;
  let speedChart = null;
  let resizeObserver = null;
  let tickTimer = null;
  let liveHeartbeatCells = [];
  let mounted = false;

  // Persistent inner DOM refs so ECharts canvases survive live updates smoothly.
  let refs = null;

  function ensureShell(section) {
    if (mounted && refs && section.contains(refs.root)) return refs;
    section.replaceChildren();
    const root = node("div", undefined, "swarm-shell");

    const toolbar = node("div", undefined, "section-toolbar swarm-toolbar");
    const titleBox = node("div");
    const headingRow = node("div", undefined, "swarm-heading-row");
    const heading = node("h2", "Federated swarm");
    const phasePill = node("span", "Unknown", "swarm-phase-pill");
    const rulePill = node("span", "", "swarm-meta-pill");
    const stopOnPill = node("span", "", "swarm-meta-pill");
    headingRow.append(heading, phasePill, rulePill, stopOnPill);
    const subtitle = node("p", "Live heterogeneous worker fleet, delta-norm outlier guard, and merge throughput.");
    titleBox.append(headingRow, subtitle);

    const metaBox = node("div", undefined, "swarm-toolbar-meta");
    const uriChip = node("code", "", "swarm-uri-chip");
    const quicUriChip = node("code", "", "swarm-uri-chip");
    const tlsChip = node("span", "", "swarm-meta-pill");
    const footprintChip = node("span", "", "swarm-meta-pill");
    metaBox.append(uriChip, quicUriChip, tlsChip, footprintChip);
    toolbar.append(titleBox, metaBox);

    const kpiGrid = node("div", undefined, "swarm-kpi-grid");

    const rosterPanel = node("div", undefined, "swarm-roster-panel");
    const rosterHeader = node("div", undefined, "swarm-roster-header");
    const rosterTitleWrap = node("div", undefined, "swarm-roster-title-wrap");
    const rosterTitle = node("h3", "Worker roster");
    const rosterMasterSummary = node("span", "", "swarm-master-summary");
    rosterTitleWrap.append(rosterTitle, rosterMasterSummary);

    const filterGroup = node("div", undefined, "swarm-filter-seg");
    filterGroup.setAttribute("role", "group");
    filterGroup.setAttribute("aria-label", "Filter workers");
    const btnActive = node("button", "Active", "swarm-filter-btn");
    btnActive.type = "button";
    const btnAll = node("button", "All", "swarm-filter-btn");
    btnAll.type = "button";
    btnActive.addEventListener("click", () => {
      filterMode = "active";
      renderRoster();
    });
    btnAll.addEventListener("click", () => {
      filterMode = "all";
      renderRoster();
    });
    filterGroup.append(btnActive, btnAll);
    rosterHeader.append(rosterTitleWrap, filterGroup);

    const rosterBody = node("div", undefined, "swarm-roster-body");
    rosterPanel.append(rosterHeader, rosterBody);

    const chartsGrid = node("div", undefined, "swarm-charts-grid");

    // Chart 1: Per-Worker Delta-Norm & Guard Scatter
    const deltaCard = node("article", undefined, "chart-card swarm-chart-card");
    const deltaHead = node("div", undefined, "chart-heading");
    deltaHead.append(node("h3", "Per-worker Δ-norm (/ √steps) & guard thresholds"));
    const deltaGuardMeta = node("span", "", "swarm-chart-meta");
    deltaHead.append(deltaGuardMeta);
    const deltaDesc = node(
      "p",
      "Step-normalized sync L2 norms (Δ / √steps) by master step · red × marks rejected outliers",
      "chart-description",
    );
    const deltaCanvas = node("div", undefined, "chart-canvas swarm-chart-canvas");
    deltaCanvas.setAttribute("role", "img");
    deltaCanvas.setAttribute("aria-label", "Per-worker delta norm scatter chart with guard thresholds");
    const deltaEmpty = node("p", "Waiting for worker sync deltas…", "swarm-chart-empty");
    deltaCard.append(deltaHead, deltaDesc, deltaCanvas, deltaEmpty);

    // Chart 2: Per-Worker Staleness & Speed View
    const speedCard = node("article", undefined, "chart-card swarm-chart-card");
    const speedHead = node("div", undefined, "chart-heading");
    speedHead.append(node("h3", "Worker speed & staleness (τ)"));
    const speedMeta = node("span", "", "swarm-chart-meta");
    speedHead.append(speedMeta);
    const speedDesc = node("p", "Local it/s (bars) vs mean merge staleness τ (diamonds)", "chart-description");
    const speedCanvas = node("div", undefined, "chart-canvas swarm-chart-canvas");
    speedCanvas.setAttribute("role", "img");
    speedCanvas.setAttribute("aria-label", "Per-worker local throughput and mean staleness chart");
    const speedEmpty = node("p", "Waiting for worker throughput telemetry…", "swarm-chart-empty");
    speedCard.append(speedHead, speedDesc, speedCanvas, speedEmpty);

    chartsGrid.append(deltaCard, speedCard);

    // Collapsible recent swarm events table
    const eventsDetails = node("details", undefined, "data-table swarm-events-details");
    const eventsSummary = node("summary");
    const eventsSummaryLabel = node("span", "0 events");
    eventsSummary.append(document.createTextNode("Recent swarm events "), eventsSummaryLabel);
    const eventsScroll = node("div", undefined, "table-scroll");
    eventsScroll.tabIndex = 0;
    const eventsTable = node("table");
    const evHead = node("thead");
    const evHeadRow = node("tr");
    for (const col of ["Step", "Event", "Worker", "τ", "Δ / √step", "RTT", "Detail"]) {
      const th = node("th", col);
      th.scope = "col";
      evHeadRow.append(th);
    }
    evHead.append(evHeadRow);
    const eventsTbody = node("tbody");
    eventsTable.append(evHead, eventsTbody);
    eventsScroll.append(eventsTable);
    eventsDetails.append(eventsSummary, eventsScroll);

    root.append(toolbar, kpiGrid, rosterPanel, chartsGrid, eventsDetails);
    section.append(root);

    if (resizeObserver) resizeObserver.disconnect();
    resizeObserver = new ResizeObserver(() => {
      deltaChart?.resize();
      speedChart?.resize();
    });
    resizeObserver.observe(chartsGrid);

    mounted = true;
    refs = {
      root,
      phasePill,
      rulePill,
      stopOnPill,
      uriChip,
      quicUriChip,
      tlsChip,
      footprintChip,
      kpiGrid,
      rosterTitle,
      rosterMasterSummary,
      btnActive,
      btnAll,
      rosterBody,
      deltaGuardMeta,
      deltaCanvas,
      deltaEmpty,
      speedMeta,
      speedCanvas,
      speedEmpty,
      eventsDetails,
      eventsSummaryLabel,
      eventsTbody,
    };
    return refs;
  }

  function makeKpiCard(label, value, sub, tone = "") {
    const card = node("article", undefined, `swarm-kpi-card${tone ? ` tone-${tone}` : ""}`);
    card.append(node("span", label), node("strong", value), node("small", sub));
    return card;
  }

  function effectiveFilter(workers) {
    if (filterMode === "active" || filterMode === "all") return filterMode;
    const hasActive = workers.some((w) => ACTIVE_WORKER_STATES.has(String(w?.state || "")));
    return hasActive ? "active" : "all";
  }

  function renderKpis() {
    if (!refs || !snapshot) return;
    const s = snapshot.summary || {};
    const phase = String(snapshot.phase || s.phase || "unknown").toLowerCase();
    refs.phasePill.textContent = phaseLabel(phase);
    refs.phasePill.dataset.phase = phase;

    const rule = snapshot.merge_rule || s.merge_rule;
    refs.rulePill.textContent = rule ? `Merge · ${rule}` : "";
    refs.rulePill.hidden = !rule;

    const stopOn = snapshot.stop_on || s.stop_on;
    refs.stopOnPill.textContent = stopOn ? `Stop on · ${stopOn.replace(/_/g, " ")}` : "";
    refs.stopOnPill.hidden = !stopOn;

    const uri = snapshot.uri || s.uri || "";
    refs.uriChip.textContent = uri;
    refs.uriChip.hidden = !uri;

    const quicUri = snapshot.quic_uri || s.quic_uri || "";
    const showQuicUri = Boolean(quicUri && quicUri !== uri);
    refs.quicUriChip.textContent = showQuicUri ? quicUri : "";
    refs.quicUriChip.hidden = !showQuicUri;

    const tlsPin = snapshot.tls_pin || s.tls_pin || "";
    refs.tlsChip.textContent = tlsPin ? `TLS · ${brief(tlsPin, 18)}` : "";
    refs.tlsChip.title = tlsPin ? `Pinned TLS SHA-256 fingerprint: ${tlsPin}` : "";
    refs.tlsChip.hidden = !tlsPin;

    const trainBytes = finite(snapshot.trainable_bytes) ? snapshot.trainable_bytes : s.trainable_bytes;
    const frozenBytes = finite(snapshot.excluded_frozen_bytes) ? snapshot.excluded_frozen_bytes : s.excluded_frozen_bytes;
    const footprintParts = [];
    if (finite(trainBytes)) footprintParts.push(`${fmtBytes(trainBytes)} trainable`);
    if (finite(frozenBytes) && frozenBytes > 0) footprintParts.push(`${fmtBytes(frozenBytes)} frozen excluded`);
    refs.footprintChip.textContent = footprintParts.join(" · ");
    refs.footprintChip.hidden = !footprintParts.length;

    const activeGpus = finite(s.active_swarm_gpus) ? s.active_swarm_gpus : null;
    const islands = finite(s.active_islands) ? s.active_islands : null;
    const invText = formatGpuInventory(s.gpu_inventory);
    const gpuHeadline =
      activeGpus !== null
        ? activeGpus > 0
          ? `${fmtInt(activeGpus)} ${activeGpus === 1 ? "GPU" : "GPUs"}`
          : "CPU swarm"
        : "—";
    const gpuSub = [
      islands !== null ? `${fmtInt(islands)} ${islands === 1 ? "island" : "islands"}` : null,
      invText || null,
    ]
      .filter(Boolean)
      .join(" · ") || "Active swarm hardware";

    const effSteps = finite(s.effective_steps) ? s.effective_steps : null;
    const masterStep = finite(s.master_step) ? s.master_step : finite(run?.steps) ? run.steps : null;
    const workerSteps = finite(s.merged_worker_steps) ? s.merged_worker_steps : null;
    const totalSteps = finite(run?.total_steps) && run.total_steps > 0 ? run.total_steps : null;
    const effSub = [
      masterStep !== null ? `Master ${fmtInt(masterStep)}` : null,
      workerSteps !== null ? `+ ${fmtInt(workerSteps)} worker` : null,
      effSteps !== null && totalSteps !== null
        ? `${Math.min(100, (effSteps / totalSteps) * 100).toFixed(1)}% of ${fmtInt(totalSteps)}`
        : null,
    ]
      .filter(Boolean)
      .join(" · ") || "Master + merged worker steps";

    const effSps = finite(s.effective_steps_per_second) ? s.effective_steps_per_second : null;
    const masterSps = finite(s.master_steps_per_second)
      ? s.master_steps_per_second
      : finite(snapshot.master?.steps_per_second)
        ? snapshot.master.steps_per_second
        : finite(run?.steps_per_second)
          ? run.steps_per_second
          : null;
    const speedup = finite(s.speedup_ratio) ? s.speedup_ratio : null;
    const speedSub = [
      speedup !== null ? `${speedup.toFixed(2)}× vs master` : null,
      masterSps !== null ? `master ${fmtRate(masterSps)} it/s` : null,
    ]
      .filter(Boolean)
      .join(" · ") || "Aggregate swarm throughput";

    const syncs = finite(s.syncs) ? s.syncs : 0;
    const rejected = finite(s.rejected) ? s.rejected : 0;
    const { latest: latestSyncSteps } = collectLatestSyncSteps(allEvents);
    const summaryStepNorm =
      finite(s.last_step_delta_norm) && s.last_step_delta_norm >= 0
        ? s.last_step_delta_norm
        : stepNormalizeDeltaNorm(s.last_delta_norm, latestSyncSteps ?? s.sync_every_steps);
    const syncSub = [
      finite(s.last_staleness) ? `Last τ=${s.last_staleness}` : null,
      finite(summaryStepNorm) ? `Δ/√s=${fmtNorm(summaryStepNorm)}` : null,
      finite(s.mean_worker_rtt_ms) ? `RTT ${s.mean_worker_rtt_ms.toFixed(0)}ms` : null,
      finite(s.mean_worker_gpu_util_pct) ? `GPU ${s.mean_worker_gpu_util_pct.toFixed(0)}%` : null,
      finite(s.mean_sync_stall_ms) ? `stall ${s.mean_sync_stall_ms.toFixed(0)}ms` : null,
    ]
      .filter(Boolean)
      .join(" · ") || "Merged / rejected worker rounds";

    const bytesIn = finite(s.bytes_in) ? s.bytes_in : null;
    const bytesOut = finite(s.bytes_out) ? s.bytes_out : null;
    const wireHeadline =
      bytesIn !== null || bytesOut !== null
        ? `${fmtMegabytes(bytesIn ?? 0)} ↓ / ${fmtMegabytes(bytesOut ?? 0)} ↑`
        : "—";
    const deltaReplies = finite(s.delta_replies_sent) ? Math.trunc(s.delta_replies_sent) : 0;
    const savedDelta = finite(s.bytes_saved_delta) ? Math.max(0, s.bytes_saved_delta) : 0;
    const savedComp = finite(s.bytes_saved_compression) ? Math.max(0, s.bytes_saved_compression) : 0;
    const savedTotal = savedDelta + savedComp;
    const wireSub = [
      finite(trainBytes) ? `Payload ${fmtBytes(trainBytes)} / sync` : null,
      deltaReplies > 0 ? `${fmtInt(deltaReplies)} delta` : null,
      savedTotal > 0 ? `saved ${fmtBytes(savedTotal)}` : null,
    ]
      .filter(Boolean)
      .join(" · ") || "Coordinator traffic in / out";

    const activeWorkers = finite(s.active_workers) ? s.active_workers : (snapshot.workers || []).filter((w) => ACTIVE_WORKER_STATES.has(String(w?.state || ""))).length;
    const staleWorkers = finite(s.stale_workers) ? s.stale_workers : 0;
    const droppedWorkers = finite(s.dropped_workers) ? s.dropped_workers : 0;
    const quarantinedWorkers = finite(s.quarantined_workers) ? s.quarantined_workers : 0;
    const workerTone = quarantinedWorkers > 0 ? "danger" : staleWorkers > 0 || droppedWorkers > 0 ? "warn" : "";
    const workerSub = `${fmtInt(staleWorkers)} stale · ${fmtInt(droppedWorkers)} dropped · ${fmtInt(quarantinedWorkers)} quarantined`;

    refs.kpiGrid.replaceChildren(
      makeKpiCard("Active GPUs & islands", gpuHeadline, gpuSub),
      makeKpiCard("Effective steps", effSteps !== null ? fmtInt(effSteps) : fmtInt(masterStep), effSub),
      makeKpiCard("Effective throughput", effSps !== null ? `${fmtRate(effSps)} it/s` : "—", speedSub),
      makeKpiCard("Syncs merged / rejected", `${fmtInt(syncs)} / ${fmtInt(rejected)}`, syncSub, rejected > 0 ? "warn" : ""),
      makeKpiCard("Wire traffic (in / out)", wireHeadline, wireSub),
      makeKpiCard("Workers active", fmtInt(activeWorkers), workerSub, workerTone),
    );
  }

  function updateHeartbeatTick() {
    if (!liveHeartbeatCells.length) return;
    const drift = Math.max(0, (Date.now() - snapshotReceivedAt) / 1000);
    for (const item of liveHeartbeatCells) {
      const age = item.baseAge + drift;
      item.ageEl.textContent = `${fmtAge(age)} ago`;
      if (finite(item.leaseSeconds) && item.leaseSeconds > 0 && item.leaseFillEl && item.leaseLabelEl) {
        const rem = Math.max(0, item.leaseSeconds - age);
        const pct = Math.max(0, Math.min(100, (rem / item.leaseSeconds) * 100));
        item.leaseFillEl.style.width = `${pct.toFixed(1)}%`;
        item.leaseFillEl.dataset.tone = leaseTone(rem, item.leaseSeconds);
        item.leaseLabelEl.textContent = `${fmtAge(rem)} left`;
      }
    }
  }

  function syncTicker(activeRun) {
    const shouldTick = activeRun && liveHeartbeatCells.length > 0;
    if (shouldTick && !tickTimer) {
      tickTimer = setInterval(updateHeartbeatTick, 1000);
    } else if (!shouldTick && tickTimer) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
  }

  function renderRoster() {
    if (!refs || !snapshot) return;
    const workers = Array.isArray(snapshot.workers) ? snapshot.workers : [];
    const activeCount = workers.filter((w) => ACTIVE_WORKER_STATES.has(String(w?.state || ""))).length;
    const currentFilter = effectiveFilter(workers);
    const visible =
      currentFilter === "active"
        ? workers.filter((w) => ACTIVE_WORKER_STATES.has(String(w?.state || "")))
        : workers;

    refs.rosterTitle.textContent = `Worker roster (${activeCount} active / ${workers.length} total)`;
    refs.btnActive.classList.toggle("is-active", currentFilter === "active");
    refs.btnActive.setAttribute("aria-pressed", String(currentFilter === "active"));
    refs.btnActive.textContent = `Active (${activeCount})`;
    refs.btnAll.classList.toggle("is-active", currentFilter === "all");
    refs.btnAll.setAttribute("aria-pressed", String(currentFilter === "all"));
    refs.btnAll.textContent = `All (${workers.length})`;

    const m = snapshot.master || {};
    const masterBits = [
      m.hostname ? `Master: ${brief(m.hostname, 32)}` : "Master",
      m.gpu_name ? `${m.gpu_count > 1 ? `${m.gpu_count}× ` : ""}${cleanGpu(m.gpu_name)}` : null,
      m.precision || null,
      finite(m.batch_size) ? `batch ${fmtInt(m.batch_size)}` : null,
      finite(m.steps_per_second) ? `${fmtRate(m.steps_per_second)} it/s` : null,
      finite(m.step) ? `step ${fmtInt(m.step)}` : null,
    ].filter(Boolean);
    refs.rosterMasterSummary.textContent = masterBits.join(" · ");

    liveHeartbeatCells = [];
    if (!visible.length) {
      const msg = workers.length
        ? `No active workers right now (${workers.length} historical ${workers.length === 1 ? "worker" : "workers"} in All view).`
        : snapshot.schema_version === 1
          ? "Legacy v1 federated.json does not record per-worker roster telemetry."
          : "No workers have joined this swarm yet.";
      refs.rosterBody.replaceChildren(node("p", msg, "swarm-roster-empty"));
      syncTicker(false);
      return;
    }

    const guard = snapshot.guard || {};
    const { byWorker: latestLocalStepsByWorker } = collectLatestSyncSteps(allEvents);
    const defaultSyncSteps = snapshot.summary?.sync_every_steps ?? null;
    const scroll = node("div", undefined, "table-scroll swarm-roster-scroll");
    scroll.tabIndex = 0;
    const table = node("table", undefined, "swarm-roster-table");
    const thead = node("thead");
    const headRow = node("tr");
    for (const col of [
      "Worker",
      "Hardware",
      "State & round",
      "Local it/s",
      "Heartbeat & lease",
      "RTT",
      "Staleness τ",
      "Last Δ / √step",
      "Syncs (ok / rej)",
      "Wire (↑ / ↓)",
    ]) {
      const th = node("th", col);
      th.scope = "col";
      if (col === "Last Δ / √step") {
        th.title = "Step-normalized delta L2 norm (Δ / √local_steps), matching rolling MAD guard thresholds";
      }
      headRow.append(th);
    }
    thead.append(headRow);
    const tbody = node("tbody");

    const runActive = Boolean(
      run?.active ??
        run?.running ??
        ["running", "training", "initializing", "starting"].includes(String(run?.status || "").toLowerCase()),
    );

    for (const w of visible) {
      const st = String(w.state || "unknown").toLowerCase();
      const isWorkerActive = ACTIVE_WORKER_STATES.has(st);
      const tr = node("tr", undefined, `swarm-worker-row state-${st}`);

      // 1. Worker identity
      const tdId = node("td", undefined, "swarm-worker-id");
      const nameRow = node("div", undefined, "swarm-worker-name");
      const displayName = workerDisplayName(w);
      nameRow.append(node("strong", displayName));
      const idBadge = typeof w.worker_id === "number" ? `#${w.worker_id}` : brief(w.worker_id, 20);
      if (w.worker_id !== undefined && w.worker_id !== null && idBadge && idBadge !== displayName) {
        nameRow.append(node("code", idBadge, "swarm-id-code"));
      }
      if (w.transport_proto) {
        nameRow.append(node("code", String(w.transport_proto).toUpperCase(), "swarm-id-code"));
      }
      tdId.append(nameRow);
      const hostBits = [
        w.hostname && w.hostname !== w.label ? brief(w.hostname, 32) : null,
        w.remote_addr ? brief(w.remote_addr, 28) : null,
      ].filter(Boolean);
      if (hostBits.length) tdId.append(node("small", hostBits.join(" · "), "swarm-cell-sub"));
      if (w.disconnect_reason) {
        tdId.append(node("small", brief(w.disconnect_reason, 48), "swarm-disconnect-reason"));
      }
      tr.append(tdId);

      // 2. Hardware + Island Size + Precision + Batch Size
      const tdHw = node("td");
      const gpuLabel = w.gpu_name
        ? `${finite(w.gpu_count) && w.gpu_count > 1 ? `${w.gpu_count}× ` : ""}${cleanGpu(w.gpu_name)}`
        : finite(w.gpu_count) && w.gpu_count > 0
          ? `${w.gpu_count} GPU`
          : "CPU";
      tdHw.append(node("span", gpuLabel, "swarm-hw-primary"));
      const hwMeta = [
        w.precision ? brief(w.precision, 12) : null,
        finite(w.batch_size) ? `batch ${fmtInt(w.batch_size)}` : null,
      ].filter(Boolean);
      if (hwMeta.length) tdHw.append(node("small", hwMeta.join(" · "), "swarm-cell-sub"));
      tr.append(tdHw);

      // 3. State pill + round progress bar
      const tdState = node("td");
      const statePill = node("span", st, `swarm-state-pill state-${st}`);
      tdState.append(statePill);
      if (finite(w.round_target_steps) && w.round_target_steps > 0) {
        const done = finite(w.round_progress_steps) ? Math.max(0, w.round_progress_steps) : 0;
        const pct = Math.min(100, Math.round((done / w.round_target_steps) * 100));
        const barWrap = node("div", undefined, "swarm-mini-bar-wrap");
        const track = node("div", undefined, "swarm-mini-track");
        const fill = node("div", undefined, "swarm-mini-fill");
        fill.style.width = `${pct}%`;
        track.append(fill);
        barWrap.append(track, node("small", `${fmtInt(done)} / ${fmtInt(w.round_target_steps)}`, "swarm-cell-sub"));
        tdState.append(barWrap);
      }
      tr.append(tdState);

      // 4. Local it/s + GPU util / sync stall / async overlap
      const tdSpeed = node("td");
      tdSpeed.append(node("span", finite(w.local_steps_per_second) ? `${fmtRate(w.local_steps_per_second)}` : "—"));
      const speedEffBits = [
        finite(w.gpu_util_pct) ? `GPU ${w.gpu_util_pct.toFixed(0)}%` : null,
        finite(w.sync_stall_ms_ema) ? `stall ${w.sync_stall_ms_ema.toFixed(0)}ms` : null,
        w.async_overlap_enabled ? "async" : null,
      ].filter(Boolean);
      if (speedEffBits.length) {
        tdSpeed.append(node("small", speedEffBits.join(" · "), "swarm-cell-sub"));
      }
      tr.append(tdSpeed);

      // 5. Heartbeat age + Lease bar
      const tdHb = node("td");
      const baseAge = finite(w.heartbeat_age_s)
        ? w.heartbeat_age_s
        : finite(w.last_seen_at)
          ? Math.max(0, Date.now() / 1000 - w.last_seen_at)
          : null;
      if (baseAge !== null) {
        const ageEl = node("span", `${fmtAge(baseAge)} ago`, "swarm-hb-age");
        tdHb.append(ageEl);
        let leaseFillEl = null;
        let leaseLabelEl = null;
        if (isWorkerActive && finite(w.lease_seconds) && w.lease_seconds > 0) {
          const rem = finite(w.lease_remaining_s) ? w.lease_remaining_s : Math.max(0, w.lease_seconds - baseAge);
          const pct = Math.max(0, Math.min(100, (rem / w.lease_seconds) * 100));
          const leaseWrap = node("div", undefined, "swarm-mini-bar-wrap");
          const track = node("div", undefined, "swarm-mini-track");
          leaseFillEl = node("div", undefined, "swarm-lease-fill");
          leaseFillEl.style.width = `${pct.toFixed(1)}%`;
          leaseFillEl.dataset.tone = leaseTone(rem, w.lease_seconds);
          track.append(leaseFillEl);
          leaseLabelEl = node("small", `${fmtAge(rem)} left`, "swarm-cell-sub");
          leaseWrap.append(track, leaseLabelEl);
          tdHb.append(leaseWrap);
        }
        if (isWorkerActive && runActive) {
          liveHeartbeatCells.push({
            baseAge,
            leaseSeconds: w.lease_seconds,
            ageEl,
            leaseFillEl,
            leaseLabelEl,
          });
        }
      } else {
        tdHb.textContent = "—";
      }
      tr.append(tdHb);

      // 6. RTT (ms)
      tr.append(node("td", finite(w.rtt_ms_ema) ? `${w.rtt_ms_ema.toFixed(1)} ms` : "—"));

      // 7. Staleness τ
      const tdStale = node("td");
      tdStale.append(node("span", finite(w.last_staleness) ? String(w.last_staleness) : "—"));
      if (finite(w.mean_staleness)) {
        tdStale.append(node("small", `avg ${w.mean_staleness.toFixed(1)}`, "swarm-cell-sub"));
      }
      tr.append(tdStale);

      // 8. Last Δ / √step (step-normalized to match rolling MAD guard thresholds)
      const tdNorm = node("td");
      const { norm: stepNorm, rawNorm, localSteps: normSteps } = resolveWorkerStepDeltaNorm(w, {
        latestLocalStepsByWorker,
        defaultSyncSteps,
      });
      const normSpan = node("span", fmtNorm(stepNorm));
      if (finite(stepNorm)) {
        if (finite(guard.reject_threshold) && stepNorm >= guard.reject_threshold) {
          normSpan.className = "swarm-norm-danger";
        } else if (finite(guard.soft_threshold) && stepNorm >= guard.soft_threshold) {
          normSpan.className = "swarm-norm-warn";
        }
      }
      tdNorm.append(normSpan);
      if (finite(rawNorm) && finite(normSteps) && normSteps > 1) {
        tdNorm.append(node("small", `raw ${fmtNorm(rawNorm)}`, "swarm-cell-sub"));
      }
      tr.append(tdNorm);

      // 9. Syncs (ok / rej)
      const tdSyncs = node("td");
      const ok = finite(w.syncs_accepted) ? Math.trunc(w.syncs_accepted) : 0;
      const rej = finite(w.syncs_rejected) ? Math.trunc(w.syncs_rejected) : 0;
      const syncSpan = node("span");
      syncSpan.append(document.createTextNode(`${ok} / `));
      const rejSpan = node("span", String(rej), rej > 0 ? "swarm-rej-count" : "");
      syncSpan.append(rejSpan);
      tdSyncs.append(syncSpan);
      if (finite(w.total_local_steps) && w.total_local_steps > 0) {
        tdSyncs.append(node("small", `${fmtInt(w.total_local_steps)} steps`, "swarm-cell-sub"));
      }
      tr.append(tdSyncs);

      // 10. Wire MB (↑ / ↓)
      const tdWire = node("td");
      const up = finite(w.bytes_in) ? fmtMegabytes(w.bytes_in) : "—";
      const down = finite(w.bytes_out) ? fmtMegabytes(w.bytes_out) : "—";
      tdWire.append(node("span", `${up} ↑`), node("small", `${down} ↓`, "swarm-cell-sub"));
      tr.append(tdWire);

      tbody.append(tr);
    }

    table.append(thead, tbody);
    scroll.append(table);
    refs.rosterBody.replaceChildren(scroll);
    syncTicker(runActive);
  }

  function renderCharts() {
    if (!refs || !snapshot) return;
    const guard = snapshot.guard || {};
    const guardBits = [
      finite(guard.median_norm) ? `Median ${fmtNorm(guard.median_norm)}` : null,
      finite(guard.mad_sigma) ? `σ ${fmtNorm(guard.mad_sigma)}` : null,
      finite(guard.reject_threshold) ? `Reject ${fmtNorm(guard.reject_threshold)}` : null,
      finite(guard.accepted_samples) ? `n=${fmtInt(guard.accepted_samples)}` : null,
    ].filter(Boolean);
    refs.deltaGuardMeta.textContent = guardBits.join(" · ");

    const deltaEvents = allEvents.filter(
      (ev) => (ev.kind === "sync_merged" || ev.kind === "sync_rejected") && finite(resolveEventStepDeltaNorm(ev)) && finite(ev.step),
    );
    const hasGuardLines = finite(guard.median_norm) || finite(guard.reject_threshold);
    if (deltaEvents.length || hasGuardLines) {
      refs.deltaCanvas.hidden = false;
      refs.deltaEmpty.hidden = true;
      deltaChart ||= init(refs.deltaCanvas, null, { renderer: "canvas" });
      deltaChart.setOption(buildDeltaScatterOption(deltaEvents, guard, snapshot.workers), true);
    } else {
      refs.deltaCanvas.hidden = true;
      refs.deltaEmpty.hidden = false;
    }

    const workers = Array.isArray(snapshot.workers) ? snapshot.workers : [];
    const hasSpeedData = workers.length > 0 || finite(snapshot.master?.steps_per_second);
    refs.speedMeta.textContent = workers.length ? `${workers.length} ${workers.length === 1 ? "worker" : "workers"}` : "";
    if (hasSpeedData) {
      refs.speedCanvas.hidden = false;
      refs.speedEmpty.hidden = true;
      speedChart ||= init(refs.speedCanvas, null, { renderer: "canvas" });
      speedChart.setOption(buildWorkerSpeedStalenessOption(workers, snapshot.master), true);
    } else {
      refs.speedCanvas.hidden = true;
      refs.speedEmpty.hidden = false;
    }
  }

  function renderEventsTable() {
    if (!refs) return;
    const recent = [...allEvents].reverse().slice(0, 80);
    refs.eventsSummaryLabel.textContent = `${allEvents.length} ${allEvents.length === 1 ? "event" : "events"}`;
    refs.eventsDetails.hidden = allEvents.length === 0;
    const frag = document.createDocumentFragment();
    for (const ev of recent) {
      const tr = node("tr");
      const kind = String(ev.kind || "");
      tr.append(node("td", finite(ev.step) ? fmtInt(ev.step) : "—"));
      const tdKind = node("td");
      tdKind.append(node("span", kind.replace(/_/g, " "), `swarm-event-pill kind-${kind}`));
      tr.append(tdKind);
      tr.append(node("td", brief(ev.worker_label || formatWorkerId(ev.worker_id) || "—", 28)));
      tr.append(node("td", finite(ev.staleness) ? String(ev.staleness) : "—"));
      const tdEvNorm = node("td");
      const evStepNorm = resolveEventStepDeltaNorm(ev);
      tdEvNorm.append(node("span", finite(evStepNorm) ? fmtNorm(evStepNorm) : "—"));
      if (finite(ev.delta_norm) && finite(ev.local_steps) && ev.local_steps > 1) {
        tdEvNorm.append(node("small", `raw ${fmtNorm(ev.delta_norm)}`, "swarm-cell-sub"));
      }
      tr.append(tdEvNorm);
      tr.append(node("td", finite(ev.rtt_ms) ? `${ev.rtt_ms.toFixed(1)} ms` : "—"));
      const detail = [
        ev.reason ? brief(ev.reason, 56) : null,
        ev.gpu_name ? cleanGpu(ev.gpu_name) : null,
        finite(ev.local_steps) ? `${fmtInt(ev.local_steps)} local steps` : null,
      ]
        .filter(Boolean)
        .join(" · ");
      tr.append(node("td", detail || "—"));
      frag.append(tr);
    }
    refs.eventsTbody.replaceChildren(frag);
  }

  function update(nextSnapshot, currentRun, eventsList = null) {
    const section = document.getElementById("swarm");
    const jump = document.getElementById("jump-swarm");
    run = currentRun || run;

    const effectiveSnap =
      nextSnapshot ||
      (currentRun?.federated && typeof currentRun.federated === "object"
        ? {
            schema_version: 2,
            role: currentRun.federated.role || "master",
            phase: currentRun.federated.phase || "unknown",
            uri: currentRun.federated.uri,
            merge_rule: currentRun.federated.merge_rule,
            stop_on: currentRun.federated.stop_on,
            trainable_bytes: currentRun.federated.trainable_bytes,
            excluded_frozen_bytes: currentRun.federated.excluded_frozen_bytes,
            summary: currentRun.federated,
            master: {
              step: currentRun.federated.master_step ?? currentRun.steps,
              steps_per_second: currentRun.federated.master_steps_per_second ?? currentRun.steps_per_second,
            },
            workers: [],
            guard: {},
            recent_events: [],
          }
        : null);

    if (!effectiveSnap) {
      snapshot = null;
      allEvents = [];
      liveHeartbeatCells = [];
      syncTicker(false);
      if (section) section.hidden = true;
      if (jump) jump.hidden = true;
      return;
    }

    snapshot = effectiveSnap;
    snapshotReceivedAt = Date.now();
    if (Array.isArray(eventsList)) {
      allEvents = eventsList;
    } else if (Array.isArray(effectiveSnap.recent_events)) {
      allEvents = mergeSwarmEvents(allEvents, effectiveSnap.recent_events);
    }

    if (jump) jump.hidden = false;
    if (!section) return;
    section.hidden = false;
    ensureShell(section);
    renderKpis();
    renderRoster();
    renderCharts();
    renderEventsTable();
  }

  function reset() {
    snapshot = null;
    allEvents = [];
    filterMode = "auto";
    liveHeartbeatCells = [];
    syncTicker(false);
    deltaChart?.dispose();
    deltaChart = null;
    speedChart?.dispose();
    speedChart = null;
    resizeObserver?.disconnect();
    resizeObserver = null;
    mounted = false;
    refs = null;
  }

  return { update, reset, renderCharts };
}
