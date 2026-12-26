import { artifactsViewerPanel } from "./artifacts_viewer.js";
import { evaluationShelf } from "./evaluations.js";
import { modelPanel } from "./model.js";
import { buildSwarmMarkLines, mergeSwarmEvents, swarmPanel } from "./swarm.js";
import { chartColors as colors, chartOptions, init, palette, syncChartTheme } from "./chart.js";
import {
  buildIdealMarkLine,
  createIdealBadge,
  resolveMetricIdeal,
  syncIdealBadge,
} from "./metric_ideals.js";
import {
  attemptsAfterLoad,
  canCoarsen,
  coarserBucket,
  initialBucket,
} from "./coarsen.js";
import {
  AdaptiveRenderScheduler,
  buildStreamQuery,
  classifyGapRecovery,
  createGapTracker,
} from "./stream_cadence.js";
import {
  MAX_CHART_SERIES,
  buildViewSearch,
  collectHealthAlerts,
  deduplicatedTopologyParts,
  defaultMetrics,
  formatBatchPill,
  formatEvalHeaderPill,
  formatHostPill,
  formatMirrorPill,
  formatTopologyPill,
  groupCatalogMetrics,
  isScalarTrainingMetric,
  parseViewQuery,
  presetMetrics,
  reducedSelection,
  sameMetricSet,
} from "./presets.js";

const $ = (id) => document.getElementById(id);
const state = {
  run: null,
  catalog: null,
  map: null,
  selected: new Set(),
  openMetricGroups: new Set(),
  groups: new Map(),
  charts: new Map(),
  worker: null,
  stream: null,
  cursor: null,
  sequence: 0,
  epoch: 0,
  ready: false,
  pending: false,
  bucket: 1,
  queue: Promise.resolve(),
  queueBytes: 0,
  queueCount: 0,
  retry: null,
  retries: 0,
  renderTimer: null,
  sampleVersions: new Map(),
  sampleControllers: new Map(),
  lightboxGroupKey: null,
  pixelated: true,
  stepFrom: null,
  stepTo: null,
  refreshing: false,
  bootstrapSignal: false,
  coarsenAttempts: 0,
  stopArmed: false,
  stopArmTimer: null,
  receiptTimers: new Set(),
  dismissedAlerts: new Set(),
  currentAlerts: [],
  observedFid: null,
  urlSyncReady: false,
  pageHidden: false,
  skipNextReadyRefresh: false,
  adaptiveStreaming: false,
  gapTracker: createGapTracker(),
  pendingEvalSync: false,
  streamCadence: null,
  federated: null,
  swarmEvents: [],
  swarmMarkerMode: "churn",
  federatedRequest: 0,
  pendingHashScroll: null,
};
let requestID = 0;
/* host.js falls back to a portable SHA-256, so a missing Web Crypto API no longer
   stops the reducer; name the cause anyway instead of relaying a raw TypeError. */
const WEB_CRYPTO_FAILURE = /crypto|subtle|reading 'digest'|bundled reducer digest/i;
function viewWorkerError(message) {
  const text = message || "View worker failed";
  return WEB_CRYPTO_FAILURE.test(text)
    ? `${text} — this browser exposed no Web Crypto API (crypto.subtle), which browsers withhold from plain-HTTP origins other than localhost. Open the viewer over HTTPS (for example \`tailscale serve\`) or from the server itself.`
    : text;
}
class ViewWorker {
  constructor() {
    this.worker = new Worker("/assets/view-worker.js", { type: "module" });
    this.pending = null;
    this.closed = false;
    this.worker.onmessage = ({ data }) => {
      if (!this.pending || data.id !== this.pending.id) return;
      const p = this.pending;
      this.pending = null;
      clearTimeout(p.timer);
      data.error
        ? p.reject(new Error(viewWorkerError(data.error)))
        : p.resolve(data.ok);
    };
    this.worker.onerror = (e) => this.close(new Error(viewWorkerError(e.message)));
  }
  call(message) {
    if (this.closed) return Promise.reject(new Error("View worker closed"));
    if (this.pending)
      return Promise.reject(new Error("View worker request overlap"));
    return new Promise((resolve, reject) => {
      const id = ++requestID;
      const timer = setTimeout(
        () => this.close(new Error("View worker timed out")),
        10000,
      );
      this.pending = { id, resolve, reject, timer };
      this.worker.postMessage({ ...message, id });
    });
  }
  close(error = new Error("View worker replaced")) {
    this.closed = true;
    this.worker.terminate();
    if (this.pending) {
      clearTimeout(this.pending.timer);
      this.pending.reject(error);
      this.pending = null;
    }
  }
}
function connection(label, kind = "") {
  const element = $("connection");
  element.className = `connection ${kind}`;
  element.replaceChildren(
    Object.assign(document.createElement("i"), { ariaHidden: "true" }),
    document.createTextNode(label),
  );
}
function notice(message) {
  $("notice").textContent = message || "";
  $("notice").hidden = !message;
}
function clearReceiptPolls() {
  for (const timer of state.receiptTimers) clearTimeout(timer);
  state.receiptTimers.clear();
}
function disarmStop() {
  state.stopArmed = false;
  clearTimeout(state.stopArmTimer);
  state.stopArmTimer = null;
  const stopBtn = $("action-stop");
  if (stopBtn) {
    stopBtn.textContent = "Stop";
    delete stopBtn.dataset.armed;
  }
  const cancelBtn = $("action-stop-cancel");
  if (cancelBtn) cancelBtn.hidden = true;
}
function armStop() {
  const stopBtn = $("action-stop");
  if (!stopBtn) return;
  state.stopArmed = true;
  stopBtn.textContent = "Confirm stop?";
  stopBtn.dataset.armed = "true";
  const cancelBtn = $("action-stop-cancel");
  if (cancelBtn) cancelBtn.hidden = false;
  clearTimeout(state.stopArmTimer);
  state.stopArmTimer = setTimeout(() => disarmStop(), 4000);
}
function stopStream() {
  if (state.stream) {
    state.stream.close();
    state.stream = null;
    state.skipNextReadyRefresh = false;
  }
  clearTimeout(state.retry);
  state.retry = null;
}
function showLogin() {
  stopStream();
  clearReceiptPolls();
  disarmStop();
  artifactFiles.reset();
  state.epoch++;
  state.ready = false;
  state.worker?.close();
  state.worker = null;
  $("workspace").hidden = true;
  $("login").hidden = false;
  connection("Session required");
}
async function api(path, options = {}) {
  const response = await fetch(`/api/v1${path}`, {
    credentials: "same-origin",
    ...options,
  });
  if (response.status === 401) {
    showLogin();
    throw new Error("Session expired. Enter your session token.");
  }
  if (!response.ok && response.status !== 202) {
    let message = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      message = data.error || data.detail || message;
    } catch {}
    const error = new Error(message);
    error.status = response.status;
    throw error;
  }
  return { status: response.status, data: await response.json() };
}
const base = () => `/runs/${encodeURIComponent(state.run.run_id)}`;
// Snapshot evaluations own their results end to end; Learning curves charts the
// training stream only, so an evaluation id never reaches the catalog or a chart.
const evaluations = evaluationShelf(api, base);
// The inline Model & configuration section reads the recorded configuration;
// clicking any loss series button plots it in Learning curves above.
const model = modelPanel(api, base, {
  catalog: () => state.catalog,
  run: () => state.run,
  onPlot: plotMetric,
});
// The Federated Swarm section tracks heterogeneous islands, guard outliers, and live heartbeats.
const swarm = swarmPanel();
// Read-only browser/previewer for files under runs/<slug>/artifacts/.
const artifactFiles = artifactsViewerPanel(api, () => state.run?.run_id || null);
window.addEventListener("viewer-theme-change", () => {
  syncChartTheme();
  if (!state.catalog) return;
  render();
  evaluations.setSwarmMarkers(state.swarmEvents, state.swarmMarkerMode);
  swarm.renderCharts();
});

function metricDefinitions() {
  return state.catalog?.metrics || {};
}
function idealFor(metricId, definition = null) {
  return resolveMetricIdeal(metricId, definition || metricDefinitions()[metricId] || null, {
    run: state.run,
  });
}
function syncSummaryIdeals() {
  syncIdealBadge($("g-loss-ideal"), idealFor("loss/g_total"));
  syncIdealBadge($("d-loss-ideal"), idealFor("loss/d_total"));
}
function trainingSelection() {
  return [...state.selected];
}
function viewSelection() {
  return reducedSelection(state.selected, metricDefinitions());
}
function defaults() {
  return defaultMetrics(metricDefinitions());
}
function syncUrlState() {
  if (!state.urlSyncReady || !state.catalog) return;
  const search = buildViewSearch(
    {
      selected: state.selected,
      scale: $("scale")?.value || "linear",
      smooth: $("smoothing")?.value || "0",
      stepFrom: state.stepFrom,
      stepTo: state.stepTo,
    },
    metricDefinitions(),
  );
  const nextUrl = `${location.pathname}${search}${location.hash}`;
  if (`${location.pathname}${location.search}${location.hash}` === nextUrl) return;
  try {
    history.replaceState(null, "", nextUrl);
  } catch {}
}

const PRESET_BUTTONS = [
  ["select-defaults", "defaults"],
  ["preset-losses", "losses"],
  ["preset-health", "health"],
  ["preset-diversity", "diversity"],
  ["preset-swarm", "swarm"],
];
function updatePresetButtons() {
  const defs = metricDefinitions();
  const swarmBtn = $("preset-swarm");
  if (swarmBtn) {
    swarmBtn.hidden = presetMetrics("swarm", defs).length === 0;
  }
  for (const [buttonId, presetName] of PRESET_BUTTONS) {
    const button = $(buttonId);
    if (!button) continue;
    const target = presetMetrics(presetName, defs);
    const active =
      state.selected.size > 0 &&
      target.length > 0 &&
      sameMetricSet(state.selected, target);
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  }
}

// From Model & configuration: chart the series, making room by dropping the
// series selected longest ago when the view already holds its 8.
function plotMetric(id) {
  let replaced = null;
  if (!state.selected.has(id)) {
    if (state.selected.size >= MAX_CHART_SERIES) {
      replaced = state.selected.values().next().value;
      state.selected.delete(replaced);
    }
    state.selected.add(id);
    renderCatalog();
    syncUrlState();
    reconfigure();
  }
  $("learning-curves")?.scrollIntoView({ block: "start" });
  if (replaced) {
    // Kept past the reload, which otherwise clears the notice.
    state.loadedNotice = `Showing ${id} in place of ${replaced}; a view charts at most 8 series.`;
    notice(state.loadedNotice);
  }
}

// The manifest status is an internal word; the badge reads as the person's
// view of the run. Unmapped values fall back to the raw word, capitalised.
const RUN_STATUS_LABELS = {
  initializing: "Starting",
  pending: "Starting",
  starting: "Starting",
  running: "Training",
  training: "Training",
  complete: "Complete",
  completed: "Complete",
  stopped: "Stopped",
  cancelled: "Stopped",
  canceled: "Stopped",
  interrupted: "Interrupted",
  failed: "Failed",
};
const statusLabel = (status) =>
  RUN_STATUS_LABELS[status] ||
  (status ? status.charAt(0).toUpperCase() + status.slice(1) : "Unknown");
const fmt = (value) =>
  value === null || value === undefined
    ? "—"
    : Number(value).toLocaleString(undefined, { maximumSignificantDigits: 6 });
const fmtInt = (value) =>
  !Number.isFinite(value) ? "—" : Math.trunc(value).toLocaleString();
function formatFlops(value) {
  const units = ["FLOPs", "kFLOPs", "MFLOPs", "GFLOPs", "TFLOPs", "PFLOPs", "EFLOPs", "ZFLOPs", "YFLOPs"];
  const index = value > 0 ? Math.min(units.length - 1, Math.floor(Math.log10(value) / 3)) : 0;
  return `${Number((value / 1000 ** index).toPrecision(3))} ${units[index]}`;
}
// Headline counters stay a fixed width: exact below 100k, compact above it.
const count = (value) =>
  !Number.isFinite(value)
    ? "—"
    : Number(value).toLocaleString(
        undefined,
        value >= 1e5
          ? { notation: "compact", maximumFractionDigits: 2 }
          : { maximumFractionDigits: 0 },
      );
const rate = (value) =>
  !Number.isFinite(value) || value < 0
    ? "—"
    : value >= 1
      ? value.toFixed(1)
      : Number(value.toPrecision(3)).toString();
// Matches the CLI progress line: 45s, 12m 05s, 1h 23m.
function duration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  const total = Math.floor(seconds);
  const pad = (value) => String(value).padStart(2, "0");
  if (total < 60) return `${total}s`;
  if (total < 3600) return `${Math.floor(total / 60)}m ${pad(total % 60)}s`;
  return `${Math.floor(total / 3600)}h ${pad(Math.floor((total % 3600) / 60))}m`;
}
function isRunActive(run) {
  if (!run || typeof run !== "object") return false;
  if (typeof run.active === "boolean") return run.active;
  return Boolean(
    run.running ||
      ["running", "training", "initializing", "starting"].includes(
        String(run.status || "").toLowerCase(),
      ),
  );
}
function updateTotalStepsSubtext(run, active) {
  const el = $("total-steps");
  if (!el) return;
  const fed = run.federated && typeof run.federated === "object" ? run.federated : null;
  const effSteps = fed && Number.isFinite(fed.effective_steps) ? fed.effective_steps : null;
  const masterStep = Number.isFinite(run.steps)
    ? run.steps
    : fed && Number.isFinite(fed.master_step)
      ? fed.master_step
      : null;
  const stopOnEff = Boolean(fed && fed.stop_on === "effective_steps" && effSteps !== null);
  const progressStep = stopOnEff ? effSteps : masterStep;
  const progress = $("training-progress");
  progress.hidden = !Number.isFinite(progressStep) || !(Number.isFinite(run.total_steps) && run.total_steps > 0);
  if (!progress.hidden) {
    progress.max = run.total_steps;
    progress.value = progressStep;
  }

  if (fed && effSteps !== null) {
    const parts = [];
    if (masterStep !== null) parts.push(`Master step ${fmtInt(masterStep)}`);
    if (Number.isFinite(run.total_steps) && run.total_steps > 0) {
      let pct = "";
      if (Number.isFinite(progressStep) && progressStep >= 0) {
        const rawPct = Math.min(100, Math.max(0, (progressStep / run.total_steps) * 100));
        const formatted =
          rawPct >= 100 || Number.isInteger(rawPct)
            ? `${Math.round(rawPct)}%`
            : `${rawPct.toFixed(1)}%`;
        pct = ` (${formatted})`;
      }
      parts.push(`of ${fmtInt(run.total_steps)} ${stopOnEff ? "eff " : ""}steps${pct}`);
    }
    if (active && Number.isFinite(run.eta_seconds) && run.eta_seconds >= 0) {
      parts.push(`ETA ${duration(run.eta_seconds)}`);
    }
    el.textContent = parts.join(" · ") || "Effective federated steps";
    return;
  }

  if (Number.isFinite(run.total_steps) && run.total_steps > 0) {
    let pct = "";
    if (Number.isFinite(run.steps) && run.steps >= 0) {
      const rawPct = Math.min(100, Math.max(0, (run.steps / run.total_steps) * 100));
      const formatted =
        rawPct >= 100 || Number.isInteger(rawPct)
          ? `${Math.round(rawPct)}%`
          : `${rawPct.toFixed(1)}%`;
      pct = ` (${formatted})`;
    }
    const etaPart =
      active && Number.isFinite(run.eta_seconds) && run.eta_seconds >= 0
        ? ` · ETA ${duration(run.eta_seconds)}`
        : "";
    if (etaPart) {
      el.textContent = `of ${fmtInt(run.total_steps)} steps${pct}${etaPart}`;
    } else {
      el.textContent = `of ${fmtInt(run.total_steps)} configured steps${pct}`;
    }
  } else {
    el.textContent = "Completed global training updates";
  }
}
function renderFidCard(run) {
  const bestEl = $("best-fid");
  const detailEl = $("fid-detail");
  if (!bestEl || !detailEl) return;
  const observed =
    state.observedFid && state.observedFid.runId === run?.run_id
      ? state.observedFid
      : null;
  let bestFid = Number.isFinite(run?.best_fid) ? run.best_fid : null;
  let bestStep = Number.isFinite(run?.best_step) ? run.best_step : null;
  let latestFid = Number.isFinite(run?.latest_fid) ? run.latest_fid : null;
  if (observed) {
    if (bestFid === null || (Number.isFinite(observed.best_fid) && observed.best_fid < bestFid)) {
      bestFid = observed.best_fid;
      bestStep = observed.best_step;
    }
    if (latestFid === null && Number.isFinite(observed.latest_fid)) {
      latestFid = observed.latest_fid;
    }
  }
  bestEl.textContent = Number.isFinite(bestFid)
    ? bestFid.toFixed(2)
    : Number.isFinite(latestFid)
      ? latestFid.toFixed(2)
      : "—";
  detailEl.textContent =
    [
      Number.isFinite(bestStep) ? `Step ${fmt(bestStep)}` : null,
      Number.isFinite(latestFid) &&
      Number.isFinite(bestFid) &&
      Math.abs(latestFid - bestFid) > 0.01
        ? `Latest ${latestFid.toFixed(2)}`
        : null,
    ]
      .filter(Boolean)
      .join(" · ") || "No FID evaluations yet";
}
function syncEvaluationsJumpAndFid() {
  const evalSection = $("evaluations");
  const jumpLink = $("jump-evaluations");
  if (evalSection && jumpLink) {
    jumpLink.hidden = evalSection.hidden;
  }
  const items = $("evaluation-items");
  if (!items || !state.run) return;
  const runId = state.run.run_id;
  for (const li of items.querySelectorAll("li.evaluation-metric[data-metric]")) {
    const metricId = li.dataset.metric || "";
    if (!/(?:^|[/_.-])fid(?:\d|$|[/_.-])/i.test(metricId)) continue;
    const valNode = li.querySelector(".evaluation-value");
    if (!valNode) continue;
    const parsed = Number.parseFloat(valNode.textContent);
    if (!Number.isFinite(parsed)) continue;
    const stepsAttr = (li.dataset.steps || "").split(",").filter(Boolean);
    const lastStep = stepsAttr.length ? Number(stepsAttr[stepsAttr.length - 1]) : null;
    const step = Number.isFinite(lastStep) ? lastStep : null;
    if (!state.observedFid || state.observedFid.runId !== runId) {
      state.observedFid = {
        runId,
        best_fid: parsed,
        best_step: step,
        latest_fid: parsed,
      };
    } else {
      state.observedFid.latest_fid = parsed;
      if (!Number.isFinite(state.observedFid.best_fid) || parsed < state.observedFid.best_fid) {
        state.observedFid.best_fid = parsed;
        state.observedFid.best_step = step;
      }
    }
  }
  renderFidCard(state.run);
}
function renderHealthAlerts(run) {
  const container = $("health-alerts");
  const list = $("health-alerts-list");
  if (!container || !list) return;
  const alerts = collectHealthAlerts(run);
  state.currentAlerts = alerts;
  const visible = alerts.filter((alert) => !state.dismissedAlerts.has(alert));
  list.replaceChildren();
  if (!visible.length) {
    container.hidden = true;
    return;
  }
  for (const alert of visible) {
    const item = document.createElement("li");
    item.textContent = alert;
    list.append(item);
  }
  container.hidden = false;
}
function applyFederatedSnapshot(snap) {
  if (!snap || typeof snap !== "object") return;
  state.federated = snap;
  if (Array.isArray(snap.recent_events)) {
    state.swarmEvents = mergeSwarmEvents(state.swarmEvents, snap.recent_events);
  }
  if (state.run && snap.summary && typeof snap.summary === "object") {
    state.run = {
      ...state.run,
      federated: { ...(state.run.federated || {}), ...snap.summary },
    };
    updateRun(state.run, { skipSwarm: true });
  }
  const markersControl = $("swarm-markers-control");
  if (markersControl) markersControl.hidden = false;
  swarm.update(state.federated, state.run, state.swarmEvents);
  evaluations.setSwarmMarkers(state.swarmEvents, state.swarmMarkerMode);
  if (state.ready && state.charts.size > 0) render();
}
async function refreshFederated() {
  if (!state.run) return;
  const isFed =
    Boolean(state.run.federated) ||
    Boolean(state.federated) ||
    Object.keys(metricDefinitions()).some((id) => id.startsWith("federated/"));
  if (!isFed) {
    state.federated = null;
    state.swarmEvents = [];
    const markersControl = $("swarm-markers-control");
    if (markersControl) markersControl.hidden = true;
    swarm.update(null, state.run, []);
    evaluations.setSwarmMarkers([], "off");
    return;
  }
  const runID = state.run.run_id;
  const req = ++state.federatedRequest;
  try {
    const response = await api(`${base()}/federated`);
    if (state.run?.run_id !== runID || req !== state.federatedRequest) return;
    applyFederatedSnapshot(response.data);
  } catch {
    if (state.run?.run_id === runID && state.run.federated) {
      const markersControl = $("swarm-markers-control");
      if (markersControl) markersControl.hidden = false;
      swarm.update(null, state.run, state.swarmEvents);
    }
  }
}
function updateRun(run, { skipSwarm = false } = {}) {
  if (state.run && state.run.run_id !== run.run_id) {
    state.dismissedAlerts.clear();
    state.observedFid = null;
    state.federated = null;
    state.swarmEvents = [];
    swarm.reset();
    clearReceiptPolls();
    disarmStop();
  }
  state.run = run;
  const active = isRunActive(run);
  const fed = run.federated && typeof run.federated === "object" ? run.federated : null;
  evaluations.update(state.catalog, run);
  syncEvaluationsJumpAndFid();
  $("run-name").textContent =
    run.config?.name || run.name || "Training experiment";
  document.title = `${$("run-name").textContent} · HyperGAN`;
  if ($("run-id").textContent !== run.run_id) {
    $("run-id").textContent = run.run_id;
    $("run-id-status").textContent = "";
  }
  $("run-status").textContent = statusLabel(run.status);
  $("run-status").dataset.status = run.status || "unknown";

  const setPill = (id, text) => {
    const el = $(id);
    if (!el) return;
    el.textContent = text;
    el.hidden = !text;
  };
  setPill("run-topology-pill", formatTopologyPill(run.topology));
  const batchText =
    formatBatchPill(run) ||
    (Number.isFinite(run.global_batch_size)
      ? `Batch ${fmt(run.global_batch_size)}`
      : "");
  setPill("run-batch-pill", batchText);
  const hostPill = $("run-host-pill");
  if (hostPill) {
    const mirrorInfo = formatMirrorPill(run);
    if (mirrorInfo.text) {
      hostPill.textContent = mirrorInfo.text;
      hostPill.title = mirrorInfo.title;
      hostPill.dataset.mirrorState = mirrorInfo.state;
      hostPill.hidden = false;
    } else {
      const hostText = formatHostPill(run);
      hostPill.textContent = hostText;
      hostPill.title = hostText && run.remote && run.hostname ? `Remote host: ${run.hostname}` : "";
      delete hostPill.dataset.mirrorState;
      hostPill.hidden = !hostText;
    }
  }
  const evalPill = $("run-eval-pill");
  if (evalPill) {
    const evalInfo = formatEvalHeaderPill(run);
    evalPill.textContent = evalInfo.text;
    evalPill.hidden = !evalInfo.text;
    if (evalInfo.mode) evalPill.dataset.mode = evalInfo.mode;
    else delete evalPill.dataset.mode;
  }

  // 1. One step is a completed global training update, shared by all ranks
  // (or effective steps across master + merged workers in federated swarm mode).
  const effSteps = fed && Number.isFinite(fed.effective_steps) ? fed.effective_steps : null;
  const stepCardLabel = $("step-card-label");
  if (stepCardLabel) {
    stepCardLabel.textContent = effSteps !== null ? "Effective training steps" : "Completed training step";
  }
  $("step").textContent = effSteps !== null
    ? fmtInt(effSteps)
    : Number.isFinite(run.steps)
      ? fmtInt(run.steps)
      : "—";
  updateTotalStepsSubtext(run, active);

  // 2. Completed global training updates per second (or effective swarm it/s + speedup).
  const rawSps = Number.isFinite(run.steps_per_second)
    ? run.steps_per_second
    : null;
  const effSps =
    fed && Number.isFinite(fed.effective_steps_per_second) && fed.effective_steps_per_second > 0
      ? fed.effective_steps_per_second
      : null;
  const speedup =
    fed && Number.isFinite(fed.speedup_ratio) ? fed.speedup_ratio : null;
  const masterSps =
    fed && Number.isFinite(fed.master_steps_per_second)
      ? fed.master_steps_per_second
      : rawSps;
  const rateCardLabel = $("steps-rate-label");
  if (rateCardLabel) {
    rateCardLabel.textContent = effSps !== null ? "Effective steps per second" : "Training steps per second";
  }
  if (active) {
    if (effSps !== null) {
      $("steps-per-second").textContent = rate(effSps);
      if ($("steps-rate-note")) {
        const noteParts = [
          speedup !== null ? `${speedup.toFixed(2)}× vs master` : null,
          masterSps !== null ? `master ${rate(masterSps)} it/s` : null,
        ].filter(Boolean);
        $("steps-rate-note").textContent = run.training_paused_for_evaluation
          ? "Paused for active evaluation"
          : noteParts.join(" · ") || "Effective swarm updates/s";
      }
    } else {
      $("steps-per-second").textContent = rate(rawSps);
      if ($("steps-rate-note")) {
        $("steps-rate-note").textContent = run.training_paused_for_evaluation
          ? "Paused for active evaluation"
          : "Completed global training updates/s";
      }
    }
  } else {
    $("steps-per-second").textContent = "—";
    if ($("steps-rate-note")) {
      if (effSps !== null) {
        const speedupSuffix = speedup !== null ? ` (${speedup.toFixed(2)}×)` : "";
        $("steps-rate-note").textContent = `Last: ${rate(effSps)} eff it/s${speedupSuffix}`;
      } else {
        $("steps-rate-note").textContent =
          rawSps !== null
            ? `Last: ${rate(rawSps)} steps/s`
            : "Run inactive";
      }
    }
  }

  // 3. Samples per second (active-gated; global_batch_size already spans all ranks)
  const samplesRate = Number.isFinite(run.samples_per_second)
    ? run.samples_per_second
    : rawSps !== null && Number.isFinite(run.global_batch_size)
      ? rawSps * run.global_batch_size
      : null;
  if ($("samples-per-second")) {
    if (active) {
      $("samples-per-second").textContent = rate(samplesRate);
      if ($("samples-rate-note")) {
        $("samples-rate-note").textContent = Number.isFinite(run.global_batch_size)
          ? `Steps/s × global batch ${fmtInt(run.global_batch_size)}`
          : "Live sample throughput";
      }
    } else {
      $("samples-per-second").textContent = "—";
      if ($("samples-rate-note")) {
        $("samples-rate-note").textContent = Number.isFinite(samplesRate)
          ? `Last: ${rate(samplesRate)} samples/s`
          : "Run inactive";
      }
    }
  }

  // 4. Batch & topology
  if ($("batch-size")) {
    $("batch-size").textContent = Number.isFinite(run.global_batch_size)
      ? fmt(run.global_batch_size)
      : run.topology?.label || "—";
  }
  if ($("batch-topology")) {
    const topoParts = [
      ...deduplicatedTopologyParts(run.topology),
      run.batch_detail,
    ].filter(Boolean);
    $("batch-topology").textContent = topoParts.join(" · ") || "Global batch size";
  }

  // 5. Samples seen
  $("samples-seen").textContent = count(run.samples_seen);
  $("samples-seen").title = Number.isFinite(run.samples_seen)
    ? `${Number(run.samples_seen).toLocaleString()} samples`
    : "";
  $("samples-batch").textContent = Number.isFinite(run.global_batch_size)
    ? `${fmt(run.global_batch_size)} per completed update`
    : "Updates × global batch";

  // 6. Time training
  $("training-time").textContent = duration(run.training_seconds);

  const flops = run.estimated_training_flops;
  const hasFlops = Number.isInteger(flops) && flops >= 0;
  $("training-flops").textContent = hasFlops ? formatFlops(flops) : "—";
  $("training-flops").title = hasFlops
    ? "Across all ranks and attempts, including replayed updates. Samples supported PyTorch operations on the first two updates and every 257 updates thereafter."
    : "No estimate recorded";

  // 7. Durable checkpoint + FoldliteDB metric projection consistency
  const durable = Number.isFinite(run.last_durable_step)
    ? run.last_durable_step
    : null;
  $("durable").textContent = durable !== null ? fmtInt(durable) : "—";
  if ($("durable-note")) {
    $("durable-note").textContent = "Last saved training step";
  }
  const consistency = run.metric_consistency;
  const committedStepText =
    consistency && Number.isFinite(consistency.committed_step)
      ? fmtInt(consistency.committed_step)
      : null;
  $("metric-consistency").textContent = !consistency
    ? ""
    : consistency.status === "caught_up"
      ? `Metrics committed through step ${committedStepText ?? fmt(consistency.committed_step)} · view caught up`
      : consistency.status === "pending"
        ? `Metrics committed through step ${committedStepText ?? fmt(consistency.committed_step)} · view catching up`
        : `Metric projection status unavailable${committedStepText === null ? "" : ` · committed step ${committedStepText}`}`;

  // 10. Best FID & loss equilibrium indicators
  renderFidCard(run);
  syncSummaryIdeals();

  // Health & contention callouts
  renderHealthAlerts(run);

  // Federated Swarm section visibility & summary sync
  if (!skipSwarm) {
    const hasSwarm = Boolean(fed || state.federated);
    const markersControl = $("swarm-markers-control");
    if (markersControl) markersControl.hidden = !hasSwarm;
    swarm.update(state.federated, run, state.swarmEvents);
  }

  $("raw-events").href = `/api/v1${base()}/events`;
  for (const id of ["action-sample", "action-checkpoint", "action-stop"]) {
    const btn = $(id);
    if (btn) btn.hidden = !active;
  }
  if (!active) disarmStop();
}

function pollRequestReceipt(action, requestId) {
  if (typeof requestId !== "string" || !requestId || !state.run) return;
  const runId = state.run.run_id;
  const runBase = base();
  const label =
    action === "sample"
      ? "Sample"
      : action === "checkpoint"
        ? "Checkpoint"
        : "Stop";
  let attempts = 0;

  function scheduleNext() {
    if (state.pageHidden || state.run?.run_id !== runId || attempts >= 15) return;
    const timer = setTimeout(async () => {
      state.receiptTimers.delete(timer);
      if (state.pageHidden || state.run?.run_id !== runId) return;
      attempts++;
      try {
        const response = await fetch(
          `/api/v1${runBase}/requests/${encodeURIComponent(requestId)}`,
          { credentials: "same-origin" },
        );
        if (state.pageHidden || state.run?.run_id !== runId) return;
        if (response.status === 401) {
          showLogin();
          return;
        }
        if (response.status === 404 || !response.ok) return;
        const payload = await response.json();
        const rec =
          payload?.receipt && typeof payload.receipt === "object"
            ? payload.receipt
            : payload;
        const status = String(rec?.status || payload?.status || "").toLowerCase();
        const completed =
          status === "succeeded" ||
          status === "completed" ||
          rec?.completed === true ||
          payload?.completed === true;
        const rejected = status === "rejected" || status === "failed";
        if (completed) {
          const stepVal = Number.isFinite(rec?.step)
            ? rec.step
            : Number.isFinite(payload?.step)
              ? payload.step
              : null;
          notice(
            `${label} completed${stepVal !== null ? ` at step ${fmt(stepVal)}` : ""}.`,
          );
          if (action === "sample") {
            refreshArtifacts().catch(() => {});
          } else {
            api(runBase)
              .then((res) => {
                if (state.run?.run_id === runId) updateRun(res.data);
              })
              .catch(() => {});
          }
          return;
        }
        if (rejected) {
          notice(`${label} request rejected: ${rec?.error || payload?.error || "failed"}`);
          return;
        }
        scheduleNext();
      } catch {
        // Ignore transient network hiccups during background receipt check.
      }
    }, 1000);
    state.receiptTimers.add(timer);
  }

  scheduleNext();
}

async function refreshArtifacts() {
  if (!state.run) return;
  const runID = state.run.run_id;
  const request = (state.artifactRequest = (state.artifactRequest || 0) + 1);
  const result = await api(`${base()}/artifacts`);
  if (state.run?.run_id !== runID || request !== state.artifactRequest) return;
  const artifacts = result.data.artifacts || {};
  const signature = JSON.stringify([runID, artifacts]);
  if (signature === state.artifactSignature) return;
  state.artifactSignature = signature;
  renderArtifacts(artifacts);
}
const MAX_SAMPLE_GROUPS = 20;
// Preview retention spans the whole run: it keeps the first sample and thins the
// older ones rather than dropping them, and --preview-keep all keeps every
// published sample. This matches the service's bound on the index.
const MAX_SAMPLE_VERSIONS = 4096;
const provenanceStep = (artifact) => {
  const step = artifact.provenance?.step;
  return Number.isFinite(step) ? step : -1;
};
const provenanceSequence = (artifact) => {
  const sequence = artifact.provenance?.sample_sequence;
  return Number.isFinite(sequence) ? sequence : -1;
};
const isFinalSample = (artifact) => artifact.provenance?.final === true;
function foldRawTensors(groups) {
  // The JSON tensor published with an image grid is the same sample as numbers.
  // It belongs on that image's card as a download, not in a second group; a
  // tensor with no picture (numerical recipes) and the final sample keep theirs.
  for (const [key, group] of [...groups]) {
    if (group.modality !== "tensor") continue;
    const images = groups.get(`${group.name}\u0000image`);
    if (!images) continue;
    const byStep = new Map(
      images.versions.map((version) => [provenanceStep(version.artifact), version]),
    );
    const remaining = [];
    for (const version of group.versions) {
      const image = isFinalSample(version.artifact)
        ? undefined
        : byStep.get(provenanceStep(version.artifact));
      if (image && !image.tensor) image.tensor = version;
      else remaining.push(version);
    }
    if (remaining.length) group.versions = remaining;
    else groups.delete(key);
  }
}
// A slider position is not an identity: samples arrive and old ones can be
// pruned, so every position shifts. Pin the sample itself by the step it was
// taken at (with its sequence to break ties within one step).
const versionKey = ({ artifact }) =>
  `${provenanceStep(artifact)}\u0000${provenanceSequence(artifact)}`;
function sampleGroups(artifacts) {
  // Samples are indexed by a short stable name ('g' generated, 'x' real) and
  // grouped per modality so an image name shows one picture at a time.
  const groups = new Map();
  for (const [id, artifact] of Object.entries(artifacts)) {
    const name =
      typeof artifact.name === "string" && artifact.name ? artifact.name : id;
    const modality = artifact.modality || "unspecified";
    const key = `${name}\u0000${modality}`;
    if (!groups.has(key)) groups.set(key, { key, name, modality, versions: [] });
    groups.get(key).versions.push({ id, artifact });
  }
  for (const group of groups.values())
    group.versions.sort(
      (a, b) =>
        provenanceStep(a.artifact) - provenanceStep(b.artifact) ||
        // The run's finished sample is the newest version of its step.
        Number(isFinalSample(a.artifact)) - Number(isFinalSample(b.artifact)) ||
        provenanceSequence(a.artifact) - provenanceSequence(b.artifact) ||
        (a.id < b.id ? -1 : a.id > b.id ? 1 : 0),
    );
  foldRawTensors(groups);
  for (const group of groups.values()) {
    if (group.versions.length > MAX_SAMPLE_VERSIONS)
      group.versions = group.versions.slice(-MAX_SAMPLE_VERSIONS);
    group.latest = group.versions[group.versions.length - 1];
  }
  return [...groups.values()].sort(
    (a, b) =>
      provenanceStep(b.latest.artifact) - provenanceStep(a.latest.artifact) ||
      Number(b.modality === "image") - Number(a.modality === "image") ||
      (a.name < b.name ? -1 : a.name > b.name ? 1 : 0),
  );
}
function syncPeerSampleGroups(sourceGroup, chosenIndex, { followLatest = false } = {}) {
  if (!$("sync-samples")?.checked) return;
  const chosenVersion = sourceGroup.versions[chosenIndex];
  if (!chosenVersion) return;
  const targetStep = provenanceStep(chosenVersion.artifact);
  if (targetStep < 0) return;
  for (const [key, controller] of state.sampleControllers) {
    if (key === sourceGroup.key || controller.group.versions.length <= 1) continue;
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < controller.group.versions.length; i++) {
      const s = provenanceStep(controller.group.versions[i].artifact);
      if (s < 0) continue;
      const dist = Math.abs(s - targetStep);
      if (dist <= bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0) {
      controller.setIndex(bestIdx, {
        fromSync: true,
        followLatest:
          followLatest && bestIdx === controller.group.versions.length - 1,
      });
    }
  }
}
function refreshLightbox() {
  const dialog = $("sample-lightbox");
  if (!dialog?.open || !state.lightboxGroupKey) return;
  const controller = state.sampleControllers.get(state.lightboxGroupKey);
  if (!controller) {
    dialog.close();
    return;
  }
  const idx = controller.currentIndex();
  const version = controller.group.versions[idx];
  const path = version && gridImagePath(version);
  if (!path) {
    dialog.close();
    return;
  }
  const { artifact } = version;
  const step = artifact.provenance?.step;
  const seq = artifact.provenance?.sample_sequence;
  $("lightbox-name").textContent = controller.group.name;
  $("lightbox-caption").textContent = [
    `Step ${fmt(step)}`,
    Number.isFinite(seq) ? `seq ${fmt(seq)}` : null,
    `Version ${idx + 1} of ${controller.group.versions.length}`,
    artifact.width && artifact.height ? `${artifact.width} × ${artifact.height} px` : null,
  ]
    .filter(Boolean)
    .join(" · ");
  const img = $("lightbox-image");
  if (img.getAttribute("src") !== path) img.src = path;
  img.alt = `Sample ${controller.group.name} full-scale preview at step ${fmt(step)}`;
  $("lightbox-prev").disabled = idx <= 0;
  $("lightbox-next").disabled = idx >= controller.group.versions.length - 1;
  if (!dialog.contains(document.activeElement) || document.activeElement?.disabled) $("lightbox-close")?.focus();
}
function openLightbox(groupKey) {
  const dialog = $("sample-lightbox");
  const controller = state.sampleControllers.get(groupKey);
  if (!dialog || !controller) return;
  const version = controller.group.versions[controller.currentIndex()];
  if (!version || !gridImagePath(version)) return;
  state.lightboxGroupKey = groupKey;
  if (!dialog.open) dialog.showModal();
  refreshLightbox();
}
function stepLightbox(delta) {
  if (!state.lightboxGroupKey) return;
  const controller = state.sampleControllers.get(state.lightboxGroupKey);
  if (!controller) return;
  const next = controller.currentIndex() + delta;
  if (next < 0 || next >= controller.group.versions.length) return;
  controller.userStepTo(next);
}
function renderArtifacts(artifacts) {
  const list = $("artifact-items");
  const ranked = sampleGroups(artifacts);
  // A peer can become the newest group mid-drag. Keep existing cards in place
  // while a slider is in use, even at the visible group limit.
  if (list.querySelector(".sample-slider:focus, .sample-slider:active")) {
    const order = new Map(Array.from(list.children, (card, i) => [card.dataset.key, i]));
    ranked.sort((a, b) =>
      (order.get(a.key) ?? MAX_SAMPLE_GROUPS) - (order.get(b.key) ?? MAX_SAMPLE_GROUPS));
  }
  const groups = ranked.slice(0, MAX_SAMPLE_GROUPS);
  const visible = new Set(groups.map((group) => group.key));
  for (const [key, controller] of state.sampleControllers) {
    if (!visible.has(key)) {
      controller.card.remove();
      state.sampleControllers.delete(key);
    }
  }
  const emptyGuide = $("sample-empty");
  if (emptyGuide) {
    if (!groups.length) {
      emptyGuide.hidden = false;
      const previewEvery = state.run?.config?.run?.preview_every ?? state.run?.preview_every;
      if (previewEvery === 0) {
        $("sample-empty-title").textContent = "Periodic previews disabled";
        $("sample-empty-description").textContent =
          "This run was configured with preview generation disabled (--no-previews or preview_every = 0). Click the 'Sample' button in the header above to generate an on-demand preview at the next update boundary.";
      } else {
        $("sample-empty-title").textContent = "No samples generated yet";
        $("sample-empty-description").textContent =
          "Waiting for the first sample cadence, or click 'Sample' in the header above to request an immediate preview.";
      }
    } else {
      emptyGuide.hidden = true;
    }
  }
  $("artifacts").hidden = false;
  groups.forEach((group, groupIndex) => {
    let controller = state.sampleControllers.get(group.key);
    if (!controller) {
      controller = createSampleGroup(group);
      state.sampleControllers.set(group.key, controller);
    }
    controller.update(group, groupIndex);
    const atIndex = list.children[groupIndex];
    if (atIndex !== controller.card) list.insertBefore(controller.card, atIndex ?? null);
  });
  refreshLightbox();
}
function createSampleGroup(group) {
  const li = document.createElement("li");
  li.dataset.key = group.key;
  li.dataset.sample = group.name;
  li.dataset.modality = group.modality;
  const info = document.createElement("div");
  const heading = document.createElement("strong");
  heading.className = "sample-name";
  heading.textContent = group.name;
  const details = document.createElement("span");
  info.append(heading, details);
  li.append(info);
  const body = document.createElement("div");
  body.className = "sample-body";
  li.append(body);
  let index = 0;
  // Requests count slider moves; `displayed` is the newest one on screen.
  let requested = 0;
  let displayed = 0;

  function setIndex(
    chosen,
    { fromSync = false, followLatest = false, prefetchRadius = IMAGE_PREFETCH } = {},
  ) {
    if (followLatest || chosen === group.versions.length - 1) {
      state.sampleVersions.delete(group.key);
    } else {
      state.sampleVersions.set(group.key, versionKey(group.versions[chosen]));
    }
    show(chosen, fromSync ? 0 : prefetchRadius);
    if (state.lightboxGroupKey === group.key) refreshLightbox();
  }

  function userStepTo(chosen) {
    const isLatest = chosen === group.versions.length - 1;
    setIndex(chosen, { followLatest: isLatest, prefetchRadius: IMAGE_PREFETCH });
    syncPeerSampleGroups(group, chosen, { followLatest: isLatest });
  }

  const history = document.createElement("div");
  history.className = "sample-history";
  const slider = document.createElement("input");
  slider.type = "range";
  slider.min = "0";
  slider.step = "1";
  slider.className = "sample-slider";
  slider.setAttribute("aria-label", `${group.name} sample history`);
  const position = document.createElement("span");
  position.className = "sample-position";
  const latestButton = document.createElement("button");
  latestButton.type = "button";
  latestButton.className = "secondary sample-latest";
  latestButton.textContent = "Latest";
  latestButton.onclick = () => userStepTo(group.versions.length - 1);
  slider.oninput = () => userStepTo(Number(slider.value));
  history.append(slider, position, latestButton);

  function update(nextGroup, groupIndex) {
    group = nextGroup;
    const lastIndex = group.versions.length - 1;
    slider.max = String(lastIndex);
    if (lastIndex === 0) history.remove();
    else if (!history.parentNode) li.append(history);

    // Follow latest unless the user pinned a version that is still retained.
    const pinned = state.sampleVersions.get(group.key);
    const pinnedIndex = pinned === undefined ? -1 :
      group.versions.findIndex((version) => versionKey(version) === pinned);
    if (pinnedIndex < 0) state.sampleVersions.delete(group.key);
    show(pinnedIndex < 0 ? lastIndex : pinnedIndex, groupIndex === 0 ? IMAGE_PREFETCH : 2);
  }
  function show(chosen, prefetchRadius = IMAGE_PREFETCH) {
    index = chosen;
    slider.value = String(chosen);
    const version = group.versions[index];
    const { artifact } = version;
    const step = artifact.provenance?.step;
    const shape = artifact.shape || artifact.metadata?.shape;
    details.textContent = [
      sampleKind(group, artifact),
      `Step ${fmt(step)}`,
      Array.isArray(shape) ? `Shape ${shape.join(" × ")}` : null,
      artifact.bytes !== undefined ? `${fmt(artifact.bytes)} bytes` : null,
    ]
      .filter(Boolean)
      .join(" · ");
    if (history.parentNode) {
      const latest = index === group.versions.length - 1;
      position.textContent =
        `Version ${index + 1} of ${group.versions.length} · step ${fmt(step)}` +
        (latest ? " · latest" : "");
      latestButton.hidden = latest;
    }
    // Keep the picture on screen until the chosen one is decoded, then swap;
    // a frame that finishes while the slider moves on is shown only if it is
    // newer than what is on screen, so dragging still gives feedback.
    const request = ++requested;
    const path = gridImagePath(version);
    if (!path || cachedImage(path) || !body.hasChildNodes()) {
      display(request, version);
      if (path && prefetchRadius > 0) prefetchImages(group, index, prefetchRadius);
      return;
    }
    prefetchImages(group, index, prefetchRadius);
    body.setAttribute("aria-busy", "true");
    imageEntry(path).promise.then((loaded) => {
      // A load dropped or failed after the slider moved on shows nothing; a
      // failed chosen picture renders so the card can say it is unavailable.
      if (!loaded && request !== requested) return;
      if (request > displayed && body.isConnected) display(request, version);
    });
  }
  function display(request, version) {
    displayed = request;
    if (request === requested) body.removeAttribute("aria-busy");
    // Detach first so the decoded picture on screen can be reused rather than
    // copied; nothing paints between the two calls.
    body.replaceChildren();
    body.append(sampleVersion(group, version));
  }
  return {
    card: li,
    get group() { return group; },
    currentIndex: () => index,
    update,
    setIndex,
    userStepTo,
  };
}
// Decoded sample images by URL, least recently used first. Scrubbing swaps in
// an already decoded picture, and the neighbours of the slider position are
// fetched ahead. Bounded by entry count and by decoded pixels.
const IMAGE_CACHE_ENTRIES = 64;
const IMAGE_CACHE_PIXELS = 64 * 1024 * 1024;
const IMAGE_PREFETCH = 4;
const IMAGE_LOADS = 4;
const imageCache = new Map();
let imageQueue = [];
let imageLoads = 0;
function gridImagePath({ id, artifact }) {
  if (
    artifact.status === "unavailable" ||
    artifact.modality !== "image" || artifact.media_type !== "image/png" ||
    !Number.isSafeInteger(artifact.bytes) || artifact.bytes <= 0 || artifact.bytes > 8388608 ||
    ![artifact.width, artifact.height].every((n) => Number.isSafeInteger(n) && n > 0 && n <= 4096) ||
    artifact.width * artifact.height > 4194304
  )
    return null;
  return `/api/v1${base()}/artifacts/${encodeURIComponent(id)}`;
}
function cachedImage(path) {
  const entry = imageCache.get(path);
  if (!entry?.image) return null;
  imageCache.delete(path);
  imageCache.set(path, entry);
  return entry.image;
}
function imageEntry(path, pixels = 0) {
  let entry = imageCache.get(path);
  if (!entry) {
    entry = { path, pixels, owner: null, started: false, image: null };
    entry.promise = new Promise((resolve) => (entry.resolve = resolve));
    imageCache.set(path, entry);
  }
  return entry;
}
function prefetchImages(group, index, radius = IMAGE_PREFETCH) {
  // The chosen picture first, then its neighbours nearest first. Queued loads
  // this card no longer wants are dropped before they start.
  const wanted = [];
  for (let offset = 0; offset <= radius; offset++)
    for (const at of offset ? [index + offset, index - offset] : [index]) {
      const version = group.versions[at];
      const path = version && gridImagePath(version);
      if (path)
        wanted.push(
          imageEntry(path, version.artifact.width * version.artifact.height),
        );
    }
  const keep = new Set(wanted);
  imageQueue = imageQueue.filter((entry) => {
    if (entry.owner !== group.key || keep.has(entry)) return true;
    imageCache.delete(entry.path);
    entry.resolve(false);
    return false;
  });
  const fresh = wanted.filter((entry) => !entry.started && !entry.image);
  for (const entry of fresh) entry.owner = group.key;
  imageQueue = [...fresh, ...imageQueue.filter((entry) => !keep.has(entry))];
  pumpImages();
}
function pumpImages() {
  while (imageLoads < IMAGE_LOADS && imageQueue.length) {
    const entry = imageQueue.shift();
    const image = new Image();
    image.decoding = "async";
    image.src = entry.path;
    imageLoads++;
    decodeImage(entry, image).finally(() => {
      imageLoads--;
      pumpImages();
    });
  }
}
function adoptImage(path, image, pixels) {
  // A picture rendered straight into a card is also the cache's copy, so the
  // same URL is not fetched twice.
  const entry = imageEntry(path, pixels);
  if (entry.started || entry.image) return;
  imageQueue = imageQueue.filter((queued) => queued !== entry);
  decodeImage(entry, image);
}
function decodeImage(entry, image) {
  entry.started = true;
  return image.decode().then(
    () => {
      entry.image = image;
      entry.pixels = image.naturalWidth * image.naturalHeight;
      trimImageCache();
      entry.resolve(true);
    },
    () => {
      // Rendering the <img> itself reports the failure in the card.
      if (imageCache.get(entry.path) === entry) imageCache.delete(entry.path);
      entry.resolve(false);
    },
  );
}
function trimImageCache() {
  let entries = 0;
  let pixels = 0;
  for (const entry of imageCache.values())
    if (entry.image) {
      entries++;
      pixels += entry.pixels;
    }
  for (const [path, entry] of imageCache) {
    if (entries <= IMAGE_CACHE_ENTRIES && pixels <= IMAGE_CACHE_PIXELS) break;
    if (!entry.image || entry.image.isConnected) continue;
    imageCache.delete(path);
    entries--;
    pixels -= entry.pixels;
  }
}
function sampleKind(group, artifact) {
  // Say what the file is, not which internal role/modality pair produced it.
  if (group.modality === "image") return "Image grid";
  if (group.modality === "tensor" && artifact.role === "sample")
    return isFinalSample(artifact)
      ? "Final sample · raw generator output (JSON numbers)"
      : "Raw generator output (JSON numbers)";
  return [artifact.role || "Artifact", group.modality, artifact.media_type || "unknown type"]
    .join(" · ");
}
function sampleVersion(group, { id, artifact, tensor }) {
  const fragment = document.createDocumentFragment();
  if (artifact.status === "unavailable") {
    const reason = document.createElement("p");
    reason.textContent = artifact.reason || "Artifact unavailable";
    fragment.append(reason);
    return fragment;
  }
  const path = `/api/v1${base()}/artifacts/${encodeURIComponent(id)}`;
  const shape = artifact.shape || artifact.metadata?.shape;
  const controls = document.createElement("div");
  controls.className = "artifact-controls";
  const download = document.createElement("a");
  download.href = path;
  download.download =
    artifact.media_type === "application/json" ? "samples.json" : "artifact";
  download.className = "text-link";
  download.textContent = "Download";
  controls.append(download);
  if (gridImagePath({ id, artifact })) {
    // A decoded picture from the cache paints at once; anything else loads as usual.
    const cached = cachedImage(path);
    const image = cached
      ? cached.isConnected ? cached.cloneNode() : cached
      : document.createElement("img");
    image.className = "image-grid";
    image.alt = `Sample ${group.name} image grid at step ${fmt(artifact.provenance?.step)}`;
    image.width = artifact.width;
    image.height = artifact.height;
    image.decoding = "async";
    if (image.getAttribute("src") !== path) image.src = path;
    if (!cached) adoptImage(path, image, artifact.width * artifact.height);
    image.onclick = () => openLightbox(group.key);
    image.onerror = () => {
      const error = document.createElement("p");
      error.textContent = "Image unavailable or removed by preview retention.";
      image.replaceWith(error);
    };
    fragment.append(image);
    download.download = "grid.png";
    const zoomBtn = document.createElement("button");
    zoomBtn.type = "button";
    zoomBtn.className = "text-button sample-zoom";
    zoomBtn.textContent = "Zoom";
    zoomBtn.addEventListener("click", () => openLightbox(group.key));
    controls.append(zoomBtn);
    if (tensor) {
      controls.append(rawTensorLink(tensor));
      fragment.append(
        note(
          "The raw tensor is the same sample as numbers: the values this grid was drawn from, for analysis outside the viewer.",
        ),
      );
    }
  }
  const previewable =
    artifact.modality === "tensor" &&
    artifact.media_type === "application/json" &&
    Number.isSafeInteger(artifact.bytes) &&
    artifact.bytes <= 8388608 &&
    Array.isArray(shape) &&
    shape.length > 0 &&
    shape.length <= 8 &&
    shape.every((n) => Number.isSafeInteger(n) && n > 0) &&
    shape.reduce((a, b) => a * b, 1) <= 262144;
  if (artifact.modality === "tensor")
    fragment.append(
      note(
        (artifact.role !== "sample"
          ? "Raw numbers as JSON. "
          : isFinalSample(artifact)
            ? "The sample saved when the run finished, as raw numbers straight from the generator. "
            : "The generator's output for this step as raw numbers, with no picture to draw from it. ") +
          (previewable
            ? '"Preview numbers" shows the first values; Download saves the whole tensor as JSON.'
            : "Numeric preview supports JSON tensors up to 8 MiB and 262,144 values. Download this tensor to inspect it."),
      ),
    );
  if (previewable) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "secondary";
    button.textContent = "Preview numbers";
    const preview = document.createElement("pre");
    preview.className = "numeric-preview";
    preview.hidden = true;
    button.onclick = async () => {
      if (!preview.hidden) {
        preview.hidden = true;
        button.textContent = "Preview numbers";
        return;
      }
      button.disabled = true;
      try {
        preview.textContent = await numericalPreview(path, shape);
        preview.hidden = false;
        button.textContent = "Hide numbers";
      } catch (error) {
        preview.textContent = error.message;
        preview.hidden = false;
      } finally {
        button.disabled = false;
      }
    };
    controls.append(button);
    fragment.append(preview);
  }
  fragment.append(controls);
  return fragment;
}
function note(text) {
  const paragraph = document.createElement("p");
  paragraph.className = "sample-note";
  paragraph.textContent = text;
  return paragraph;
}
function rawTensorLink({ id, artifact }) {
  const shape = artifact.shape || artifact.metadata?.shape;
  const link = document.createElement("a");
  link.href = `/api/v1${base()}/artifacts/${encodeURIComponent(id)}`;
  link.download = "samples.json";
  link.className = "text-link raw-tensor";
  link.textContent = Array.isArray(shape)
    ? `Download raw tensor (JSON, shape ${shape.join(" × ")})`
    : "Download raw tensor (JSON)";
  return link;
}
async function numericalPreview(path, shape) {
  const response = await fetch(path, { credentials: "same-origin" });
  if (!response.ok)
    throw new Error(`Artifact unavailable (${response.status})`);
  const reader = response.body.getReader();
  const chunks = [];
  let bytes = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    bytes += value.length;
    if (bytes > 8388608) {
      await reader.cancel();
      throw new Error("Preview exceeds 8 MiB; use Download.");
    }
    chunks.push(value);
  }
  const buffer = new Uint8Array(bytes);
  let offset = 0;
  for (const chunk of chunks) {
    buffer.set(chunk, offset);
    offset += chunk.length;
  }
  const payload = JSON.parse(
    new TextDecoder("utf-8", { fatal: true }).decode(buffer),
  );
  if (
    !Array.isArray(payload.shape) ||
    JSON.stringify(payload.shape) !== JSON.stringify(shape)
  )
    throw new Error("Artifact shape differs from its descriptor.");
  const flat = [];
  function visit(value, depth) {
    if (depth > 8 || flat.length > 262144)
      throw new Error("Numerical preview exceeds its shape limit.");
    if (depth < shape.length) {
      if (!Array.isArray(value) || value.length !== shape[depth])
        throw new Error("Artifact values differ from its shape.");
      for (const item of value) visit(item, depth + 1);
    } else if (typeof value === "number" && Number.isFinite(value))
      flat.push(value);
    else
      throw new Error(
        "Artifact contains unsupported numerical values; use Download.",
      );
  }
  visit(payload.samples, 0);
  if (flat.length !== shape.reduce((a, b) => a * b, 1))
    throw new Error("Artifact values differ from its shape.");
  return `${flat.slice(0, 128).map(String).join(", ")}${flat.length > 128 ? `\nShowing 128 of ${flat.length} values.` : ""}`;
}
function countScalarMetrics() {
  return Object.values(metricDefinitions()).filter((d) =>
    isScalarTrainingMetric(d),
  ).length;
}
function updateMetricCount(totalAvailable = countScalarMetrics()) {
  const el = $("metric-count");
  if (!el) return;
  el.textContent = `${state.selected.size} / ${MAX_CHART_SERIES}`;
  el.title = `${state.selected.size} selected of ${totalAvailable} available metrics`;
  el.dataset.selected = String(state.selected.size);
  el.dataset.total = String(totalAvailable);
}
function buildMetricOption(id, definition, onSelectionChange) {
  const ideal = idealFor(id, definition);
  const label = document.createElement("label");
  label.className = "metric-option";
  label.title = [definition.description || "", ideal?.tooltip || ""].filter(Boolean).join(" · ");
  const input = document.createElement("input");
  input.type = "checkbox";
  input.checked = state.selected.has(id);
  input.value = id;
  input.setAttribute("aria-label", definition.label || id);
  input.addEventListener("change", () => {
    if (input.checked && state.selected.size >= MAX_CHART_SERIES) {
      input.checked = false;
      notice("Choose at most 8 metrics for this view.");
      return;
    }
    input.checked ? state.selected.add(id) : state.selected.delete(id);
    onSelectionChange?.();
    updateMetricCount();
    updatePresetButtons();
    syncUrlState();
    reconfigure();
  });
  const text = document.createElement("span");
  text.className = "metric-option-body";
  const head = document.createElement("span");
  head.className = "metric-option-head";
  const title = document.createElement("span");
  title.className = "metric-option-label";
  title.textContent = definition.label || id;
  head.append(title);
  const badge = createIdealBadge(ideal, { compact: true, decorative: true });
  if (badge) head.append(badge);
  const small = document.createElement("small");
  small.textContent = id;
  text.append(head, small);
  label.append(input, text);
  return label;
}
function renderCatalog() {
  const search = ($("search")?.value || "").trim().toLowerCase();
  const groups = groupCatalogMetrics(metricDefinitions());
  const totalAvailable = groups.reduce((acc, g) => acc + g.metrics.length, 0);
  updateMetricCount(totalAvailable);

  const list = $("metric-list");
  list.replaceChildren();
  let renderedCount = 0;

  for (const group of groups) {
    const matching = search
      ? group.metrics.filter(({ id, definition }) =>
          `${id} ${definition.label || ""}`.toLowerCase().includes(search),
        )
      : group.metrics;
    if (!matching.length) continue;
    renderedCount += matching.length;

    if (group.key === "core") {
      const container = document.createElement("div");
      container.className = "metric-group-core";
      container.dataset.group = group.key;
      if (groups.length > 1) {
        const heading = document.createElement("div");
        heading.className = "metric-group-heading";
        const title = document.createElement("span");
        title.className = "metric-group-title";
        title.textContent = group.title;
        const countEl = document.createElement("span");
        countEl.className = "metric-group-count";
        countEl.textContent = String(matching.length);
        heading.append(title, countEl);
        container.append(heading);
      }
      for (const { id, definition } of matching) {
        container.append(buildMetricOption(id, definition));
      }
      list.append(container);
    } else {
      const details = document.createElement("details");
      details.className = "metric-group";
      details.dataset.group = group.key;
      details.open = Boolean(search) || state.openMetricGroups.has(group.key);

      const summary = document.createElement("summary");
      summary.className = "metric-group-summary";
      const title = document.createElement("span");
      title.className = "metric-group-title";
      title.textContent = group.title;
      const meta = document.createElement("span");
      meta.className = "metric-group-meta";
      const selectedBadge = document.createElement("span");
      selectedBadge.className = "metric-group-selected";
      const countEl = document.createElement("span");
      countEl.className = "metric-group-count";
      countEl.textContent = String(matching.length);

      const syncGroupBadge = () => {
        const selectedInGroup = matching.filter(({ id }) =>
          state.selected.has(id),
        ).length;
        selectedBadge.textContent = `${selectedInGroup} selected`;
        selectedBadge.hidden = selectedInGroup === 0;
      };
      syncGroupBadge();

      meta.append(selectedBadge, countEl);
      summary.append(title, meta);

      const itemsEl = document.createElement("div");
      itemsEl.className = "metric-group-items";
      for (const { id, definition } of matching) {
        itemsEl.append(buildMetricOption(id, definition, syncGroupBadge));
      }

      details.addEventListener("toggle", () => {
        if (($("search")?.value || "").trim()) return;
        if (details.open) state.openMetricGroups.add(group.key);
        else state.openMetricGroups.delete(group.key);
      });

      details.append(summary, itemsEl);
      list.append(details);
    }
  }

  if (!renderedCount && search) {
    const empty = document.createElement("p");
    empty.className = "metric-empty";
    empty.textContent = "No matching metrics.";
    list.append(empty);
  }
  updatePresetButtons();
}
async function fetchRunMetadata(runBase) {
  const [runRes, catalogRes, viewsRes] = await Promise.allSettled([
    api(runBase),
    api(`${runBase}/metrics/catalog`),
    api(`${runBase}/views`),
  ]);
  if (runRes.status === "fulfilled") updateRun(runRes.value.data);
  if (runRes.status === "rejected") throw runRes.reason;
  if (catalogRes.status === "rejected") throw catalogRes.reason;
  if (viewsRes.status === "rejected") throw viewsRes.reason;
  return { run: runRes.value, catalog: catalogRes.value, views: viewsRes.value };
}
async function metadata(expectedEpoch = state.epoch, prefetched = null) {
  const { run, catalog, views } = prefetched || (await fetchRunMetadata(base()));
  if (expectedEpoch !== state.epoch) return;
  updateRun(run.data);
  state.catalog = catalog.data;
  syncSummaryIdeals();
  evaluations.update(state.catalog, state.run);
  syncEvaluationsJumpAndFid();
  state.map = views.data.map_revision;
  evaluations
    .refresh(views.data.streams || [])
    .then(() => syncEvaluationsJumpAndFid())
    .catch((error) => notice(error.message));
  if (views.data.discovery_error) notice(views.data.discovery_error);
  state.selected = new Set(
    [...state.selected].filter((id) => isScalarTrainingMetric(metricDefinitions()[id])),
  );
  renderCatalog();
  // Populate Model & configuration and Samples/artifacts in parallel so chart
  // bootstrap is never blocked waiting on artifact or model payloads.
  model.invalidate();
  model
    .load()
    .catch((error) => notice(error.message))
    .finally(() => alignPendingHashScroll("model"));
  refreshArtifacts().catch((error) => notice(error.message));
  artifactFiles
    .refresh()
    .catch(() => {})
    .finally(() => alignPendingHashScroll("artifactFiles"));
  refreshFederated().catch(() => {});
}
function resolveHashScrollTarget(hash) {
  if (hash === "#model" || hash === "#model-section") return "model-section";
  if (hash === "#artifact-files") return "artifact-files";
  if (hash === "#artifacts") return "artifacts";
  if (hash === "#evaluations") return "evaluations";
  if (hash === "#swarm") return "swarm";
  return null;
}
function cancelPendingHashScroll() {
  state.pendingHashScroll = null;
}
function alignPendingHashScroll(doneKey = null) {
  const pending = state.pendingHashScroll;
  if (!pending) return;
  if (doneKey) pending.waiting.delete(doneKey);
  if ($("workspace")?.hidden) return;
  const targetId = pending.targetId;
  const shouldClear = pending.waiting.size === 0;
  requestAnimationFrame(() => {
    if (state.pendingHashScroll !== pending) return;
    const target = $(targetId);
    if (target && !target.hidden) target.scrollIntoView({ block: "start" });
    if (shouldClear) state.pendingHashScroll = null;
  });
}
function resolveRunId(fallbackRunId) {
  const match = location.pathname.match(/\/runs\/([^/]+)/);
  if (match) {
    return decodeURIComponent(match[1]);
  }
  return fallbackRunId;
}
async function connect() {
  connection("Connecting…");
  const initialSearch = location.search;
  const hashTarget = resolveHashScrollTarget(location.hash);
  state.pendingHashScroll = hashTarget
    ? { targetId: hashTarget, waiting: new Set(["bootstrap", "model", "artifactFiles"]) }
    : null;
  let runId = resolveRunId(null);
  let prefetched = null;
  if (runId) {
    const [capRes, metaRes] = await Promise.allSettled([
      api("/capabilities"),
      fetchRunMetadata(`/runs/${encodeURIComponent(runId)}`),
    ]);
    if (capRes.status === "fulfilled") {
      state.adaptiveStreaming = Boolean(
        capRes.value.data?.streaming?.framing?.includes("adaptive"),
      );
    }
    if (metaRes.status === "rejected") throw metaRes.reason;
    prefetched = metaRes.value;
  } else {
    const capability = await api("/capabilities");
    state.adaptiveStreaming = Boolean(
      capability.data?.streaming?.framing?.includes("adaptive"),
    );
    runId = resolveRunId(capability.data.run_id);
    if (!runId) {
      waitForRun();
      return;
    }
    prefetched = await fetchRunMetadata(`/runs/${encodeURIComponent(runId)}`);
  }
  await metadata(state.epoch, prefetched);
  state.skipNextReadyRefresh = !state.stream;
  const parsedView = parseViewQuery(initialSearch, metricDefinitions());
  state.selected = new Set(parsedView.selected);
  state.stepFrom = parsedView.stepFrom;
  state.stepTo = parsedView.stepTo;
  if ($("scale")) $("scale").value = parsedView.scale;
  if ($("smoothing")) $("smoothing").value = parsedView.smooth;
  if ($("step-from")) {
    $("step-from").value = parsedView.stepFrom === null ? "" : String(parsedView.stepFrom);
  }
  if ($("step-to")) {
    $("step-to").value = parsedView.stepTo === null ? "" : String(parsedView.stepTo);
  }
  state.urlSyncReady = true;
  renderCatalog();
  $("login").hidden = true;
  $("workspace").hidden = false;
  alignPendingHashScroll();
  state.bucket = initialBucket(state.run.steps);
  await reconfigure();
}
function waitForRun() {
  stopStream();
  $("login").hidden = true;
  $("workspace").hidden = false;
  $("run-name").textContent = "Waiting for training";
  $("run-status").textContent = "Waiting";
  $("coverage").textContent =
    "This server is ready. The experiment will appear when training starts.";
  connection("Waiting for run");
  const stream = new EventSource("/api/v1/stream");
  state.stream = stream;
  stream.addEventListener("metadata", () => {
    stream.close();
    connect().catch((error) => notice(error.message));
  });
  stream.onerror = () => {
    stream.close();
    connection("Disconnected · reconnecting", "error");
    state.retry = setTimeout(
      () => connect().catch((error) => notice(error.message)),
      2000,
    );
  };
}
function requestPath() {
  const params = new URLSearchParams({
    series: viewSelection().sort().join(","),
    bucket_steps: String(state.bucket),
  });
  if (state.stepFrom !== null) params.set("step_from", state.stepFrom);
  if (state.stepTo !== null) params.set("step_to", state.stepTo);
  return `${base()}/views/${state.map}/bootstrap?${params}`;
}
async function reconfigure({ coarser = false } = {}) {
  const epoch = ++state.epoch;
  stopStream();
  state.worker?.close();
  state.worker = new ViewWorker();
  state.ready = false;
  state.pending = false;
  state.bootstrapSignal = false;
  state.cursor = null;
  state.sequence = 0;
  state.queue = Promise.resolve();
  state.queueCount = 0;
  state.queueBytes = 0;
  state.gapTracker = createGapTracker();
  state.streamCadence = null;
  if (coarser) {
    state.bucket = coarserBucket(state.bucket, state.run?.steps);
    state.coarsenAttempts++;
  } else state.coarsenAttempts = 0;
  state.groups.clear();
  $("stream-position").textContent = "Loading history";
  delete $("stream-position").dataset.projection;
  render();
  $("coverage").textContent = "Preparing bounded history…";
  connection("Loading history…");
  if (!viewSelection().length) {
    $("coverage").textContent = "No metrics selected";
    alignPendingHashScroll("bootstrap");
    openStream(epoch);
    return;
  }
  // Wait for ready before loading history so completion notifications cannot
  // race subscription registration, and startup performs a single request.
  openStream(epoch);
}
async function loadBootstrap(epoch) {
  if (epoch !== state.epoch || state.pending || state.ready) return;
  state.pending = true;
  try {
    const response = await api(requestPath());
    if (epoch !== state.epoch) return;
    if (response.status === 202) {
      $("coverage").textContent =
        "Indexing history · waiting for stream notification";
      return;
    }
    const bootstrap = response.data;
    const result = await state.worker.call({
      op: "bootstrap",
      bootstrap,
      selected: viewSelection(),
      stepFrom: state.stepFrom,
      stepTo: state.stepTo,
    });
    if (epoch !== state.epoch) return;
    state.groups.clear();
    for (const group of result.groups)
      state.groups.set(JSON.stringify(group.key), group);
    state.cursor = result.cursor;
    state.sequence = result.projection_sequence;
    state.ready = true;
    state.retries = 0;
    state.bucket = bootstrap.bucket_steps;
    state.coarsenAttempts = attemptsAfterLoad(
      state.coarsenAttempts,
      result.groups.length,
    );
    $("bucket-label").textContent =
      `${fmt(state.bucket)} step${state.bucket === 1 ? "" : "s"} / bucket`;
    $("coverage").textContent = "History loaded";
    markViewUpdated();
    notice(state.loadedNotice || "");
    state.loadedNotice = null;
    render();
    alignPendingHashScroll("bootstrap");
    stopStream();
    openStream(epoch);
  } catch (error) {
    if (epoch === state.epoch) {
      connection("View unavailable", "error");
      notice(error.message);
      if (
        /2048 groups|1 MiB|capacity/.test(error.message) &&
        canCoarsen(state.coarsenAttempts)
      ) {
        queueMicrotask(() => {
          if (epoch === state.epoch) reconfigure({ coarser: true });
        });
      }
    }
  } finally {
    if (epoch === state.epoch) {
      state.pending = false;
      if (state.bootstrapSignal) {
        state.bootstrapSignal = false;
        loadBootstrap(epoch);
      }
    }
  }
}
function scheduleReconnect(epoch, catchingUp = false) {
  if (epoch !== state.epoch || state.retry) return;
  const delay = catchingUp ? 100 : Math.min(1000 * 2 ** state.retries++, 15000);
  connection("Disconnected · reconnecting", "error");
  state.retry = setTimeout(async () => {
    state.retry = null;
    await state.queue.catch(() => {});
    if (epoch === state.epoch) openStream(epoch);
  }, delay);
}
function parse(event) {
  if (event.data.length > 131072)
    throw new Error("Stream frame exceeds browser byte budget");
  return JSON.parse(event.data);
}
function openStream(epoch) {
  if (epoch !== state.epoch) return;
  if (state.stream) state.stream.close();
  const controlsOnly = viewSelection().length === 0;
  const query = buildStreamQuery({
    mapRevision: state.map,
    ready: state.ready,
    controlsOnly,
    cursor: state.cursor,
    series: viewSelection(),
    supportsAdaptive: state.adaptiveStreaming,
  });
  const stream = new EventSource(`/api/v1${base()}/stream?${query}`);
  state.stream = stream;
  stream.onopen = () => {
    if (epoch === state.epoch && (state.ready || controlsOnly))
      connection("Live stream", "live");
  };
  stream.onerror = () => {
    stream.close();
    if (state.stream === stream) state.stream = null;
    scheduleReconnect(epoch);
  };
  for (const name of ["ready", "heartbeat"])
    stream.addEventListener(name, (event) => {
      if (epoch !== state.epoch) return;
      try {
        const data = parse(event);
        if (data.run) updateRun(data.run);
        if (name === "ready") {
          state.retries = 0;
          const skipRefresh = state.skipNextReadyRefresh;
          state.skipNextReadyRefresh = false;
          if (!skipRefresh) {
            api(`${base()}/views`)
              .then((result) => evaluations.refresh(result.data.streams || []))
              .then(() => syncEvaluationsJumpAndFid())
              .catch((error) => notice(error.message));
            refreshArtifacts().catch((error) => notice(error.message));
            artifactFiles.refresh().catch(() => {});
            refreshFederated().catch(() => {});
          }
        }
        if (state.ready || controlsOnly) connection("Live stream", "live");
        else if (name === "ready") loadBootstrap(epoch);
      } catch (error) {
        notice(error.message);
      }
    });
  stream.addEventListener("bootstrap_ready", () => {
    if (state.ready || controlsOnly) return;
    if (state.pending) state.bootstrapSignal = true;
    else loadBootstrap(epoch);
  });
  stream.addEventListener("metadata", () => refreshMetadata(epoch));
  stream.addEventListener("stream_added", () => {
    if (epoch === state.epoch) {
      api(`${base()}/views`)
        .then((result) => evaluations.refresh(result.data.streams || []))
        .then(() => syncEvaluationsJumpAndFid())
        .catch((error) => notice(error.message));
    }
  });
  stream.addEventListener("discovery_error", (event) => {
    if (epoch === state.epoch) {
      try {
        notice(parse(event).reason);
      } catch (error) {
        notice(error.message);
      }
    }
  });
  stream.addEventListener("artifacts", () => {
    if (epoch === state.epoch) {
      refreshArtifacts().catch((error) => notice(error.message));
      artifactFiles.refresh().catch(() => {});
    }
  });
  stream.addEventListener("federated", (event) => {
    if (epoch !== state.epoch) return;
    try {
      const data = parse(event);
      applyFederatedSnapshot(data.federated || data);
    } catch (error) {
      notice(error.message);
    }
  });
  stream.addEventListener("gap", (event) => {
    if (epoch !== state.epoch) return;
    let payload = {};
    try {
      payload = event.data ? parse(event) : {};
    } catch {}
    stream.close();
    if (state.stream === stream) state.stream = null;
    // Wait for any already-queued frames to apply before deciding whether the
    // cursor made forward progress or needs a fresh bounded bootstrap.
    state.queue
      .catch(() => {})
      .then(() => {
        if (epoch !== state.epoch) return;
        const recovery = classifyGapRecovery(
          payload,
          state.cursor,
          state.gapTracker,
        );
        state.gapTracker = recovery.tracker;
        notice(recovery.notice);
        if (recovery.action === "rebootstrap") {
          reconfigure();
        } else {
          scheduleReconnect(epoch, true);
        }
      });
  });
  stream.addEventListener("reset_required", () => {
    if (epoch !== state.epoch) return;
    stream.close();
    notice("Run history changed. Reloading the current view.");
    refreshMetadata(epoch);
  });
  function enqueueWorkerUpdate(message, byteLength, cadence = null) {
    if (
      state.queueCount >= 128 ||
      state.queueBytes + byteLength > 1048576
    ) {
      stream.close();
      if (state.stream === stream) state.stream = null;
      connection("Catching up…", "error");
      notice(
        "The browser queue reached its limit. Reconnecting from the last applied frame.",
      );
      scheduleReconnect(epoch, true);
      return;
    }
    state.queueCount++;
    state.queueBytes += byteLength;
    state.queue = state.queue
      .then(async () => {
        if (epoch !== state.epoch) return;
        const result = await state.worker.call(message);
        if (epoch !== state.epoch) return;
        for (const group of result.groups)
          state.groups.set(JSON.stringify(group.key), group);
        state.cursor = result.cursor;
        state.sequence = result.projection_sequence;
        if (cadence) state.streamCadence = cadence;
        markViewUpdated();
        if (result.latestStep !== null && result.latestStep !== undefined) {
          state.run.steps = Math.max(state.run.steps || 0, result.latestStep);
          if (!state.run.federated || !Number.isFinite(state.run.federated.effective_steps)) {
            $("step").textContent = fmtInt(state.run.steps);
          }
          updateTotalStepsSubtext(state.run, isRunActive(state.run));
          state.pendingEvalSync = true;
        }
        scheduleRender();
      })
      .catch((error) => {
        if (epoch !== state.epoch) return;
        stream.close();
        if (state.stream === stream) state.stream = null;
        notice(error.message);
        if (
          error.message.includes("capacity") &&
          canCoarsen(state.coarsenAttempts)
        )
          reconfigure({ coarser: true });
        else if (error.message.includes("capacity")) {
          state.ready = false;
          notice(
            "This view has more chart points than the browser keeps live, even with wider buckets. Select fewer metrics or narrow the step range.",
          );
        } else refreshMetadata(epoch);
      })
      .finally(() => {
        if (epoch === state.epoch) {
          state.queueCount--;
          state.queueBytes -= byteLength;
        }
      });
  }
  stream.addEventListener("frame", (event) => {
    if (epoch !== state.epoch || !state.ready) return;
    let envelope;
    try {
      envelope = parse(event);
    } catch (error) {
      notice(error.message);
      stream.close();
      refreshMetadata(epoch);
      return;
    }
    enqueueWorkerUpdate({ op: "frame", envelope }, event.data.length);
  });
  stream.addEventListener("frame_batch", (event) => {
    if (epoch !== state.epoch || !state.ready) return;
    let batch;
    try {
      batch = parse(event);
    } catch (error) {
      notice(error.message);
      stream.close();
      refreshMetadata(epoch);
      return;
    }
    enqueueWorkerUpdate(
      { op: "frame_batch", batch },
      event.data.length,
      batch.cadence || null,
    );
  });
}
async function refreshMetadata(epoch) {
  if (epoch !== state.epoch || state.refreshing) return;
  state.refreshing = true;
  try {
    stopStream();
    await state.queue.catch(() => {});
    await metadata();
    if (epoch === state.epoch) await reconfigure();
  } catch (error) {
    notice(error.message);
    connection("Reconnect required", "error");
  } finally {
    state.refreshing = false;
  }
}
const renderScheduler = new AdaptiveRenderScheduler(() => {
  if (state.pendingEvalSync && state.run) {
    state.pendingEvalSync = false;
    evaluations.update(state.catalog, state.run);
    syncEvaluationsJumpAndFid();
  }
  render();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) renderScheduler.onVisible();
});
function scheduleRender() {
  renderScheduler.schedule();
}
function markViewUpdated() {
  $("stream-position").dataset.projection = String(state.sequence);
  $("stream-position").textContent =
    `View updated ${new Date().toLocaleTimeString()}`;
}
function partitions() {
  const allowed = new Set(viewSelection());
  const result = new Map();
  for (const group of state.groups.values()) {
    const [metric, definition, attempt] = group.key;
    if (!allowed.has(metric)) continue;
    const id = JSON.stringify([metric, definition, attempt]);
    if (!result.has(id))
      result.set(id, { metric, definition, attempt, points: new Map() });
    const target = result.get(id);
    for (const point of [
      group.value.first,
      group.value.min,
      group.value.max,
      group.value.last,
    ])
      if (point) target.points.set(JSON.stringify(point.position), point);
  }
  for (const part of result.values())
    part.points = [...part.points.values()].sort(
      (a, b) =>
        a.position[0] - b.position[0] ||
        (a.position[1] < b.position[1]
          ? -1
          : a.position[1] > b.position[1]
            ? 1
            : 0),
    );
  return [...result.values()];
}
function render() {
  if (!state.catalog) return;
  const parts = partitions();
  const active = new Set();
  $("values-table").replaceChildren();
  for (const metric of state.selected) {
    const items = parts.filter((part) => part.metric === metric);
    active.add(metric);
    const definition = metricDefinitions()[metric];
    const metricLabel = definition?.label || metric;
    const ideal = idealFor(metric, definition);
    let card = state.charts.get(metric);
    if (!card) {
      const element = document.createElement("article");
      element.className = "chart-card";
      element.dataset.metric = metric;
      const heading = document.createElement("div");
      heading.className = "chart-heading";
      const titleWrap = document.createElement("div");
      titleWrap.className = "chart-title-wrap";
      const title = document.createElement("h3");
      title.textContent = metricLabel;
      const idealSlot = document.createElement("span");
      idealSlot.className = "metric-ideal";
      idealSlot.hidden = true;
      titleWrap.append(title, idealSlot);
      const headingActions = document.createElement("div");
      headingActions.className = "chart-heading-actions";
      const value = document.createElement("span");
      value.className = "value";
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "chart-remove";
      removeBtn.textContent = "×";
      removeBtn.title = `Remove ${metricLabel}`;
      removeBtn.setAttribute("aria-label", `Remove ${metricLabel}`);
      removeBtn.addEventListener("click", () => {
        if (!state.selected.has(metric)) return;
        state.selected.delete(metric);
        renderCatalog();
        syncUrlState();
        reconfigure();
      });
      headingActions.append(value, removeBtn);
      heading.append(titleWrap, headingActions);
      const description = document.createElement("p");
      description.className = "chart-description";
      description.textContent = metric;
      const canvas = document.createElement("div");
      canvas.className = "chart-canvas";
      canvas.setAttribute("role", "img");
      canvas.setAttribute(
        "aria-label",
        `${title.textContent} over training steps; exact latest values are in the data table`,
      );
      const note = document.createElement("p");
      note.className = "chart-note";
      element.append(heading, description, canvas, note);
      $("charts").append(element);
      const chart = init(canvas, null, { renderer: "canvas" });
      card = { element, chart, title, idealSlot, value, note, removeBtn };
      state.charts.set(metric, card);
    } else {
      if (card.title) card.title.textContent = metricLabel;
      if (card.removeBtn) {
        card.removeBtn.title = `Remove ${metricLabel}`;
        card.removeBtn.setAttribute("aria-label", `Remove ${metricLabel}`);
      }
    }
    syncIdealBadge(card.idealSlot, ideal, { compact: false, decorative: false });
    const alpha = Number($("smoothing").value);
    const series = [];
    let latest = null;
    const singlePartition = items.length === 1;
    items.forEach((part, index) => {
      const points = part.points;
      if (
        points.length &&
        (!latest || points.at(-1).position[0] > latest.position[0])
      )
        latest = points.at(-1);
      let ema = null;
      const smooth = [];
      const raw = points.map((point) => {
        ema =
          ema === null ? point.value : alpha * point.value + (1 - alpha) * ema;
        smooth.push([point.position[0], ema]);
        return [point.position[0], point.value];
      });
      const baseName = `${part.attempt.slice(0, 8)} · ${part.definition.slice(0, 6)}`;
      const rawName = singlePartition ? (alpha ? "Raw" : metricLabel) : baseName;
      const emaName = singlePartition ? "EMA" : `${baseName} · EMA`;
      series.push({
        name: rawName,
        type: "line",
        showSymbol: raw.filter((point) => point[1] !== null).length === 1,
        symbolSize: 6,
        connectNulls: false,
        data: raw,
        lineStyle: { width: alpha ? 1 : 1.7, opacity: alpha ? 0.35 : 1 },
        itemStyle: { color: colors[index % colors.length] },
        animation: false,
      });
      if (alpha)
        series.push({
          name: emaName,
          type: "line",
          showSymbol: smooth.filter((point) => point[1] !== null).length === 1,
          symbolSize: 6,
          data: smooth,
          lineStyle: { width: 2 },
          itemStyle: { color: colors[index % colors.length] },
          animation: false,
        });
      for (const last of points.slice(-1)) {
        const row = document.createElement("tr");
        row.dataset.metric = metric;
        row.dataset.step = String(last.position[0]);
        const metricCell = document.createElement("td");
        const metricWrap = document.createElement("span");
        metricWrap.className = "table-metric-cell";
        metricWrap.append(document.createTextNode(metric));
        const idealBadge = createIdealBadge(ideal, { compact: true, decorative: true });
        if (idealBadge) metricWrap.append(idealBadge);
        metricCell.append(metricWrap);
        row.append(metricCell);
        for (const text of [
          String(last.position[0]),
          String(last.value),
          part.attempt,
        ]) {
          const cell = document.createElement("td");
          cell.textContent = text;
          row.append(cell);
        }
        $("values-table").append(row);
      }
    });
    card.value.textContent = latest ? fmt(latest.value) : "—";
    card.note.textContent = alpha
      ? "EMA uses visible envelope points; raw values remain visible."
      : "";
    const allSteps = [];
    for (const s of series) {
      for (const pt of s.data) {
        if (Array.isArray(pt) && Number.isFinite(pt[0])) allSteps.push(pt[0]);
      }
    }
    const minStep =
      state.stepFrom !== null
        ? state.stepFrom
        : allSteps.length
          ? Math.min(...allSteps)
          : null;
    const maxStep =
      state.stepTo !== null
        ? state.stepTo
        : allSteps.length
          ? Math.max(...allSteps)
          : null;
    const idealLines = buildIdealMarkLine(ideal, { palette });
    const swarmLines = buildSwarmMarkLines(state.swarmEvents, state.swarmMarkerMode, {
      minStep,
      maxStep,
    });
    const markLines = [...idealLines, ...swarmLines];
    card.chart.setOption(
      chartOptions(series, $("scale").value === "symlog", { markLines }),
      true,
    );
  }
  const metricOrder = [...state.selected];
  const rows = [...$("values-table").children].sort(
    (a, b) =>
      metricOrder.indexOf(a.dataset.metric) - metricOrder.indexOf(b.dataset.metric) ||
      Number(a.dataset.step) - Number(b.dataset.step),
  );
  $("values-table").replaceChildren(...rows);
  for (const [metric, card] of state.charts)
    if (!active.has(metric)) {
      card.chart.dispose();
      card.element.remove();
      state.charts.delete(metric);
    }
  $("empty").hidden = parts.some(
    (part) => state.selected.has(part.metric) && part.points.length > 0,
  );
  for (const [metric, prefix] of [
    ["loss/g_total", "g"],
    ["loss/d_total", "d"],
  ]) {
    let latest = null;
    for (const part of parts.filter((p) => p.metric === metric)) {
      const point = part.points.at(-1);
      if (point && (!latest || point.position[0] > latest.position[0]))
        latest = point;
    }
    $(`${prefix}-loss`).textContent = latest ? fmt(latest.value) : "—";
    $(`${prefix}-step`).textContent = latest
      ? `Published at step ${fmt(latest.position[0])}`
      : "No published value";
  }
}

new ResizeObserver(() => {
  for (const card of state.charts.values()) card.chart.resize();
}).observe($("charts"));

if ($("evaluations")) {
  new MutationObserver(() => syncEvaluationsJumpAndFid()).observe(
    $("evaluations"),
    { attributes: true, attributeFilter: ["hidden"], childList: true, subtree: true },
  );
}

$("copy-run-id").addEventListener("click", async () => {
  const code = $("run-id");
  const value = code.textContent;
  if (!value) return;
  try {
    // Clipboard writes need a secure context, which plain-HTTP loopback is
    // not in every browser. Select the id instead so a keystroke copies it.
    if (!navigator.clipboard) throw new Error("no clipboard");
    await navigator.clipboard.writeText(value);
    $("run-id-status").textContent = "Copied";
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(code);
    selection.removeAllRanges();
    selection.addRange(range);
    $("run-id-status").textContent = "Selected — press Ctrl+C to copy";
  }
});

if ($("section-nav")) {
  const links = [...$("section-nav").querySelectorAll("a")];
  const updateLocation = () => {
    const current = links.filter((link) => !link.hidden &&
      $(link.hash.slice(1))?.getBoundingClientRect().top <= 76).at(-1) || links[0];
    if (current.hasAttribute("aria-current")) return;
    for (const link of links) {
      if (link === current) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
    const nav = $("section-nav");
    if (nav.scrollWidth > nav.clientWidth) {
      nav.scrollLeft = current.offsetLeft - (nav.clientWidth - current.offsetWidth) / 2;
    }
  };
  window.addEventListener("scroll", updateLocation, { passive: true });
  new ResizeObserver(updateLocation).observe($("workspace"));
  $("section-nav").addEventListener("click", (event) => {
    const link = event.target.closest("a[href^='#']");
    if (!link) return;
    const hash = link.getAttribute("href");
    const target = $(hash.slice(1));
    if (!target || target.hidden) return;
    cancelPendingHashScroll();
    event.preventDefault();
    try {
      history.replaceState(null, "", `${location.pathname}${location.search}${hash}`);
    } catch {}
    target.scrollIntoView({ block: "start" });
  });
}

if ($("dismiss-health-alerts")) {
  $("dismiss-health-alerts").addEventListener("click", () => {
    for (const alert of state.currentAlerts) state.dismissedAlerts.add(alert);
    if ($("health-alerts")) $("health-alerts").hidden = true;
  });
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const token = $("token").value;
  $("token").value = "";
  $("login-error").textContent = "";
  try {
    await api("/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token }),
    });
    await connect();
  } catch (error) {
    $("login-error").textContent = error.message;
  }
});
$("search").addEventListener("input", () => {
  if (state.catalog) renderCatalog();
});

function applyPreset(presetName) {
  state.selected = new Set(presetMetrics(presetName, metricDefinitions()));
  renderCatalog();
  syncUrlState();
  reconfigure();
}
$("select-defaults").onclick = () => applyPreset("defaults");
if ($("preset-losses")) $("preset-losses").onclick = () => applyPreset("losses");
if ($("preset-health")) $("preset-health").onclick = () => applyPreset("health");
if ($("preset-diversity")) $("preset-diversity").onclick = () => applyPreset("diversity");
if ($("preset-swarm")) $("preset-swarm").onclick = () => applyPreset("swarm");
$("select-none").onclick = () => {
  state.selected.clear();
  renderCatalog();
  syncUrlState();
  reconfigure();
};

$("scale").onchange = () => {
  syncUrlState();
  render();
};
$("smoothing").onchange = () => {
  syncUrlState();
  render();
};
if ($("swarm-markers")) {
  state.swarmMarkerMode = $("swarm-markers").value || "churn";
  $("swarm-markers").onchange = () => {
    state.swarmMarkerMode = $("swarm-markers").value || "off";
    evaluations.setSwarmMarkers(state.swarmEvents, state.swarmMarkerMode);
    render();
  };
}
$("reconnect").onclick = () =>
  state.run
    ? refreshMetadata(state.epoch)
    : connect().catch((error) => notice(error.message));

if ($("action-sample")) {
  $("action-sample").onclick = async () => {
    const btn = $("action-sample");
    btn.disabled = true;
    btn.textContent = "Sample…";
    try {
      const { data } = await api(`${base()}/sample`, { method: "POST" });
      notice("Sample requested at next update boundary.");
      if (typeof data?.request_id === "string") {
        pollRequestReceipt("sample", data.request_id);
      }
      await refreshArtifacts();
    } catch (err) {
      notice(`Sample request failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Sample";
    }
  };
}
if ($("action-checkpoint")) {
  $("action-checkpoint").onclick = async () => {
    const btn = $("action-checkpoint");
    btn.disabled = true;
    btn.textContent = "Checkpoint…";
    try {
      const { data } = await api(`${base()}/checkpoint`, { method: "POST" });
      notice("Checkpoint requested at next update boundary.");
      if (typeof data?.request_id === "string") {
        pollRequestReceipt("checkpoint", data.request_id);
      }
    } catch (err) {
      notice(`Checkpoint request failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Checkpoint";
    }
  };
}
if ($("action-stop-cancel")) {
  $("action-stop-cancel").onclick = () => disarmStop();
}
if ($("action-stop")) {
  $("action-stop").onclick = async () => {
    const btn = $("action-stop");
    if (btn.dataset.armed !== "true") {
      armStop();
      return;
    }
    disarmStop();
    btn.disabled = true;
    btn.textContent = "Stopping…";
    try {
      const { data } = await api(`${base()}/stop`, { method: "POST" });
      notice("Stop requested at next update boundary…");
      if (typeof data?.request_id === "string") {
        pollRequestReceipt("stop", data.request_id);
      }
    } catch (err) {
      notice(`Stop request failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      if (!state.stopArmed) btn.textContent = "Stop";
    }
  };
}

if ($("toggle-pixelated")) {
  $("toggle-pixelated").addEventListener("click", () => {
    state.pixelated = !state.pixelated;
    const btn = $("toggle-pixelated");
    btn.setAttribute("aria-pressed", String(state.pixelated));
    btn.textContent = state.pixelated ? "Pixels: Crisp" : "Pixels: Smooth";
    $("artifacts")?.classList.toggle("pixelated", state.pixelated);
    $("sample-lightbox")?.classList.toggle("pixelated", state.pixelated);
  });
}

if ($("lightbox-prev")) {
  $("lightbox-prev").addEventListener("click", () => stepLightbox(-1));
}
if ($("lightbox-next")) {
  $("lightbox-next").addEventListener("click", () => stepLightbox(1));
}
if ($("lightbox-close")) {
  $("lightbox-close").addEventListener("click", () =>
    $("sample-lightbox")?.close(),
  );
}
if ($("sample-lightbox")) {
  const lightbox = $("sample-lightbox");
  lightbox.addEventListener("click", (event) => {
    if (event.target === lightbox) lightbox.close();
  });
  lightbox.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      stepLightbox(-1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      stepLightbox(1);
    }
  });
}

$("apply-range").onclick = () => {
  const from = $("step-from").value,
    to = $("step-to").value;
  const parsed = [
    from === "" ? null : Number(from),
    to === "" ? null : Number(to),
  ];
  if (
    parsed.some((n) => n !== null && (!Number.isSafeInteger(n) || n < 0)) ||
    (parsed.every((n) => n !== null) && parsed[0] > parsed[1])
  ) {
    notice("Enter a valid nonnegative step range.");
    return;
  }
  [state.stepFrom, state.stepTo] = parsed;
  syncUrlState();
  reconfigure();
};
window.addEventListener("wheel", cancelPendingHashScroll, { passive: true });
window.addEventListener("touchstart", cancelPendingHashScroll, { passive: true });
window.addEventListener("pointerdown", cancelPendingHashScroll, { passive: true });
window.addEventListener("keydown", (event) => {
  if (["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(event.key)) {
    cancelPendingHashScroll();
  }
});
window.addEventListener("pagehide", () => {
  state.pageHidden = true;
  clearReceiptPolls();
  disarmStop();
  stopStream();
  swarm.reset();
  artifactFiles.reset();
  state.worker?.close();
});
window.addEventListener("popstate", () => {
  connect().catch((error) => notice(error.message));
});
connect().catch((error) => {
  if ($("login").hidden) {
    notice(error.message);
    connection("Unavailable", "error");
    $("workspace").hidden = false;
  }
});
