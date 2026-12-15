// Immutable snapshot results use their own source catalog and position. Loading
// uses bounded concurrency, stays within the server's 4096 streams, and never reduces history.
// Completed scalar results are grouped by metric across streams and drawn as one
// chart per metric, source step on the x axis, one visible point per evaluation.
import { chartOptions, chartColors, init, palette } from './chart.js';
import { buildIdealMarkLine, createIdealBadge, resolveMetricIdeal } from './metric_ideals.js';
import { formatEvalDuration, formatEvalModeLabel } from './presets.js';
import { buildSwarmMarkLines } from './swarm.js';

const FETCH_CONCURRENCY = 6;
const node = (tag, text, className) => {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = text;
  if (className) result.className = className;
  return result;
};
const finite = (value) => typeof value === 'number' && Number.isFinite(value);
const fmtInt = (value) => (finite(value) ? Math.round(value).toLocaleString() : '');
// Run-owned strings reach table cells and status lines; keep them one-line and short.
const brief = (value, limit = 240) => {
  const text = value === undefined || value === null ? '' : String(value).replace(/\s+/g, ' ').trim();
  return text.length > limit ? `${text.slice(0, limit)}…` : text;
};
const svgNode = (tag, attrs, text) => {
  const result = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) result.setAttribute(key, value);
  if (text !== undefined) result.textContent = text;
  return result;
};
function histogramPlot(value, label, unit) {
  const svg = svgNode('svg', {viewBox: '0 0 600 180', role: 'img', 'aria-label': label, class: 'evaluation-plot'});
  svg.append(svgNode('title', {}, label));
  // Scale before subtracting to avoid overflow even for finite extreme edges.
  const scale = Math.max(1, ...value.edges.map(Math.abs));
  const edges = value.edges.map(x => x / scale);
  const extent = edges.at(-1) - edges[0];
  if (!finite(extent) || extent <= 0) throw new Error('Histogram range cannot be plotted');
  const max = Math.max(...value.counts) || 1;
  value.counts.forEach((count, i) => {
    const x = 35 + 530 * ((edges[i] - edges[0]) / extent);
    const width = 530 * ((edges[i+1] - edges[i]) / extent);
    const height = 125 * (count / max);
    const bar = svgNode('rect', {x, y: 145 - height, width, height});
    bar.append(svgNode('title', {}, `${value.edges[i]} to ${value.edges[i+1]}: ${count}`));
    svg.append(bar);
  });
  svg.append(svgNode('text', {x: 35, y: 170}, String(value.edges[0])));
  svg.append(svgNode('text', {x: 565, y: 170, 'text-anchor': 'end'}, String(value.edges.at(-1))));
  svg.append(svgNode('text', {x: 35, y: 14}, `Maximum: ${Math.max(...value.counts)} ${unit || ''}`));
  return svg;
}
function validateValue(value, kind) {
  if (kind === 'scalar' && finite(value)) return;
  if (kind !== 'histogram' || !value || !Array.isArray(value.edges) || !Array.isArray(value.counts)
      || value.counts.length < 1 || value.counts.length > 512 || value.edges.length !== value.counts.length + 1
      || !value.edges.every(finite) || !value.counts.every(x => finite(x) && x >= 0)
      || !value.edges.every((x, i) => !i || x > value.edges[i-1])) throw new Error('Invalid evaluation value');
}
// One terminal document per evaluation: reject anything else before it is plotted.
function readResults(event, catalog, path) {
  const ids = [...new Set([...Object.keys(event.metrics || {}), ...Object.keys(event.distributions || {}), ...Object.keys(event.measurement_status || {})])];
  if (!ids.length || ids.length > 32) throw new Error('Expected 1–32 metrics per evaluation');
  return ids.map(id => readOutput(id, event, catalog, path));
}
function readOutput(id, event, catalog, path) {
  const definition = catalog.metrics[id];
  if (!definition) throw new Error('Evaluation definition is missing from its source catalog');
  const failed = event.status === 'failed', cancelled = event.status === 'cancelled';
  if (!failed && !cancelled && event.status !== 'complete') throw new Error('Evaluation is not terminal');
  const known = event.source_position_known === true;
  const record = {id, definition, event, catalog, path, known,
    status: cancelled ? 'cancelled' : failed ? 'failed' : 'complete', value: null};
  if (failed || cancelled) return record;
  if (!known || !Number.isSafeInteger(event.step) || event.step < 0) throw new Error('Complete evaluation needs a known source step');
  if (!/^[0-9a-f]{64}$/.test(definition.definition_hash || '') || !/^[0-9a-f]{64}$/.test(event.protocol_sha256 || '')) throw new Error('Invalid evaluation definition or protocol identity');
  record.value = definition.kind === 'histogram' ? event.distributions?.[id] : event.metrics?.[id];
  validateValue(record.value, definition.kind);
  return record;
}
const stepOf = (record) => record.known && Number.isSafeInteger(record.event.step) ? record.event.step : Infinity;
const byStep = (a, b) => stepOf(a) - stepOf(b) || (a.event.evaluation_id || '').localeCompare(b.event.evaluation_id || '');
const protocolOf = (event) => (event.evaluation_protocol && typeof event.evaluation_protocol === 'object') ? event.evaluation_protocol : {};
const evaluationSpec = (event) => { const spec = protocolOf(event).evaluation; return spec && typeof spec === 'object' ? spec : {}; };
const deviceOf = (event) => event.device ?? evaluationSpec(event).device ?? protocolOf(event).runtime?.device;
const samplesOf = (event) => evaluationSpec(event).sample_count ?? protocolOf(event).sample_count;
const modeOf = (event) => {
  if (event.execution_mode === 'pause' || event.training_paused) return 'Paused training';
  if (event.execution_mode === 'parallel') return event.shared_gpu ? 'Parallel (shared GPU)' : 'Parallel';
  if (event.execution_mode === 'external') return 'External';
  return '—';
};
const hostOf = (event) => event.hostname || '—';
const statusLabels = {complete: 'Complete', failed: 'Failed', cancelled: 'Cancelled'};
const positionOf = (record) => record.known ? `Source step ${record.event.step}` : 'Source position unknown';
const phaseLabels = {
  snapshotting: 'Snapshotting EMA weights',
  initializing: 'Loading model & dataset',
  evaluating: 'Evaluating samples',
  finalizing: 'Finalizing metrics',
};
function modeExplanation(item) {
  const mode = item.execution_mode || (item.training_paused ? 'pause' : 'parallel');
  const dev = item.device ? brief(item.device, 40) : 'assigned device';
  const host = item.hostname ? brief(item.hostname, 64) : '';
  if (mode === 'pause' || item.training_paused) {
    return `Training paused cleanly on ${dev} while evaluation completes`;
  }
  if (mode === 'external') {
    return host
      ? `External evaluator running on ${host} (${dev})`
      : `External evaluator running on ${dev}`;
  }
  if (item.shared_gpu) {
    return `Running in parallel on shared GPU ${dev}`;
  }
  return `Running in parallel on dedicated device ${dev}`;
}
function liveTiming(item, nowMs, snapshotMs) {
  const drift = snapshotMs ? Math.max(0, (nowMs - snapshotMs) / 1000) : 0;
  let elapsed = finite(item.elapsed_seconds) ? item.elapsed_seconds + drift : null;
  if (elapsed === null && typeof item.started_at === 'string') {
    const parsed = Date.parse(item.started_at);
    if (Number.isFinite(parsed)) elapsed = Math.max(0, (nowMs - parsed) / 1000);
  }
  let eta = finite(item.eta_seconds) ? Math.max(0, item.eta_seconds - drift) : null;
  if (item.phase === 'finalizing') eta = 0;
  return { elapsed, eta };
}
function progressBlock(item, nowMs, snapshotMs) {
  const wrap = node('div', undefined, 'evaluation-progress-block');
  const phase = item.phase || 'initializing';
  const pct = finite(item.progress) ? Math.max(0, Math.min(100, Math.round(item.progress * 100))) : null;
  const indeterminate = phase === 'snapshotting' || phase === 'initializing' || pct === null;

  const track = node('div', undefined, `evaluation-progress-track${indeterminate ? ' indeterminate' : ''}`);
  track.setAttribute('role', 'progressbar');
  track.setAttribute('aria-label', `${item.metric_id || 'Evaluation'} progress`);
  if (!indeterminate) {
    track.setAttribute('aria-valuemin', '0');
    track.setAttribute('aria-valuemax', '100');
    track.setAttribute('aria-valuenow', String(pct));
  }
  const fill = node('div', undefined, 'evaluation-progress-fill');
  fill.style.width = indeterminate ? '32%' : `${pct}%`;
  track.append(fill);

  const details = node('div', undefined, 'evaluation-progress-details');
  const leftParts = [phaseLabels[phase] || brief(phase, 40)];
  if (finite(item.samples_done) && finite(item.sample_count) && item.sample_count > 0 && (phase === 'evaluating' || phase === 'finalizing')) {
    leftParts.push(`${fmtInt(item.samples_done)} / ${fmtInt(item.sample_count)} samples${pct !== null ? ` (${pct}%)` : ''}`);
  }
  if (finite(item.samples_per_second) && item.samples_per_second > 0 && phase === 'evaluating') {
    leftParts.push(`${item.samples_per_second >= 10 ? Math.round(item.samples_per_second) : item.samples_per_second.toFixed(1)} samples/s`);
  }
  details.append(node('span', leftParts.join(' · '), 'evaluation-progress-phase'));

  const { elapsed, eta } = liveTiming(item, nowMs, snapshotMs);
  const timeParts = [];
  if (elapsed !== null) timeParts.push(`Elapsed ${formatEvalDuration(elapsed)}`);
  if (eta !== null && phase === 'evaluating') timeParts.push(`ETA ~${formatEvalDuration(eta)}`);
  else if (phase === 'finalizing') timeParts.push('Finalizing…');
  if (timeParts.length) {
    details.append(node('span', timeParts.join(' · '), 'evaluation-progress-time'));
  }

  wrap.append(track, details);
  return wrap;
}
// Discrete measurements: one series per definition and protocol, never averaged,
// with the marker always drawn so a single result is a visible point.
function chartSeries(records) {
  const parts = new Map();
  for (const record of records) {
    if (record.status !== 'complete' || record.definition.kind !== 'scalar') continue;
    const key = `${record.definition.definition_hash}:${record.event.protocol_sha256}`;
    if (!parts.has(key)) parts.set(key, {
      name: `${record.definition.definition_hash.slice(0, 6)} · ${record.event.protocol_sha256.slice(0, 8)}`, data: []});
    parts.get(key).data.push([record.event.step, record.value]);
  }
  return [...parts.values()].map((part, index) => ({
    name: part.name, type: 'line', showSymbol: true, symbolSize: 6, connectNulls: false,
    data: part.data, lineStyle: {width: 1.7}, animation: false,
    itemStyle: {color: chartColors[index % chartColors.length]},
  }));
}
function resultsTable(label, records, ideal = null) {
  const table = node('table');
  table.append(node('caption', `${label} · every evaluation by source step`));
  const head = node('thead'), header = node('tr');
  for (const title of ['Source step', 'Value', 'Status', 'Seconds', 'Mode', 'Device', 'Host', 'Samples', 'Attempt', 'Evaluation']) {
    const cell = node('th', title);
    cell.scope = 'col';
    if (title === 'Value' && ideal) {
      const badge = createIdealBadge(ideal, { compact: true, decorative: true });
      if (badge) cell.append(document.createTextNode(' '), badge);
    }
    header.append(cell);
  }
  head.append(header); table.append(head);
  const body = node('tbody');
  for (const record of records) {
    const {event} = record;
    const row = node('tr');
    row.dataset.step = record.known ? String(event.step) : '';
    row.dataset.evaluation = event.evaluation_id;
    const value = record.status !== 'complete' ? brief(event.measurement_status?.[record.id]?.reason || statusLabels[record.status])
      : finite(record.value) ? `${record.value} ${record.definition.unit || ''}`.trim()
      : `${record.value.counts.length} histogram bins`;
    for (const text of [record.known ? String(event.step) : 'unknown', value, statusLabels[record.status],
      finite(event.seconds) ? String(Math.round(event.seconds * 10) / 10) : 'unknown',
      brief(modeOf(event), 40),
      brief(deviceOf(event) ?? 'unrecorded', 64),
      brief(hostOf(event), 64),
      brief(samplesOf(event) ?? 'unrecorded', 64), brief(event.attempt_id, 64),
      brief(event.stream_generation || event.evaluation_id, 64)]) row.append(node('td', text));
    body.append(row);
  }
  table.append(body);
  const scroll = node('div', undefined, 'table-scroll'); scroll.tabIndex = 0; scroll.append(table);
  return scroll;
}
function binTable(value, label) {
  const table = node('table');
  table.append(node('caption', `${label} · exact bin values`));
  const head = node('thead'), header = node('tr');
  for (const title of ['Bin start', 'Bin end', 'Value']) { const cell = node('th', title); cell.scope = 'col'; header.append(cell); }
  head.append(header); table.append(head);
  const body = node('tbody');
  value.counts.forEach((count, i) => {
    const row = node('tr');
    for (const cell of [value.edges[i], value.edges[i+1], count]) row.append(node('td', String(cell)));
    body.append(row);
  });
  table.append(body);
  const scroll = node('div', undefined, 'table-scroll'); scroll.tabIndex = 0; scroll.append(table);
  return scroll;
}
// Built only while the metric's details element is open; the protocol document
// of each result stays behind one more explicit expansion.
function resultBlocks(label, records) {
  return records.map(record => {
    const {event, definition} = record;
    const block = node('details', undefined, 'evaluation-result');
    block.dataset.evaluation = event.evaluation_id;
    block.append(node('summary', `${positionOf(record)} · ${statusLabels[record.status]} · evaluation ${brief(event.evaluation_id, 32)}`));
    if (record.status === 'complete' && definition.kind === 'histogram') {
      try { block.append(histogramPlot(record.value, label, definition.unit), binTable(record.value, label)); }
      catch (error) { block.append(node('p', error.message)); }
    }
    const link = node('a', 'Export raw evaluation ↗', 'text-link');
    link.href = `/api/v1${record.path}`; link.target = '_blank'; link.rel = 'noopener';
    block.append(link);
    const provenance = node('details');
    const content = node('div');
    provenance.append(node('summary', 'Definition and evaluation protocol'), content);
    provenance.addEventListener('toggle', () => {
      content.replaceChildren();
      if (provenance.open) content.append(node('pre', JSON.stringify({evaluation_id: event.evaluation_id,
        catalog: event.catalog, definition_hash: definition.definition_hash, definition,
        imported: event.imported,
        protocol_sha256: event.protocol_sha256, snapshot_sha256: event.snapshot_sha256,
        snapshot_identity: event.snapshot_identity, evaluation_protocol: event.evaluation_protocol},
        null, 2), 'numeric-preview'));
    });
    block.append(provenance);
    return block;
  });
}
// One short phrase per schedule state; the source step joins the phrase that
// needs it so the status line never repeats a step the card already shows.
const scheduleWords = {running: 'running', complete: 'last', failed: 'failed', skipped: 'skipped',
  cancelled: 'cancelled', pending: 'pending', disabled: 'disabled'};
const scheduleSteps = {running: 'since', complete: 'at', failed: 'at', skipped: 'at', cancelled: 'at'};
function scheduleState(schedule) {
  if (schedule.queued || (schedule.status === 'pending' && Number.isSafeInteger(schedule.queued_step))) {
    return Number.isSafeInteger(schedule.queued_step)
      ? `queued (due at step ${schedule.queued_step})`
      : 'queued';
  }
  const word = scheduleWords[schedule.status];
  if (!word) return null;
  return scheduleSteps[schedule.status] && Number.isSafeInteger(schedule.source_step)
    ? `${word} ${scheduleSteps[schedule.status]} step ${schedule.source_step}` : word;
}
function cardBadgeInfo(schedule, activeEntry, hasComplete) {
  if (activeEntry || schedule.status === 'running') {
    const mode = activeEntry?.execution_mode || schedule.execution_mode;
    const paused = Boolean(activeEntry?.training_paused || schedule.training_paused || mode === 'pause');
    if (mode === 'external') return { label: 'Running · external', kind: 'running-external' };
    return paused
      ? { label: 'Running · training paused', kind: 'running-pause' }
      : { label: 'Running · parallel', kind: 'running-parallel' };
  }
  if (schedule.queued || (schedule.status === 'pending' && Number.isSafeInteger(schedule.queued_step))) {
    return { label: 'Queued', kind: 'queued' };
  }
  if (schedule.status === 'failed') return { label: 'Failed', kind: 'failed' };
  if (schedule.status === 'cancelled') return { label: 'Cancelled', kind: 'cancelled' };
  if (schedule.status === 'disabled') return { label: 'Disabled', kind: 'disabled' };
  if (schedule.status === 'complete' || hasComplete) return { label: 'Complete', kind: 'complete' };
  return null;
}
export function evaluationShelf(api, base) {
  const records = new Map();
  const cards = new Map();
  let definitions = {}, run = {}, snapshotAt = Date.now(), tickTimer = null;
  let swarmEvents = [], swarmMarkerMode = 'off';
  const ready = () => [...records.values()].filter(entry => entry.status === 'ready');
  const training = () => ['running', 'training'].includes(run.status);

  function collectActivity() {
    const activeById = new Map();
    const activeList = [];
    const fromRun = Array.isArray(run.active_evaluations) ? run.active_evaluations : [];
    for (const item of fromRun) {
      if (!item || typeof item !== 'object') continue;
      const key = item.evaluation_id || item.metric_id || String(activeList.length);
      if (activeById.has(key)) continue;
      activeById.set(key, item);
      activeList.push(item);
    }
    const schedule = run.evaluation_schedule && typeof run.evaluation_schedule === 'object'
      ? run.evaluation_schedule : {};
    const queuedList = [];
    for (const [metricId, entry] of Object.entries(schedule)) {
      if (!entry || typeof entry !== 'object') continue;
      if (entry.status === 'running') {
        const key = entry.evaluation_id || metricId;
        if (!activeById.has(key) && !activeList.some(item => item.metric_id === metricId && item.execution_mode !== 'external')) {
          const synth = { metric_id: metricId, ...entry };
          activeById.set(key, synth);
          activeList.push(synth);
        }
      } else if (entry.queued || (entry.status === 'pending' && Number.isSafeInteger(entry.queued_step))) {
        queuedList.push({ metric_id: metricId, ...entry });
      }
    }
    return { activeList, queuedList };
  }

  function metricLabel(metricId) {
    return definitions[metricId]?.label || metricId;
  }

  function renderActivity(activeList, queuedList) {
    const target = document.getElementById('evaluation-activity');
    if (!target) return;
    if (!activeList.length && !queuedList.length) {
      target.replaceChildren();
      target.hidden = true;
      return;
    }
    const nowMs = Date.now();
    const children = [];
    for (const item of activeList) {
      const mode = item.execution_mode || (item.training_paused ? 'pause' : 'parallel');
      const card = node('div', undefined, `evaluation-activity-item mode-${mode}`);
      const top = node('div', undefined, 'evaluation-activity-head');
      const titleGroup = node('div', undefined, 'evaluation-activity-title');
      titleGroup.append(node('strong', metricLabel(item.metric_id || 'Evaluation')));
      const actIdeal = resolveMetricIdeal(item.metric_id, definitions[item.metric_id], { run });
      const actBadge = createIdealBadge(actIdeal, { compact: true, decorative: true });
      if (actBadge) titleGroup.append(actBadge);
      if (Number.isSafeInteger(item.source_step)) {
        titleGroup.append(node('span', `Step ${fmtInt(item.source_step)}`, 'evaluation-chip'));
      }
      const modeText = formatEvalModeLabel(mode, {
        configured: item.configured_execution_mode,
        sharedGpu: item.shared_gpu,
        trainingPaused: item.training_paused,
      });
      if (modeText) {
        titleGroup.append(node('span', modeText, `evaluation-chip evaluation-mode-chip mode-${mode}`));
      }
      const where = node('div', undefined, 'evaluation-activity-where');
      if (item.device) where.append(node('span', brief(item.device, 48), 'evaluation-chip'));
      if (item.hostname) where.append(node('span', brief(item.hostname, 64), 'evaluation-chip'));
      top.append(titleGroup, where);
      card.append(top);
      card.append(node('p', modeExplanation(item), 'evaluation-activity-note'));
      card.append(progressBlock(item, nowMs, snapshotAt));
      children.push(card);
    }
    if (queuedList.length) {
      const qWrap = node('div', undefined, 'evaluation-queued-list');
      for (const q of queuedList) {
        const row = node('div', undefined, 'evaluation-queued-item');
        const modeText = formatEvalModeLabel(q.execution_mode, {
          configured: q.configured_execution_mode,
          sharedGpu: q.shared_gpu,
          trainingPaused: q.training_paused,
        });
        const parts = [
          metricLabel(q.metric_id),
          Number.isSafeInteger(q.queued_step) ? `due at step ${fmtInt(q.queued_step)}` : 'waiting for evaluator slot',
          modeText || null,
          q.device ? brief(q.device, 48) : null,
        ].filter(Boolean);
        row.append(node('span', 'Queued', 'evaluation-chip evaluation-mode-chip mode-queued'), node('span', parts.join(' · ')));
        qWrap.append(row);
      }
      children.push(qWrap);
    }
    target.replaceChildren(...children);
    target.hidden = false;
  }

  function syncTicker(hasActive) {
    if (hasActive && !tickTimer) {
      tickTimer = setInterval(() => {
        const { activeList, queuedList } = collectActivity();
        if (!activeList.length) {
          clearInterval(tickTimer);
          tickTimer = null;
          return;
        }
        renderActivity(activeList, queuedList);
        // Update inline progress blocks on active cards without re-rendering ECharts.
        const nowMs = Date.now();
        for (const item of activeList) {
          const card = cards.get(item.metric_id);
          if (!card || !card.progressSlot) continue;
          card.progressSlot.replaceChildren(progressBlock(item, nowMs, snapshotAt));
        }
      }, 1000);
    } else if (!hasActive && tickTimer) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
  }

  // Derived from the catalog specification and the run's schedule, both already
  // fetched; a run with nothing scheduled otherwise looks exactly like one that
  // has simply not reached its first interval yet.
  function renderUnscheduled(snapshots) {
    const target = document.getElementById('evaluation-unscheduled');
    if (!target) return;
    const manual = [...new Set(snapshots.map(([id, definition]) => definition.evaluator_id || id))];
    const scheduled = Object.keys(run.evaluation_schedule || {}).length > 0
      || snapshots.some(([, definition]) => definition.specification?.trigger === 'interval');
    if (!snapshots.length || scheduled) {
      target.replaceChildren();
      target.hidden = true;
      return;
    }
    const named = manual.slice(0, 8).join(', ') + (manual.length > 8 ? `, and ${manual.length - 8} more` : '');
    target.replaceChildren(node('strong', 'No automatic evaluation is scheduled. '), node('span',
      `Snapshot ${manual.length > 1 ? 'metrics' : 'metric'} ${named} set trigger = "manual", so this run `
      + 'publishes no evaluation result while it trains, however many steps it reaches. '
      + 'Remove trigger = "manual" (or set trigger = "interval" with every_steps) in the '
      + 'configuration, then apply it with: hypergan resume RUN --config CONFIG'));
    target.hidden = false;
  }
  // The manifest reports the next step once a schedule is live; before that it
  // is the next multiple of the interval the run has not reached yet.
  function nextStep(spec, schedule) {
    if (spec.trigger !== 'interval' || schedule.status === 'disabled') return null;
    if (Number.isSafeInteger(schedule.next_step)) return schedule.next_step;
    if (Number.isSafeInteger(spec.every_steps) && spec.every_steps > 0)
      return (Math.floor((run.steps || 0) / spec.every_steps) + 1) * spec.every_steps;
    return null;
  }
  // One persistent card, chart instance and details element per metric, so new
  // results extend the chart in place and an expanded list stays expanded.
  function cardFor(id) {
    let card = cards.get(id);
    if (card) return card;
    const element = node('li', undefined, 'evaluation-metric');
    element.dataset.metric = id;
    const canvas = node('div', undefined, 'chart-canvas');
    canvas.setAttribute('role', 'img');
    const details = node('details', undefined, 'evaluation-results');
    const summary = node('summary'), content = node('div');
    details.append(summary, content);
    card = {element, canvas, chart: null, details, summary, content, progressSlot: null, label: id, ideal: null, idealKey: '', records: [], notes: [], signature: null};
    details.addEventListener('toggle', () => {
      content.replaceChildren();
      if (!details.open) return;
      try {
        content.append(...card.notes.map(text => node('p', text, 'quiet')));
        if (card.records.length) content.append(resultsTable(card.label, card.records, card.ideal), ...resultBlocks(card.label, card.records));
      } catch (error) { content.append(node('p', error.message)); }
    });
    cards.set(id, card);
    return card;
  }
  // One tile per metric: heading + state badge, execution mode/device/host metadata,
  // status line, inline active progress, the chart or a quiet empty line, problems,
  // and full history/protocol behind details.
  function renderCard(id, entries, catalogued, activeEntry) {
    const card = cardFor(id);
    card.records = entries;
    card.progressSlot = null;
    // Charts are redrawn only when this metric gained a result, not on every
    // other stream that happens to finish loading.
    const signature = entries.map(record => record.event.evaluation_id).join(',');
    if (card.signature !== signature) { card.signature = signature; card.stale = true; }
    const latest = entries.filter(record => record.status === 'complete').at(-1) || entries.at(-1);
    const definition = catalogued || latest?.definition || {};
    const label = definition.label || id;
    card.label = label;
    const ideal = resolveMetricIdeal(id, definition, { run });
    const idealKey = ideal ? `${ideal.kind}:${ideal.label}:${ideal.target ?? ''}` : '';
    if (card.idealKey !== idealKey) {
      card.idealKey = idealKey;
      card.stale = true;
    }
    card.ideal = ideal;
    const spec = definition.specification || {};
    const evalKey = definition.evaluator_id || id;
    const schedule = run.evaluation_schedule?.[evalKey] || {};
    const complete = entries.filter(record => record.status === 'complete');
    const scalars = complete.filter(record => record.definition.kind === 'scalar');

    const head = node('div', undefined, 'evaluation-card-head');
    const titleWrap = node('div', undefined, 'evaluation-card-title');
    titleWrap.append(node('h3', label));
    const idealBadge = createIdealBadge(ideal, { compact: false, decorative: false });
    if (idealBadge) titleWrap.append(idealBadge);
    head.append(titleWrap);
    const badge = cardBadgeInfo(schedule, activeEntry, complete.length > 0);
    if (badge) {
      head.append(node('span', badge.label, `evaluation-state-badge state-${badge.kind}`));
    }
    const children = [head];
    if (label !== id) children.push(node('p', id, 'quiet'));

    // Calm execution mode / device / host metadata strip on the card.
    const metaParts = [];
    const effectiveMode = activeEntry?.execution_mode || schedule.execution_mode || spec.execution_mode;
    const modeLabel = formatEvalModeLabel(effectiveMode, {
      configured: activeEntry?.configured_execution_mode || schedule.configured_execution_mode,
      sharedGpu: activeEntry?.shared_gpu ?? schedule.shared_gpu,
      trainingPaused: activeEntry?.training_paused ?? schedule.training_paused,
    });
    if (modeLabel) metaParts.push(modeLabel);
    const displayDevice = activeEntry?.device || schedule.device || spec.evaluation?.device;
    if (displayDevice) metaParts.push(brief(displayDevice, 48));
    const displayHost = activeEntry?.hostname || schedule.hostname;
    if (displayHost) metaParts.push(brief(displayHost, 64));
    if (metaParts.length) {
      const meta = node('div', undefined, 'evaluation-meta');
      for (const part of metaParts) meta.append(node('span', part, 'evaluation-chip'));
      children.push(meta);
    }

    const next = nextStep(spec, schedule);
    const later = Number.isSafeInteger(next) ? `${next}${training() ? '' : ' when training resumes'}` : null;
    const state = scheduleState(schedule);
    const cadence = spec.trigger === 'interval'
      ? Number.isSafeInteger(spec.every_steps) ? `Every ${spec.every_steps} steps` : 'Scheduled'
      : spec.trigger === 'manual' ? 'Manual' : null;
    // The next step belongs to the status line once there is a history, and to
    // the empty line before that; it is never printed twice.
    const status = [cadence, state, entries.length && later ? `next at ${later}` : null].filter(Boolean).join(' · ');
    if (status) children.push(node('p', status, 'evaluation-schedule-status'));

    const activeData = activeEntry || (schedule.status === 'running' ? { metric_id: evalKey, ...schedule } : null);
    if (activeData && (activeData.phase || finite(activeData.progress) || finite(activeData.elapsed_seconds) || activeData.started_at)) {
      const activeMode = activeData.execution_mode || (activeData.training_paused ? 'pause' : 'parallel');
      const slot = node('div', undefined, `evaluation-card-progress mode-${activeMode}`);
      slot.append(progressBlock(activeData, Date.now(), snapshotAt));
      card.progressSlot = slot;
      children.push(slot);
    }

    if (complete.length) {
      const last = complete.at(-1);
      children.push(node('p', finite(last.value) ? `${last.value} ${last.definition.unit || ''}`.trim()
        : `${last.value.counts.length} histogram bins`, 'evaluation-value'));
    }
    if (scalars.length) {
      card.canvas.setAttribute('aria-label',
        `${label} by source step; exact values are in the results list below`);
      children.push(card.canvas, node('p',
        `${scalars.length} completed ${scalars.length === 1 ? 'evaluation' : 'evaluations'}`
        + ' · source step on the horizontal axis · one point per evaluation', 'chart-note'));
    } else if (!entries.length) {
      children.push(node('p', ['No evaluations yet', later ? `${state ? 'next' : 'first'} at step ${later}`
        : spec.trigger === 'manual' ? 'run hypergan evaluate' : null].filter(Boolean).join(' · '),
        'evaluation-empty'));
    }
    const problems = entries.filter(record => record.status !== 'complete');
    if (problems.length) {
      const list = node('ul', undefined, 'evaluation-status');
      for (const record of problems) {
        const reason = brief(record.event.measurement_status?.[id]?.reason);
        const item = node('li', `${positionOf(record)} · ${statusLabels[record.status]}${reason ? ` · ${reason}` : ''}`,
          record.status === 'cancelled' ? 'evaluation-cancelled' : 'evaluation-failure');
        item.dataset.evaluation = record.event.evaluation_id;
        list.append(item);
      }
      children.push(list);
    }
    const notes = [];
    if (Number.isSafeInteger(schedule.source_step) && !(state || '').includes('step ')) notes.push(`Source step ${schedule.source_step}`);
    if (modeLabel) notes.push(`Execution mode · ${modeLabel}`);
    if (spec.evaluation?.device) notes.push(`Device ${brief(spec.evaluation.device, 64)}`);
    if (displayHost) notes.push(`Host ${brief(displayHost, 64)}`);
    if (spec.on_busy === 'skip') notes.push('On busy · skip');
    if (Number.isSafeInteger(schedule.skipped_busy) && schedule.skipped_busy > 0)
      notes.push(`${schedule.skipped_busy} skipped while busy${Number.isSafeInteger(schedule.last_skipped_step) ? ` · last at step ${schedule.last_skipped_step}` : ''}`);
    if (schedule.reason) notes.push(schedule.reason === 'worker_busy' ? 'An evaluator was busy' : brief(schedule.reason));
    card.notes = notes;
    if (notes.length || entries.length) {
      card.summary.textContent = entries.length
        ? `Details · ${entries.length} ${entries.length === 1 ? 'result' : 'results'}` : 'Details';
      children.push(card.details);
    }
    card.element.dataset.steps = complete.map(record => record.event.step).join(',');
    card.element.replaceChildren(...children);
    // An expanded list is rebuilt in place; a collapsed one stays unallocated.
    if (card.details.open) card.details.dispatchEvent(new Event('toggle'));
    return {card, scalars};
  }
  // Configured snapshot metrics and published results share one list, so a
  // metric is one tile whether it has a schedule, results, or both.
  function renderPanel() {
    const snapshots = Object.entries(definitions).filter(([, definition]) => definition.scope === 'snapshot');
    renderUnscheduled(snapshots);
    const { activeList, queuedList } = collectActivity();
    renderActivity(activeList, queuedList);
    syncTicker(activeList.length > 0);
    const activeByMetric = new Map();
    for (const item of activeList) {
      if (item.metric_id && !activeByMetric.has(item.metric_id)) activeByMetric.set(item.metric_id, item);
    }
    const catalogued = new Map(snapshots);
    const grouped = new Map();
    for (const record of ready().flatMap(entry => entry.outputs)) {
      if (!grouped.has(record.id)) grouped.set(record.id, []);
      grouped.get(record.id).push(record);
    }
    const ids = [...new Set([...catalogued.keys(), ...grouped.keys()])].sort((a, b) => a.localeCompare(b));
    const drawn = [];
    const items = ids.map(id => {
      const def = catalogued.get(id);
      const evalKey = def?.evaluator_id || id;
      const {card, scalars} = renderCard(id, (grouped.get(id) || []).sort(byStep), def, activeByMetric.get(evalKey) || activeByMetric.get(id));
      if (scalars.length && (card.stale || !card.chart)) drawn.push(card);
      return card.element;
    });
    for (const [id, card] of cards) if (!catalogued.has(id) && !grouped.has(id)) { card.chart?.dispose(); cards.delete(id); }
    for (const entry of records.values()) {
      if (entry.status === 'ready') continue;
      const element = entry.element || (entry.element = node('li', undefined, 'evaluation-metric'));
      element.replaceChildren(...(entry.status === 'error'
        ? [node('h3', 'Evaluation unavailable'), node('p', entry.message)]
        : [node('p', 'Loading evaluation…')]));
      items.push(element);
    }
    document.getElementById('evaluation-items').replaceChildren(...items);
    // echarts measures the element, so it is initialized once the card is attached.
    for (const card of drawn) {
      card.chart ||= init(card.canvas, null, {renderer: 'canvas'});
      const series = chartSeries(card.records);
      const steps = series.flatMap(s => s.data.map(pt => pt[0])).filter(finite);
      const minStep = steps.length ? Math.min(...steps) : null;
      const maxStep = steps.length ? Math.max(...steps) : null;
      const idealLines = buildIdealMarkLine(card.ideal, { palette });
      const swarmLines = buildSwarmMarkLines(swarmEvents, swarmMarkerMode, {minStep, maxStep});
      const markLines = [...idealLines, ...swarmLines];
      card.chart.setOption(chartOptions(series, false, {markLines}), true);
      card.stale = false;
    }
    document.getElementById('evaluations').hidden = items.length === 0
      && activeList.length === 0
      && queuedList.length === 0
      && !inventory.some(s => /^evaluation:(?:step-\d+-[A-Za-z0-9_.-]+|[0-9a-f]{32})$/.test(s.stream_id));
  }
  function update(catalog, currentRun) {
    definitions = catalog?.metrics || {};
    run = currentRun || {};
    snapshotAt = Date.now();
    renderPanel();
  }
  function setSwarmMarkers(events, mode) {
    const nextEvents = Array.isArray(events) ? events : [];
    const nextMode = mode || 'off';
    swarmEvents = nextEvents;
    swarmMarkerMode = nextMode;
    for (const card of cards.values()) card.stale = true;
    if (cards.size > 0) renderPanel();
  }
  let pending = false, again = false, runPath = null, inventoryPath = null, inventory = [];
  const catalogs = new Map();
  const catalogPromises = new Map();
  const items = document.getElementById('evaluation-items');
  if (items) new ResizeObserver(() => { for (const card of cards.values()) card.chart?.resize(); }).observe(items);

  async function fetchCatalog(path, revision) {
    if (revision && catalogs.has(revision)) return catalogs.get(revision);
    const key = `${path}::${revision || ''}`;
    if (catalogPromises.has(key)) return catalogPromises.get(key);
    const promise = api(`${path}/metrics/catalog?${new URLSearchParams({revision})}`, {signal: AbortSignal.timeout(15000)})
      .then((res) => {
        if (revision) catalogs.set(revision, res.data);
        return res.data;
      })
      .finally(() => catalogPromises.delete(key));
    catalogPromises.set(key, promise);
    return promise;
  }

  async function refresh(streams) {
    const path = base();
    if (inventoryPath !== path) { inventory = []; inventoryPath = path; }
    if (streams) {
      // Discovery responses can arrive out of order while a result is loading.
      // Sources are immutable: an older inventory must not forget a new source
      // whose stream_added event has already been delivered. Keep the server's
      // bounded union for this run, including sources queued behind pending work.
      const discovered = new Map(inventory.map(stream => [stream.stream_id, stream]));
      for (const stream of streams.slice(0, 4096)) discovered.set(stream.stream_id, stream);
      inventory = [...discovered.values()].slice(0, 4096);
    }
    if (pending) { again = true; return; }
    pending = true;
    try {
      do {
        again = false;
        const path = base();
        if (runPath !== path) {
          for (const card of cards.values()) card.chart?.dispose();
          cards.clear(); records.clear(); catalogs.clear(); catalogPromises.clear();
          document.getElementById('evaluation-items').replaceChildren(); runPath = path;
        }
        const selected = (inventory || []).filter(s => /^evaluation:(?:step-\d+-[A-Za-z0-9_.-]+|[0-9a-f]{32})$/.test(s.stream_id)).slice(0, 4096);
        const toFetch = [];
        for (const stream of selected) {
          let entry = records.get(stream.stream_id);
          if (entry && !entry.retry) continue;
          if (!entry) { entry = {status: 'loading'}; records.set(stream.stream_id, entry); }
          entry.retry = false;
          toFetch.push({ stream, entry });
        }
        renderPanel();
        if (!toFetch.length) continue;

        let cursor = 0;
        let runChanged = false;
        const worker = async () => {
          while (cursor < toFetch.length && !runChanged) {
            const { stream, entry } = toFetch[cursor++];
            const eventsPath = `${path}/events?${new URLSearchParams({stream_id: stream.stream_id, limit: '2'})}`;
            try {
              if (stream.error) throw new Error(stream.error);
              const response = await api(eventsPath, {signal: AbortSignal.timeout(15000)}), page = response.data;
              if (page.has_more || page.partial_tail || page.events?.length !== 1 || JSON.stringify(page).length > 131072) throw new Error('Expected one bounded, complete evaluation document');
              const event = page.events[0];
              if (event.event !== 'evaluation' || event.stream_id !== stream.stream_id || event.stream_generation !== stream.stream_id.slice(11)) throw new Error('Evaluation source identity differs');
              const catalog = await fetchCatalog(path, event.catalog);
              if (path !== base()) { runChanged = true; again = true; return; }
              Object.assign(entry, {status: 'ready', event, catalog, outputs: readResults(event, catalog, eventsPath)});
            } catch (error) {
              Object.assign(entry, {status: 'error', retry: true, message: error.message});
            }
          }
        };
        const workers = Array.from({ length: Math.min(FETCH_CONCURRENCY, toFetch.length) }, () => worker());
        await Promise.all(workers);
        if (!runChanged) renderPanel();
      } while (again);
    } finally { pending = false; }
  }
  return {refresh, update, setSwarmMarkers};
}
