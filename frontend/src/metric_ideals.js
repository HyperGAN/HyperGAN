// Ideal direction / equilibrium target resolution, badge rendering, and horizontal
// chart reference line helpers shared across training curves, evaluations, and model views.

const LN2 = Math.LN2;

const BLENDED_NS_FORMULATIONS = new Set([
  "unified_v11",
  "unified_v12",
  "unified_v13",
  "unified_v14",
  "unified_v15",
  "unified_v16",
  "unified_v17",
  "unified_v18",
  "unified_v19",
  "unified_v20",
  "unified_v21",
  "unified_v22",
  "axiom",
  "axiom_v6",
  "axiom_v7",
]);

const ZERO_G_FORMULATIONS = new Set(["rhbi", "t1_coupling"]);

const NEUTRAL_EXACT_IDS = new Set([
  "step",
  "steps",
  "global_step",
  "epoch",
  "epochs",
  "iteration",
  "iterations",
  "sample",
  "samples",
  "samples_seen",
  "progress/samples_seen",
  "timing/training_seconds",
  "diversity/generated_rms",
  "diversity/reference_rms",
  "diversity/pooled4_generated_rms",
  "diversity/pooled4_reference_rms",
  "federated/version",
  "federated/syncs",
  "federated/effective_steps",
  "federated/merged_worker_steps",
  "federated/active_workers",
  "federated/total_gpus",
  "federated/wire_mb_in",
  "federated/wire_mb_out",
  "federated/delta_norm",
  "federated/delta_norm_median",
]);

const NEUTRAL_LEAF_TOKENS = new Set([
  "step",
  "steps",
  "global_step",
  "epoch",
  "epochs",
  "iter",
  "iters",
  "iteration",
  "iterations",
  "samples_seen",
  "training_seconds",
  "elapsed_seconds",
  "wall_seconds",
  "total_seconds",
  "count",
  "counts",
  "total_count",
  "version",
  "syncs",
]);

const LOWER_UNITS = new Set([
  "fid",
  "fd",
  "kid",
  "lpips",
  "mse",
  "rmse",
  "mae",
  "l1",
  "l2",
  "dist",
  "distance",
  "error",
  "err",
  "loss",
  "nll",
  "bpd",
  "perplexity",
  "ppl",
  "ms",
  "seconds",
  "sec",
  "normalized_chroma",
  "normalized_luminance_gradient",
]);

const HIGHER_UNITS = new Set([
  "is",
  "inception_score",
  "psnr",
  "ssim",
  "acc",
  "accuracy",
  "f1",
  "auc",
  "auroc",
  "ap",
  "map",
  "precision",
  "recall",
  "coverage",
  "win_rate",
  "steps/second",
  "samples/second",
  "it/s",
]);

const LOWER_TOKENS = new Set([
  "fid",
  "fd",
  "kid",
  "lpips",
  "mmd",
  "emd",
  "swd",
  "kl",
  "jsd",
  "nll",
  "bpd",
  "perplexity",
  "ppl",
  "l1",
  "l2",
  "linf",
  "mse",
  "rmse",
  "mae",
  "mape",
  "smape",
  "err",
  "error",
  "errors",
  "dist",
  "distance",
  "loss",
  "losses",
  "penalty",
  "reg",
  "regularizer",
  "latency",
  "rtt",
  "stall",
  "staleness",
  "rejected",
  "quarantined",
  "dropped",
  "fail",
  "failed",
  "failure",
  "nan",
  "inf",
  "divergence",
  "ms",
]);

const HIGHER_TOKENS = new Set([
  "precision",
  "recall",
  "coverage",
  "density",
  "psnr",
  "ssim",
  "ms_ssim",
  "aesthetic",
  "accuracy",
  "acc",
  "exact",
  "hit",
  "bbox",
  "f1",
  "iou",
  "miou",
  "dice",
  "auc",
  "auroc",
  "auprc",
  "ap",
  "map",
  "ndcg",
  "mrr",
  "bleu",
  "rouge",
  "meteor",
  "cider",
  "win",
  "wins",
  "success",
  "score",
  "scores",
  "reward",
  "throughput",
  "fps",
  "sps",
  "speedup",
  "confidence",
  "conf",
]);

const FID_TOKEN_RE = /^fid(?:\d+k?)?$/;
const FD_TOKEN_RE = /^fd(?:\d+k?)?$/;
const IS_LEAF_RE =
  /^(?:is(?:\d+k?)?(?:_(?:mean|score|std|train|val|test|heldout))?|inception_score|[a-z0-9]+_is(?:\d+k?)?)$/;
const NO_IDEAL = Symbol("NO_IDEAL");

const finite = (value) => typeof value === "number" && Number.isFinite(value);

export function formatTargetValue(value) {
  if (!finite(value)) return "";
  if (Math.abs(value) < 1e-12) return "0";
  const roundedInt = Math.round(value);
  if (Math.abs(value - roundedInt) < 1e-9) return String(roundedInt);
  for (const digits of [1, 2, 3]) {
    const candidate = Number(value.toFixed(digits));
    if (Math.abs(value - candidate) < 1e-9) {
      return candidate.toFixed(digits).replace(/\.?0+$/, "");
    }
  }
  if (Math.abs(value) >= 100) return value.toFixed(1).replace(/\.?0+$/, "");
  if (Math.abs(value) >= 0.05) return value.toFixed(2).replace(/\.?0+$/, "");
  return Number(value.toPrecision(3)).toString();
}

function makeHigher(note) {
  const cleanNote = typeof note === "string" && note.trim() ? note.trim() : null;
  const tooltip = cleanNote
    ? `Ideal: higher is better (${cleanNote})`
    : "Ideal: higher is better";
  return cleanNote
    ? { kind: "higher", label: "↑", tooltip, note: cleanNote }
    : { kind: "higher", label: "↑", tooltip };
}

function makeLower(note) {
  const cleanNote = typeof note === "string" && note.trim() ? note.trim() : null;
  const tooltip = cleanNote
    ? `Ideal: lower is better (${cleanNote})`
    : "Ideal: lower is better";
  return cleanNote
    ? { kind: "lower", label: "↓", tooltip, note: cleanNote }
    : { kind: "lower", label: "↓", tooltip };
}

function makeTarget(target, note) {
  if (!finite(target)) return null;
  const num = Math.abs(target) < 1e-12 ? 0 : target;
  const display = formatTargetValue(num);
  const cleanNote = typeof note === "string" && note.trim() ? note.trim() : null;
  const tooltip = cleanNote
    ? `Ideal target: ${display} (${cleanNote})`
    : `Ideal target: ${display}`;
  const out = {
    kind: "target",
    target: num,
    display,
    label: `→ ${display}`,
    tooltip,
  };
  if (cleanNote) out.note = cleanNote;
  return out;
}

export function normalizeIdeal(raw) {
  if (!raw || typeof raw !== "object") return null;
  const kind = raw.kind;
  const note = typeof raw.note === "string" && raw.note.trim() ? raw.note.trim() : null;
  if (kind === "higher" || kind === "maximize" || kind === "up") {
    const base = makeHigher(note);
    if (typeof raw.tooltip === "string" && raw.tooltip.trim()) base.tooltip = raw.tooltip.trim();
    return base;
  }
  if (kind === "lower" || kind === "minimize" || kind === "down") {
    const base = makeLower(note);
    if (typeof raw.tooltip === "string" && raw.tooltip.trim()) base.tooltip = raw.tooltip.trim();
    return base;
  }
  if (kind === "target" && finite(raw.target)) {
    const base = makeTarget(raw.target, note);
    if (typeof raw.display === "string" && raw.display.trim()) {
      base.display = raw.display.trim();
      base.label = `→ ${base.display}`;
    }
    if (typeof raw.tooltip === "string" && raw.tooltip.trim()) base.tooltip = raw.tooltip.trim();
    return base;
  }
  return null;
}

function adversarialNashTargets(config) {
  if (!config || typeof config !== "object") {
    return {
      dRaw: 2 * LN2,
      dNote: "2 ln 2 Nash equilibrium",
      gRaw: LN2,
      gNote: "ln 2 Nash equilibrium",
      criticScore: 0,
      criticScoreNote: "Zero-centered score at Nash equilibrium",
    };
  }
  const recipe = config.recipe && typeof config.recipe === "object" ? config.recipe : {};
  const formulation = String(recipe.critic_formulation || recipe.name || "").trim().toLowerCase();
  const lossName =
    typeof recipe.loss === "string" && recipe.loss.trim()
      ? recipe.loss.trim().toLowerCase()
      : "relativistic";

  if (lossName === "relativistic") {
    if (formulation === "bispf") {
      return {
        dRaw: null,
        dNote: null,
        gRaw: null,
        gNote: null,
        criticScore: 0,
        criticScoreNote: "Zero-centered score at Nash equilibrium",
      };
    }
    return {
      dRaw: LN2,
      dNote: "ln 2 Nash equilibrium (relativistic)",
      gRaw: LN2,
      gNote: "ln 2 Nash equilibrium (relativistic)",
      criticScore: 0,
      criticScoreNote: "Zero-centered score at Nash equilibrium",
    };
  }

  if (lossName === "non_saturating") {
    const isBlended = BLENDED_NS_FORMULATIONS.has(formulation);
    let blend = isBlended
      ? finite(recipe.rhbi_fibre_rel_blend)
        ? recipe.rhbi_fibre_rel_blend
        : 0.5
      : 0;
    blend = Math.max(0, Math.min(1, blend));
    const t1cWeight = finite(recipe.t1c_weight) ? recipe.t1c_weight : 1;

    let dRaw = 2 * LN2;
    let dNote = "2 ln 2 Nash equilibrium";
    if (isBlended && blend > 0 && t1cWeight > 0) {
      const coeff = 2 - blend;
      dRaw = coeff * LN2;
      dNote = `${formatTargetValue(coeff)} ln 2 Nash equilibrium (${formulation})`;
    }

    let gRaw = LN2;
    let gNote = "ln 2 Nash equilibrium";
    if (ZERO_G_FORMULATIONS.has(formulation)) {
      gRaw = 0;
      gNote = "Zero transport cost at equilibrium";
    } else if (isBlended && t1cWeight > 0 && Math.abs(t1cWeight - 1) > 1e-9) {
      gRaw = t1cWeight * LN2;
      gNote = `${formatTargetValue(t1cWeight)} ln 2 Nash equilibrium`;
    }
    return {
      dRaw,
      dNote,
      gRaw,
      gNote,
      criticScore: 0,
      criticScoreNote: "Zero-centered score at Nash equilibrium",
    };
  }

  if (lossName === "least_squares") {
    const raw = Array.isArray(recipe.loss_labels) && recipe.loss_labels.length === 3
      ? recipe.loss_labels
      : [0, 1, 1];
    const [a, b, c] = raw.every(finite) ? raw : [0, 1, 1];
    const dStar = 0.5 * (a + b);
    return {
      dRaw: 0.25 * (b - a) ** 2,
      dNote: "Least-squares Nash equilibrium",
      gRaw: 0.5 * (dStar - c) ** 2,
      gNote: "Least-squares Nash equilibrium",
      criticScore: dStar,
      criticScoreNote: `Least-squares Nash score (${formatTargetValue(dStar)})`,
    };
  }

  if (lossName === "hinge") {
    return {
      dRaw: 2,
      dNote: "Hinge Nash equilibrium",
      gRaw: 0,
      gNote: "Hinge Nash equilibrium",
      criticScore: 0,
      criticScoreNote: "Zero-centered score at Nash equilibrium",
    };
  }

  if (lossName === "wasserstein") {
    return {
      dRaw: 0,
      dNote: "Wasserstein equilibrium (zero critic gap)",
      gRaw: null,
      gNote: null,
      criticScore: null,
      criticScoreNote: null,
    };
  }

  return {
    dRaw: null,
    dNote: null,
    gRaw: null,
    gNote: null,
    criticScore: null,
    criticScoreNote: null,
  };
}

function adversarialTerms(config) {
  if (!config || typeof config !== "object") {
    return [{ id: "adversarial", criticWeight: 1, generatorWeight: 1 }];
  }
  const primary = config.adversarial && typeof config.adversarial === "object" ? config.adversarial : {};
  const pWeight = finite(primary.weight) ? primary.weight : 1;
  const terms = [
    {
      id: primary.id || "adversarial",
      criticWeight: finite(primary.critic_weight) ? primary.critic_weight : pWeight,
      generatorWeight: finite(primary.generator_weight) ? primary.generator_weight : pWeight,
    },
  ];
  if (Array.isArray(config.adversarial_terms)) {
    for (const spec of config.adversarial_terms) {
      if (!spec || typeof spec !== "object" || typeof spec.id !== "string" || !spec.id) continue;
      const w = finite(spec.weight) ? spec.weight : 1;
      terms.push({
        id: spec.id,
        criticWeight: finite(spec.critic_weight) ? spec.critic_weight : w,
        generatorWeight: finite(spec.generator_weight) ? spec.generator_weight : w,
      });
    }
  }
  return terms;
}

function builtinIdeal(metricId, config) {
  if (NEUTRAL_EXACT_IDS.has(metricId) || metricId.startsWith("progress/")) {
    return NO_IDEAL;
  }

  const nash = adversarialNashTargets(config);
  const terms = adversarialTerms(config);
  const termsById = new Map(terms.map((t) => [t.id, t]));
  const dWeightSum = terms.reduce((acc, t) => acc + t.criticWeight, 0);
  const gWeightSum = terms.reduce((acc, t) => acc + t.generatorWeight, 0);

  if (metricId === "loss/d_adversarial_raw") {
    return nash.dRaw !== null ? makeTarget(nash.dRaw, nash.dNote) : NO_IDEAL;
  }
  if (metricId === "loss/g_adversarial_raw") {
    return nash.gRaw !== null ? makeTarget(nash.gRaw, nash.gNote) : NO_IDEAL;
  }
  if (metricId === "loss/d_adversarial" || metricId === "loss/d_total") {
    if (nash.dRaw === null || dWeightSum <= 0) return NO_IDEAL;
    const note =
      Math.abs(dWeightSum - 1) > 1e-9
        ? `${nash.dNote} (weighted ×${formatTargetValue(dWeightSum)})`
        : nash.dNote;
    return makeTarget(dWeightSum * nash.dRaw, note);
  }
  if (metricId === "loss/g_adversarial") {
    if (nash.gRaw === null || gWeightSum <= 0) return NO_IDEAL;
    const note =
      Math.abs(gWeightSum - 1) > 1e-9
        ? `${nash.gNote} (weighted ×${formatTargetValue(gWeightSum)})`
        : nash.gNote;
    return makeTarget(gWeightSum * nash.gRaw, note);
  }
  if (metricId === "loss/g_total") {
    if (gWeightSum <= 0) {
      return config?.objectives ? makeLower("auxiliary generator objective") : NO_IDEAL;
    }
    if (nash.gRaw === null) return NO_IDEAL;
    const note =
      Math.abs(gWeightSum - 1) > 1e-9
        ? `${nash.gNote} (weighted ×${formatTargetValue(gWeightSum)})`
        : nash.gNote;
    return makeTarget(gWeightSum * nash.gRaw, note);
  }
  if (metricId === "loss/total") {
    if (nash.dRaw === null || nash.gRaw === null || (dWeightSum <= 0 && gWeightSum <= 0)) {
      return NO_IDEAL;
    }
    return makeTarget(
      dWeightSum * nash.dRaw + gWeightSum * nash.gRaw,
      "Nash equilibrium sum (D + G)",
    );
  }
  if (
    metricId === "loss/gradient_penalty" ||
    metricId === "loss/prior_regularizer" ||
    metricId.startsWith("loss/objectives/")
  ) {
    return makeLower();
  }
  if (metricId.startsWith("loss/critics/")) {
    const parts = metricId.split("/");
    if (parts.length === 4) {
      const [, , tid, kind] = parts;
      if (kind === "gradient_penalty") return makeLower();
      if (kind === "d_adversarial" || kind === "d_total") {
        const term = termsById.get(tid);
        const w = term ? term.criticWeight : 1;
        if (nash.dRaw === null || w <= 0) return NO_IDEAL;
        const note =
          Math.abs(w - 1) > 1e-9
            ? `${nash.dNote} (weighted ×${formatTargetValue(w)})`
            : nash.dNote;
        return makeTarget(w * nash.dRaw, note);
      }
    }
  }

  if (metricId === "critic/accuracy") {
    return makeTarget(0.5, "50% chance-level Nash equilibrium");
  }
  if (metricId === "critic/margin") {
    return makeTarget(0, "Zero real-fake gap at Nash equilibrium");
  }
  if (metricId === "critic/real_mean" || metricId === "critic/fake_mean") {
    return nash.criticScore !== null
      ? makeTarget(nash.criticScore, nash.criticScoreNote)
      : NO_IDEAL;
  }
  if (metricId === "critic/thermal_scale") {
    return makeTarget(1, "Unthrottled nominal thermal scale");
  }
  if (metricId.startsWith("critic/") && metricId.split("/").length === 3) {
    const kind = metricId.split("/")[2];
    if (kind === "margin") return makeTarget(0, "Zero real-fake gap at Nash equilibrium");
    if (kind === "real_mean" || kind === "fake_mean") {
      return nash.criticScore !== null
        ? makeTarget(nash.criticScore, nash.criticScoreNote)
        : NO_IDEAL;
    }
    if (kind === "thermal_scale" || kind === "raw_thermal_scale") {
      return makeTarget(1, "Unthrottled nominal thermal scale");
    }
    if (kind === "accuracy") return makeTarget(0.5, "50% chance-level Nash equilibrium");
  }

  if (metricId === "diversity/ratio" || metricId === "diversity/pooled4_ratio") {
    return makeTarget(1, "Matches real sample spread");
  }
  if (metricId === "prior/particle_rms") {
    const targetStd = config?.prior_regularizer?.target_std;
    const val = finite(targetStd) && targetStd > 0 ? targetStd : 1;
    return makeTarget(val, Math.abs(val - 1) > 1e-9 ? "Target particle RMS" : "Unit particle RMS target");
  }
  if (metricId === "optimizer/d_guard_ratio") {
    return makeTarget(1, "Nominal unclipped guard ratio");
  }
  if (metricId === "optimizer/lr_scale") {
    return makeTarget(1, "Nominal unannealed LR multiplier");
  }
  if (metricId.startsWith("grad_norm/")) {
    return makeLower("bounded stable gradients");
  }
  if (metricId.startsWith("throughput/")) {
    return makeHigher();
  }
  if (metricId.startsWith("timing/")) {
    const leaf = metricId.slice("timing/".length);
    if (
      leaf === "training_seconds" ||
      leaf === "elapsed_seconds" ||
      leaf === "wall_seconds" ||
      leaf === "total_seconds"
    ) {
      return NO_IDEAL;
    }
    return makeLower("faster update time");
  }
  if (
    metricId === "federated/effective_steps_per_second" ||
    metricId === "federated/speedup_ratio" ||
    metricId === "federated/mean_worker_gpu_util_pct"
  ) {
    return makeHigher();
  }
  if (
    metricId === "federated/staleness" ||
    metricId === "federated/rejected" ||
    metricId === "federated/workers_dropped" ||
    metricId === "federated/workers_quarantined" ||
    metricId === "federated/mean_worker_rtt_ms" ||
    metricId === "federated/mean_sync_stall_ms" ||
    metricId === "federated/queue_depth"
  ) {
    return makeLower();
  }
  return null;
}

function heuristicIdeal(metricId, definition) {
  const normalized = metricId.trim().toLowerCase();
  if (!normalized || NEUTRAL_EXACT_IDS.has(normalized) || normalized.startsWith("progress/")) {
    return null;
  }
  const leaf = normalized.split("/").at(-1) || "";
  if (NEUTRAL_LEAF_TOKENS.has(leaf)) return null;

  const unit =
    definition && typeof definition.unit === "string"
      ? definition.unit.trim().toLowerCase()
      : "";
  if (LOWER_UNITS.has(unit)) return makeLower();
  if (HIGHER_UNITS.has(unit)) return makeHigher();

  const leafTokens = leaf.split(/[^a-z0-9]+/).filter(Boolean);
  const allTokens = normalized.split(/[^a-z0-9]+/).filter(Boolean);
  if (!leafTokens.length) return null;

  for (const tokens of [leafTokens, allTokens]) {
    if (
      tokens.some(
        (tok) => LOWER_TOKENS.has(tok) || FID_TOKEN_RE.test(tok) || FD_TOKEN_RE.test(tok),
      )
    ) {
      return makeLower();
    }
  }
  if (
    (leaf.endsWith("_sec") || leaf.endsWith("_seconds") || leaf.endsWith("_ms")) &&
    !NEUTRAL_LEAF_TOKENS.has(leaf)
  ) {
    return makeLower();
  }
  if (IS_LEAF_RE.test(leaf)) return makeHigher();

  for (const tokens of [leafTokens, allTokens]) {
    if (tokens.some((tok) => HIGHER_TOKENS.has(tok))) return makeHigher();
  }
  if (
    leaf.endsWith("_rate") &&
    !["rate", "learning_rate", "lr_rate", "decay_rate"].includes(leaf)
  ) {
    return makeHigher();
  }
  return null;
}

/**
 * Resolve ideal direction or equilibrium target for any metric or evaluation.
 *
 * Precedence:
 * 1. Explicit `definition.ideal`
 * 2. Server-resolved `metricIdeals[metricId]` (formulation- and keep_best-aware)
 * 3. Explicit `definition.direction` / `higher_is_better` / `lower_is_better` / `target`
 * 4. Configured `run.config.checkpoints.keep_best`
 * 5. Built-in metric table
 * 6. Safe fallback heuristics (neutral counters always return null)
 */
export function resolveMetricIdeal(metricId, definition = null, { metricIdeals = null, run = null } = {}) {
  if (typeof metricId !== "string" || !metricId.trim()) return null;

  if (definition && typeof definition === "object") {
    const explicit = normalizeIdeal(definition.ideal);
    if (explicit) return explicit;
  }

  const idealsMap =
    metricIdeals && typeof metricIdeals === "object"
      ? metricIdeals
      : run && typeof run.metric_ideals === "object"
        ? run.metric_ideals
        : null;
  if (idealsMap && Object.hasOwn(idealsMap, metricId)) {
    const fromRun = normalizeIdeal(idealsMap[metricId]);
    if (fromRun) return fromRun;
  }

  if (definition && typeof definition === "object") {
    if (definition.direction === "maximize") return makeHigher();
    if (definition.direction === "minimize") return makeLower();
    if (definition.higher_is_better === true || definition.lower_is_better === false) {
      return makeHigher();
    }
    if (definition.lower_is_better === true || definition.higher_is_better === false) {
      return makeLower();
    }
    if (finite(definition.target)) {
      return makeTarget(definition.target, definition.target_note);
    }
  }

  const keepBest = run?.config?.checkpoints?.keep_best;
  if (keepBest && typeof keepBest === "object" && keepBest.metric === metricId) {
    const mode = String(keepBest.mode || "").trim().toLowerCase();
    if (mode === "max" || mode === "maximize") return makeHigher("configured keep_best target");
    if (mode === "min" || mode === "minimize") return makeLower("configured keep_best target");
  }

  const cfg = run?.config && typeof run.config === "object" ? run.config : null;
  const builtin = builtinIdeal(metricId, cfg);
  if (builtin === NO_IDEAL) return null;
  if (builtin) return builtin;

  return heuristicIdeal(metricId, definition);
}

/**
 * Create a compact, accessible inline indicator element for an ideal semantic.
 * Pass `decorative: true` inside accessible labels/headings whose exact text is asserted.
 */
export function createIdealBadge(ideal, { compact = false, decorative = false } = {}) {
  if (!ideal) return null;
  const span = document.createElement("span");
  span.className = `metric-ideal ideal-${ideal.kind}${compact ? " is-compact" : ""}`;
  span.dataset.idealKind = ideal.kind;
  if (ideal.kind === "target" && finite(ideal.target)) {
    span.dataset.idealTarget = String(ideal.target);
  }
  span.textContent = ideal.label;
  span.title = ideal.tooltip;
  if (decorative) {
    span.setAttribute("aria-hidden", "true");
  } else {
    span.setAttribute("aria-label", ideal.tooltip);
  }
  return span;
}

/**
 * Update an existing placeholder element (e.g., `#g-loss-ideal`, `#d-loss-ideal`) in place.
 */
export function syncIdealBadge(element, ideal, { compact = true, decorative = true } = {}) {
  if (!element) return;
  if (!ideal) {
    element.textContent = "";
    element.hidden = true;
    element.removeAttribute("title");
    delete element.dataset.idealKind;
    delete element.dataset.idealTarget;
    return;
  }
  element.className = `metric-ideal ideal-${ideal.kind}${compact ? " is-compact" : ""}`;
  element.dataset.idealKind = ideal.kind;
  if (ideal.kind === "target" && finite(ideal.target)) {
    element.dataset.idealTarget = String(ideal.target);
  } else {
    delete element.dataset.idealTarget;
  }
  element.textContent = ideal.label;
  element.title = ideal.tooltip;
  if (decorative) element.setAttribute("aria-hidden", "true");
  else element.setAttribute("aria-label", ideal.tooltip);
  element.hidden = false;
}

/**
 * Build a subtle dashed horizontal ECharts markLine when the metric has a finite equilibrium target.
 */
export function buildIdealMarkLine(ideal, { palette = {} } = {}) {
  if (!ideal || ideal.kind !== "target" || !finite(ideal.target)) return [];
  const lineColor = palette.lilac || "#d7bdf6";
  return [
    {
      yAxis: ideal.target,
      name: ideal.label,
      tooltipText: ideal.tooltip,
      isIdealTarget: true,
      lineStyle: {
        color: lineColor,
        type: "dashed",
        width: 1.25,
        opacity: 0.72,
      },
      label: {
        show: true,
        position: "insideEndTop",
        formatter: `Ideal ${ideal.display}`,
        color: lineColor,
        fontSize: 10,
        distance: 4,
      },
    },
  ];
}
