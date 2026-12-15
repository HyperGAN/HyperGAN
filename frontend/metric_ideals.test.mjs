import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildIdealMarkLine,
  formatTargetValue,
  normalizeIdeal,
  resolveMetricIdeal,
} from "./src/metric_ideals.js";

test("formatTargetValue keeps Nash targets crisp and trims trailing zeroes", () => {
  assert.equal(formatTargetValue(0), "0");
  assert.equal(formatTargetValue(-0), "0");
  assert.equal(formatTargetValue(1.0), "1");
  assert.equal(formatTargetValue(0.5), "0.5");
  assert.equal(formatTargetValue(Math.LN2), "0.69");
  assert.equal(formatTargetValue(1.5 * Math.LN2), "1.04");
  assert.equal(formatTargetValue(2 * Math.LN2), "1.39");
  assert.equal(formatTargetValue(2.5 * Math.LN2), "1.73");
  assert.equal(formatTargetValue(0.125), "0.125");
  assert.equal(formatTargetValue(0.25), "0.25");
});

test("resolveMetricIdeal computes exact formulation-aware ParticleGAN Nash equilibria", () => {
  const v20Run = {
    config: {
      recipe: {
        critic_formulation: "unified_v20",
        loss: "non_saturating",
        rhbi_fibre_rel_blend: 0.5,
        t1c_weight: 1.0,
      },
    },
  };
  const gV20 = resolveMetricIdeal("loss/g_adversarial", null, { run: v20Run });
  assert.equal(gV20.kind, "target");
  assert.equal(gV20.label, "→ 0.69");
  assert.match(gV20.tooltip, /0\.69/);
  assert.match(gV20.tooltip, /ln 2 Nash equilibrium/);

  const dV20 = resolveMetricIdeal("loss/d_adversarial", null, { run: v20Run });
  assert.equal(dV20.kind, "target");
  assert.equal(dV20.label, "→ 1.04");
  assert.match(dV20.tooltip, /1\.5 ln 2/);

  const totV20 = resolveMetricIdeal("loss/total", null, { run: v20Run });
  assert.equal(totV20.kind, "target");
  assert.equal(totV20.label, "→ 1.73");

  const plainNsRun = {
    config: {
      recipe: { critic_formulation: "empf", loss: "non_saturating" },
    },
  };
  assert.equal(resolveMetricIdeal("loss/d_adversarial", null, { run: plainNsRun }).label, "→ 1.39");
  assert.equal(resolveMetricIdeal("loss/g_adversarial", null, { run: plainNsRun }).label, "→ 0.69");

  const relRun = {
    config: {
      recipe: { critic_formulation: "ka2", loss: "relativistic" },
    },
  };
  assert.equal(resolveMetricIdeal("loss/d_adversarial", null, { run: relRun }).label, "→ 0.69");
  assert.equal(resolveMetricIdeal("loss/g_adversarial", null, { run: relRun }).label, "→ 0.69");

  const bispfRel = {
    config: { recipe: { critic_formulation: "bispf", loss: "relativistic" } },
  };
  assert.equal(resolveMetricIdeal("loss/d_adversarial", null, { run: bispfRel }), null);
  assert.equal(resolveMetricIdeal("loss/g_adversarial", null, { run: bispfRel }), null);

  const wganRun = {
    config: { recipe: { loss: "wasserstein" } },
  };
  assert.equal(resolveMetricIdeal("loss/d_adversarial", null, { run: wganRun }).label, "→ 0");
  assert.equal(resolveMetricIdeal("loss/g_adversarial", null, { run: wganRun }), null);
  assert.equal(resolveMetricIdeal("critic/real_mean", null, { run: wganRun }), null);
  assert.equal(resolveMetricIdeal("critic/margin", null, { run: wganRun }).label, "→ 0");

  const lsganRun = {
    config: { recipe: { loss: "least_squares", loss_labels: [0, 1, 1] } },
  };
  assert.equal(resolveMetricIdeal("loss/d_adversarial", null, { run: lsganRun }).label, "→ 0.25");
  assert.equal(resolveMetricIdeal("loss/g_adversarial", null, { run: lsganRun }).label, "→ 0.125");
  assert.equal(resolveMetricIdeal("critic/real_mean", null, { run: lsganRun }).label, "→ 0.5");

  const hingeRun = {
    config: { recipe: { loss: "hinge" } },
  };
  assert.equal(resolveMetricIdeal("loss/d_adversarial", null, { run: hingeRun }).label, "→ 2");
  assert.equal(resolveMetricIdeal("loss/g_adversarial", null, { run: hingeRun }).label, "→ 0");
});

test("resolveMetricIdeal classifies built-in training metrics, neutral counters, and custom eval heuristics", () => {
  // Equilibrium targets
  assert.equal(resolveMetricIdeal("critic/accuracy").label, "→ 0.5");
  assert.equal(resolveMetricIdeal("critic/margin").label, "→ 0");
  assert.equal(resolveMetricIdeal("critic/real_mean").label, "→ 0");
  assert.equal(resolveMetricIdeal("critic/fake_mean").label, "→ 0");
  assert.equal(resolveMetricIdeal("critic/thermal_scale").label, "→ 1");
  assert.equal(resolveMetricIdeal("critic/main/raw_thermal_scale").label, "→ 1");
  assert.equal(resolveMetricIdeal("diversity/ratio").label, "→ 1");
  assert.equal(resolveMetricIdeal("diversity/pooled4_ratio").label, "→ 1");
  assert.equal(resolveMetricIdeal("prior/particle_rms").label, "→ 1");
  assert.equal(
    resolveMetricIdeal("prior/particle_rms", null, {
      run: { config: { prior_regularizer: { target_std: 0.75 } } },
    }).label,
    "→ 0.75",
  );
  assert.equal(resolveMetricIdeal("optimizer/d_guard_ratio").label, "→ 1");
  assert.equal(resolveMetricIdeal("optimizer/lr_scale").label, "→ 1");

  // Higher / lower built-ins
  assert.equal(resolveMetricIdeal("throughput/steps_per_second").label, "↑");
  assert.equal(resolveMetricIdeal("loss/gradient_penalty").label, "↓");
  assert.equal(resolveMetricIdeal("loss/prior_regularizer").label, "↓");
  assert.equal(resolveMetricIdeal("grad_norm/generator").label, "↓");
  assert.equal(resolveMetricIdeal("timing/step_seconds").label, "↓");

  // Neutral counters get NO arrow
  assert.equal(resolveMetricIdeal("progress/samples_seen"), null);
  assert.equal(resolveMetricIdeal("step"), null);
  assert.equal(resolveMetricIdeal("timing/training_seconds"), null);
  assert.equal(resolveMetricIdeal("diversity/generated_rms"), null);
  assert.equal(resolveMetricIdeal("custom/opaque_signal"), null);

  // Custom eval heuristics
  assert.equal(resolveMetricIdeal("sm_val/exact_step_match").label, "↑");
  assert.equal(resolveMetricIdeal("sm_val/click_in_bbox").label, "↑");
  assert.equal(resolveMetricIdeal("sm_val/span_token_f1").label, "↑");
  assert.equal(resolveMetricIdeal("sm_val/click_l2").label, "↓");
  assert.equal(resolveMetricIdeal("sm_val/click_l2_center").label, "↓");
  assert.equal(resolveMetricIdeal("fid50k_train").label, "↓");
  assert.equal(resolveMetricIdeal("fd_dinov2").label, "↓");
  assert.equal(resolveMetricIdeal("precision").label, "↑");
  assert.equal(resolveMetricIdeal("recall").label, "↑");
  assert.equal(resolveMetricIdeal("is50k_train").label, "↑");
  assert.equal(resolveMetricIdeal("this_is_a_counter"), null);
});

test("resolveMetricIdeal respects explicit metadata, run.metric_ideals, and keep_best precedence", () => {
  const fromDef = resolveMetricIdeal("custom/metric", {
    ideal: { kind: "target", target: 0.5, note: "balanced" },
    direction: "minimize",
  });
  assert.equal(fromDef.kind, "target");
  assert.equal(fromDef.label, "→ 0.5");

  const fromRunMap = resolveMetricIdeal("loss/d_total", { direction: "none" }, {
    run: {
      metric_ideals: {
        "loss/d_total": { kind: "target", target: 1.5 * Math.LN2, note: "1.5 ln 2 Nash" },
      },
    },
  });
  assert.equal(fromRunMap.label, "→ 1.04");

  const fromDirection = resolveMetricIdeal("custom/custom_eval", { direction: "maximize" });
  assert.equal(fromDirection.label, "↑");

  const fromKeepBest = resolveMetricIdeal("custom/score_x", null, {
    run: { config: { checkpoints: { keep_best: { metric: "custom/score_x", mode: "min" } } } },
  });
  assert.equal(fromKeepBest.label, "↓");

  const fromBool = resolveMetricIdeal("custom/foo", { higher_is_better: true });
  assert.equal(fromBool.label, "↑");
});

test("buildIdealMarkLine emits a dashed horizontal line only for finite target ideals", () => {
  assert.deepEqual(buildIdealMarkLine(null), []);
  assert.deepEqual(buildIdealMarkLine(normalizeIdeal({ kind: "higher" })), []);
  assert.deepEqual(buildIdealMarkLine(normalizeIdeal({ kind: "lower" })), []);

  const target = resolveMetricIdeal("critic/accuracy");
  const lines = buildIdealMarkLine(target, { palette: { lilac: "#6b409a" } });
  assert.equal(lines.length, 1);
  assert.equal(lines[0].yAxis, 0.5);
  assert.equal(lines[0].isIdealTarget, true);
  assert.equal(lines[0].lineStyle.type, "dashed");
  assert.equal(lines[0].lineStyle.color, "#6b409a");
  assert.equal(lines[0].label.formatter, "Ideal 0.5");
  assert.match(lines[0].tooltipText, /0\.5/);
});
