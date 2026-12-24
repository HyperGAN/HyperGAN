"""Unit & API contract tests for ideal direction and Nash equilibrium targets."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import pytest

from hypergan.config import resolve_config
from hypergan.metric_ideals import (
    adversarial_nash_targets,
    catalog_metric_ideals,
    format_target_value,
    metric_ideal,
)
from hypergan.metrics import digest as catalog_digest, metric_catalog
from hypergan.web_schema import schemas as web_schemas
from hypergan.web_server import render_run_index_html
from hypergan.web_service import ObservationService

LN2 = math.log(2.0)


def test_format_target_value_compact_display():
    assert format_target_value(0.0) == "0"
    assert format_target_value(-0.0) == "0"
    assert format_target_value(1.0) == "1"
    assert format_target_value(0.5) == "0.5"
    assert format_target_value(LN2) == "0.69"
    assert format_target_value(1.5 * LN2) == "1.04"
    assert format_target_value(2.0 * LN2) == "1.39"
    assert format_target_value(2.5 * LN2) == "1.73"
    assert format_target_value(0.25) == "0.25"
    assert format_target_value(0.125) == "0.125"


@pytest.mark.parametrize(
    "recipe,expected_d,expected_g,expected_total,expected_score",
    [
        # ParticleGAN unified_v22 (blended non-saturating: blend=0.5 -> 1.5*ln2 for D, ln2 for G)
        (
            {"critic_formulation": "unified_v22", "loss": "non_saturating", "rhbi_fibre_rel_blend": 0.5, "t1c_weight": 1.0},
            "→ 1.04",
            "→ 0.69",
            "→ 1.73",
            "→ 0",
        ),
        # ParticleGAN unified_v20 (blended non-saturating: blend=0.5 -> 1.5*ln2 for D, ln2 for G)
        (
            {"critic_formulation": "unified_v20", "loss": "non_saturating", "rhbi_fibre_rel_blend": 0.5, "t1c_weight": 1.0},
            "→ 1.04",
            "→ 0.69",
            "→ 1.73",
            "→ 0",
        ),
        # Plain non-saturating GAN (2*ln2 for D, ln2 for G)
        (
            {"critic_formulation": "empf", "loss": "non_saturating"},
            "→ 1.39",
            "→ 0.69",
            "→ 2.08",
            "→ 0",
        ),
        # Blended formulation with blend=0 falls back to 2*ln2
        (
            {"critic_formulation": "unified_v20", "loss": "non_saturating", "rhbi_fibre_rel_blend": 0.0, "t1c_weight": 1.0},
            "→ 1.39",
            "→ 0.69",
            "→ 2.08",
            "→ 0",
        ),
        # Relativistic GAN (ln2 for both D and G)
        (
            {"critic_formulation": "ka2", "loss": "relativistic"},
            "→ 0.69",
            "→ 0.69",
            "→ 1.39",
            "→ 0",
        ),
        # Default empty recipe restores relativistic in Recipe.from_dict({})
        (
            {},
            "→ 0.69",
            "→ 0.69",
            "→ 1.39",
            "→ 0",
        ),
        # RHBI / T1 coupling: G target is 0 (pure OT), D target is 2*ln2
        (
            {"critic_formulation": "rhbi", "loss": "non_saturating"},
            "→ 1.39",
            "→ 0",
            "→ 1.39",
            "→ 0",
        ),
        # Least squares GAN with default labels (0, 1, 1)
        (
            {"loss": "least_squares", "loss_labels": [0.0, 1.0, 1.0]},
            "→ 0.25",
            "→ 0.125",
            "→ 0.375",
            "→ 0.5",
        ),
        # Hinge loss
        (
            {"loss": "hinge"},
            "→ 2",
            "→ 0",
            "→ 2",
            "→ 0",
        ),
        # Wasserstein loss: D gap -> 0, G & raw critic scores are shift-invariant (None)
        (
            {"loss": "wasserstein"},
            "→ 0",
            None,
            None,
            None,
        ),
        # BiSPF + relativistic scales with batch size -> no fixed scalar target
        (
            {"critic_formulation": "bispf", "loss": "relativistic"},
            None,
            None,
            None,
            "→ 0",
        ),
    ],
)
def test_adversarial_nash_targets_across_formulations(
    recipe, expected_d, expected_g, expected_total, expected_score
):
    config = {"recipe": recipe}
    d_adv = metric_ideal("loss/d_adversarial", config=config)
    d_tot = metric_ideal("loss/d_total", config=config)
    g_adv = metric_ideal("loss/g_adversarial", config=config)
    g_tot = metric_ideal("loss/g_total", config=config)
    total = metric_ideal("loss/total", config=config)
    real_m = metric_ideal("critic/real_mean", config=config)

    assert (d_adv["label"] if d_adv else None) == expected_d
    assert (d_tot["label"] if d_tot else None) == expected_d
    assert (g_adv["label"] if g_adv else None) == expected_g
    assert (g_tot["label"] if g_tot else None) == expected_g
    assert (total["label"] if total else None) == expected_total
    assert (real_m["label"] if real_m else None) == expected_score


def test_adversarial_weight_and_multi_critic_scaling():
    config = {
        "recipe": {"critic_formulation": "unified_v20", "loss": "non_saturating", "rhbi_fibre_rel_blend": 0.5},
        "adversarial": {"id": "main", "critic_weight": 1.0, "generator_weight": 2.0},
        "adversarial_terms": [{"id": "aux", "weight": 0.5}],
    }
    raw_d = metric_ideal("loss/d_adversarial_raw", config=config)
    weighted_d = metric_ideal("loss/d_adversarial", config=config)
    weighted_g = metric_ideal("loss/g_adversarial", config=config)
    aux_d = metric_ideal("loss/critics/aux/d_adversarial", config=config)

    assert raw_d["label"] == "→ 1.04"
    # Weighted sum of critics = (1.0 + 0.5) * 1.5 * ln2
    assert math.isclose(weighted_d["target"], 1.5 * 1.5 * LN2, rel_tol=1e-9)
    # Weighted G = (2.0 + 0.5) * ln2
    assert math.isclose(weighted_g["target"], 2.5 * LN2, rel_tol=1e-9)
    # Per-critic aux target = 0.5 * 1.5 * ln2
    assert math.isclose(aux_d["target"], 0.5 * 1.5 * LN2, rel_tol=1e-9)


def test_builtin_training_metrics_and_neutral_counters():
    cfg = {"recipe": {"critic_formulation": "unified_v20", "loss": "non_saturating"}}

    # Target equilibrium training metrics
    assert metric_ideal("critic/accuracy", config=cfg)["label"] == "→ 0.5"
    assert metric_ideal("critic/margin", config=cfg)["label"] == "→ 0"
    assert metric_ideal("critic/real_mean", config=cfg)["label"] == "→ 0"
    assert metric_ideal("critic/fake_mean", config=cfg)["label"] == "→ 0"
    assert metric_ideal("critic/thermal_scale", config=cfg)["label"] == "→ 1"
    assert metric_ideal("critic/main/thermal_scale", config=cfg)["label"] == "→ 1"
    assert metric_ideal("critic/main/raw_thermal_scale", config=cfg)["label"] == "→ 1"
    assert metric_ideal("diversity/ratio", config=cfg)["label"] == "→ 1"
    assert metric_ideal("diversity/pooled4_ratio", config=cfg)["label"] == "→ 1"
    assert metric_ideal("prior/particle_rms", config=cfg)["label"] == "→ 1"
    assert metric_ideal("prior/particle_rms", config={"prior_regularizer": {"target_std": 0.5}})["label"] == "→ 0.5"
    assert metric_ideal("optimizer/d_guard_ratio", config=cfg)["label"] == "→ 1"
    assert metric_ideal("optimizer/lr_scale", config=cfg)["label"] == "→ 1"

    # Lower is better
    for mid in (
        "loss/gradient_penalty",
        "loss/prior_regularizer",
        "loss/objectives/l1",
        "loss/critics/main/gradient_penalty",
        "grad_norm/generator",
        "grad_norm/critic",
        "timing/step_seconds",
        "federated/staleness",
        "federated/rejected",
        "federated/mean_worker_rtt_ms",
    ):
        ideal = metric_ideal(mid, config=cfg)
        assert ideal is not None and ideal["kind"] == "lower" and ideal["label"] == "↓", mid

    # Higher is better
    for mid in (
        "throughput/steps_per_second",
        "throughput/samples_per_second",
        "federated/effective_steps_per_second",
        "federated/speedup_ratio",
        "federated/mean_worker_gpu_util_pct",
    ):
        ideal = metric_ideal(mid, config=cfg)
        assert ideal is not None and ideal["kind"] == "higher" and ideal["label"] == "↑", mid

    # Neutral counters MUST have NO arrow
    for mid in (
        "progress/samples_seen",
        "progress/epoch",
        "step",
        "timing/training_seconds",
        "diversity/generated_rms",
        "diversity/reference_rms",
        "federated/version",
        "federated/syncs",
        "federated/active_workers",
    ):
        assert metric_ideal(mid, config=cfg) is None, f"{mid} should have no ideal arrow"


def test_custom_eval_heuristics_and_metadata_precedence():
    # Custom ScreenMancer & image eval heuristics
    for mid, expected_kind, expected_label in [
        ("sm_val/exact_step_match", "higher", "↑"),
        ("sm_val/click_in_bbox", "higher", "↑"),
        ("sm_val/span_token_f1", "higher", "↑"),
        ("sm_val/click_l2", "lower", "↓"),
        ("sm_val/click_l2_center", "lower", "↓"),
        ("fid50k_train", "lower", "↓"),
        ("fd_dinov2", "lower", "↓"),
        ("precision", "higher", "↑"),
        ("recall", "higher", "↑"),
        ("is50k_train", "higher", "↑"),
        ("eval/win_rate", "higher", "↑"),
        ("eval/error_rate", "lower", "↓"),
        ("eval/pixel_mse", "lower", "↓"),
    ]:
        ideal = metric_ideal(mid)
        assert ideal is not None, mid
        assert ideal["kind"] == expected_kind, mid
        assert ideal["label"] == expected_label, mid

    # Neutral or opaque names do NOT receive spurious arrows
    assert metric_ideal("this_is_a_counter") is None
    assert metric_ideal("custom/opaque_signal") is None
    assert metric_ideal("custom/step") is None

    # Precedence: explicit ideal > direction > bool flags > keep_best.mode > heuristic
    assert metric_ideal(
        "sm_val/click_l2",
        {"ideal": {"kind": "target", "target": 0.25, "note": "calibrated"}, "direction": "minimize"},
    )["label"] == "→ 0.25"
    assert metric_ideal("custom/foo", {"direction": "maximize"})["label"] == "↑"
    assert metric_ideal("custom/foo", {"direction": "minimize"})["label"] == "↓"
    assert metric_ideal("custom/foo", {"higher_is_better": True})["label"] == "↑"
    assert metric_ideal("custom/foo", {"lower_is_better": True})["label"] == "↓"
    assert metric_ideal(
        "custom/opaque",
        config={"checkpoints": {"keep_best": {"metric": "custom/opaque", "mode": "max"}}},
    )["label"] == "↑"
    assert metric_ideal(
        "custom/opaque",
        config={"checkpoints": {"keep_best": {"metric": "custom/opaque", "mode": "min"}}},
    )["label"] == "↓"


def test_metric_catalog_attaches_ideals_while_preserving_direction_contract():
    config = resolve_config({"recipe": {"critic_formulation": "unified_v20", "loss": "non_saturating"}})
    catalog = metric_catalog(config)
    metrics = catalog["metrics"]

    # Direction contract stays backward-compatible (diversity/ratio remains direction='none')
    assert metrics["diversity/ratio"]["direction"] == "none"
    assert metrics["diversity/ratio"]["ideal"]["label"] == "→ 1"
    assert metrics["loss/g_total"]["ideal"]["label"] == "→ 0.69"
    assert metrics["loss/d_total"]["ideal"]["label"] == "→ 1.04"
    assert metrics["critic/accuracy"]["ideal"]["label"] == "→ 0.5"
    assert metrics["critic/margin"]["ideal"]["label"] == "→ 0"
    assert metrics["loss/gradient_penalty"]["ideal"]["label"] == "↓"
    assert metrics["throughput/steps_per_second"]["ideal"]["label"] == "↑"
    assert "ideal" not in metrics["progress/samples_seen"]


def test_web_service_public_manifest_exposes_metric_ideals_for_legacy_catalog(tmp_path: Path):
    run_dir = tmp_path / "legacy-run"
    run_dir.mkdir()
    config = {
        "name": "legacy-v20",
        "recipe": {
            "critic_formulation": "unified_v20",
            "loss": "non_saturating",
            "rhbi_fibre_rel_blend": 0.5,
            "t1c_weight": 1.0,
        },
    }
    # Legacy catalog intentionally omits `ideal` fields to simulate pre-existing live runs
    def _entry(label, scope, direction, source="training"):
        desc = {"label": label, "kind": "scalar", "scope": scope, "direction": direction, "source": source}
        desc["definition_hash"] = catalog_digest(desc)
        return desc

    catalog = {
        "schema_version": 1,
        "metrics": {
            "loss/g_total": _entry("Generator total", "training", "none"),
            "loss/d_total": _entry("Discriminator total", "training", "none"),
            "critic/accuracy": _entry("Critic accuracy", "training", "none"),
            "diversity/ratio": _entry("Diversity ratio", "training", "none"),
            "progress/samples_seen": _entry("Samples seen", "training", "none"),
            "sm_val/exact_step_match": _entry("Exact step match", "snapshot", "maximize", source="custom:sm_val"),
            "sm_val/click_l2_center": _entry("Click L2", "snapshot", "minimize", source="custom:sm_val"),
        },
    }
    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir()
    revision = catalog_digest(catalog)
    (metrics_dir / f"catalog-{revision}.json").write_text(json.dumps(catalog), encoding="utf-8")
    manifest = {
        "run_id": "legacy-run-1",
        "status": "running",
        "steps": 100,
        "config": config,
        "metrics_catalog": revision,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    async def _load():
        service = ObservationService(run_dir)
        await service.start()
        try:
            return service.public_manifest()
        finally:
            await service.close()

    public = asyncio.run(_load())
    ideals = public["metric_ideals"]
    assert ideals["loss/g_total"]["label"] == "→ 0.69"
    assert ideals["loss/d_total"]["label"] == "→ 1.04"
    assert ideals["critic/accuracy"]["label"] == "→ 0.5"
    assert ideals["diversity/ratio"]["label"] == "→ 1"
    assert ideals["sm_val/exact_step_match"]["label"] == "↑"
    assert ideals["sm_val/click_l2_center"]["label"] == "↓"
    assert "progress/samples_seen" not in ideals


def test_openapi_schema_and_run_index_html_include_metric_ideals():
    schemas = web_schemas()
    assert "MetricIdeal" in schemas
    assert "metric_ideals" in schemas["Run"]["properties"]

    html = render_run_index_html([], Path("/tmp/runs"))
    assert 'ideal-lower' in html and '↓' in html
    assert 'ideal-higher' in html and '↑' in html
    assert 'Ideal: lower is better' in html
    assert 'Ideal: higher is better' in html
