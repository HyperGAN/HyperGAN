"""Unit tests for SwarmSubmissionGuard (4-stage Byzantine / flaky-GPU defense)."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch

from hypergan.federated.guard import (
    COMPONENT_GROUPS,
    GuardDecision,
    StrikeResult,
    SwarmSubmissionGuard,
)


# ==============================================================================
# 1. Stage 1: Pre-unpack round_metrics gate
# ==============================================================================


def test_round_metrics_gate_accepts_healthy_and_empty() -> None:
    guard = SwarmSubmissionGuard(max_gp_spike_ratio=20.0)
    assert guard.check_round_metrics(1, None).action == "accept"
    assert guard.check_round_metrics(1, {}).action == "accept"
    dec = guard.check_round_metrics(
        1,
        {"nan_steps": 0, "d_loss": 1.2, "g_loss": 0.8, "gp_max": 3.5},
        master_ema_gp=0.5,
    )
    assert dec.action == "accept"
    assert dec.accepted and not dec.rejected
    assert dec.clip_scale == 1.0


def test_round_metrics_gate_rejects_nan_steps_and_non_finite_scalars() -> None:
    guard = SwarmSubmissionGuard()

    dec_nan = guard.check_round_metrics(1, {"nan_steps": 2, "d_loss": 1.0})
    assert dec_nan.action == "reject"
    assert dec_nan.rejected and not dec_nan.accepted
    assert dec_nan.reason == "nan_steps"

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        dec_loss = guard.check_round_metrics(1, {"nan_steps": 0, "d_loss": bad_val})
        assert dec_loss.action == "reject"
        assert "non_finite_metric:d_loss" in dec_loss.reason

        dec_gp = guard.check_round_metrics(1, {"nan_steps": 0, "gp_max": bad_val})
        assert dec_gp.action == "reject"
        assert "non_finite_metric:gp_max" in dec_gp.reason

    # Nested non-finite scalar should also be caught.
    dec_nested = guard.check_round_metrics(1, {"losses": {"critic": float("nan")}})
    assert dec_nested.action == "reject"
    assert "non_finite_metric:losses.critic" in dec_nested.reason


def test_round_metrics_gate_gp_spike_ratio_and_floor() -> None:
    guard = SwarmSubmissionGuard(max_gp_spike_ratio=20.0)

    # Above baseline floor: master_ema_gp = 2.0 => threshold = 20 * 2.0 = 40.0
    assert guard.check_round_metrics(1, {"gp_max": 39.9}, master_ema_gp=2.0).action == "accept"
    dec_spike = guard.check_round_metrics(1, {"gp_max": 40.1}, master_ema_gp=2.0)
    assert dec_spike.action == "reject"
    assert dec_spike.reason == "gp_spike"
    assert dec_spike.details["threshold"] == pytest.approx(40.0)

    # Default baseline floor max(master_ema_gp, 1.0): when master_ema_gp <= 1.0, threshold = 20 * 1.0 = 20.0
    assert guard.check_round_metrics(1, {"gp_max": 19.9}, master_ema_gp=0.5).action == "accept"
    dec_floor_spike = guard.check_round_metrics(1, {"gp_max": 20.1}, master_ema_gp=0.5)
    assert dec_floor_spike.action == "reject"
    assert dec_floor_spike.reason == "gp_spike"
    assert dec_floor_spike.details["threshold"] == pytest.approx(20.0)

    assert guard.check_round_metrics(1, {"gp_max": 19.9}, master_ema_gp=1e-6).action == "accept"
    assert guard.check_round_metrics(1, {"gp_max": 20.1}, master_ema_gp=1e-6).action == "reject"

    # Disabled when master_ema_gp is None / 0 or max_gp_spike_ratio == 0
    assert guard.check_round_metrics(1, {"gp_max": 1e6}, master_ema_gp=None).action == "accept"
    assert guard.check_round_metrics(1, {"gp_max": 1e6}, master_ema_gp=0.0).action == "accept"
    guard_off = SwarmSubmissionGuard(max_gp_spike_ratio=0.0)
    assert guard_off.check_round_metrics(1, {"gp_max": 1e6}, master_ema_gp=0.5).action == "accept"

    # Optional observe_master_gp internal EMA works when master_ema_gp kwarg omitted
    guard.observe_master_gp(0.25)
    assert guard.check_round_metrics(1, {"gp_max": 19.0}).action == "accept"
    assert guard.check_round_metrics(1, {"gp_max": 21.0}).action == "reject"

    guard_hi = SwarmSubmissionGuard(max_gp_spike_ratio=20.0)
    guard_hi.observe_master_gp(2.5)
    assert guard_hi.check_round_metrics(1, {"gp_max": 49.0}).action == "accept"
    assert guard_hi.check_round_metrics(1, {"gp_max": 51.0}).action == "reject"


def test_round_metrics_gate_small_master_gp_no_false_positive() -> None:
    """Regression: small master_ema_gp (e.g. 0.01 on pretrained ViTs) must not reject healthy GP batches."""
    guard = SwarmSubmissionGuard(max_gp_spike_ratio=20.0)
    assert guard.min_gp_baseline == pytest.approx(1.0)

    # Healthy low-GP variance (gp_max=0.25 or even transient 10.8 with master_ema_gp=0.01) MUST accept.
    assert guard.check_round_metrics(1, {"gp_max": 0.25}, master_ema_gp=0.01).action == "accept"
    assert guard.check_round_metrics(1, {"gp_max": 10.8}, master_ema_gp=0.01).action == "accept"

    # Genuine R1 blowup (gp_max=25.0 > 20.0 * 1.0) MUST still reject as gp_spike.
    dec = guard.check_round_metrics(1, {"gp_max": 25.0}, master_ema_gp=0.01)
    assert dec.action == "reject"
    assert dec.reason == "gp_spike"
    assert dec.details["threshold"] == pytest.approx(20.0)
    assert dec.details["min_gp_baseline"] == pytest.approx(1.0)

    # Custom min_gp_baseline is respected and survives state_dict round-trip.
    custom = SwarmSubmissionGuard(max_gp_spike_ratio=10.0, min_gp_baseline=0.5)
    assert custom.check_round_metrics(1, {"gp_max": 4.9}, master_ema_gp=0.01).action == "accept"
    assert custom.check_round_metrics(1, {"gp_max": 5.1}, master_ema_gp=0.01).action == "reject"
    restored = SwarmSubmissionGuard()
    restored.load_state_dict(custom.state_dict())
    assert restored.min_gp_baseline == pytest.approx(0.5)
    assert restored.check_round_metrics(1, {"gp_max": 5.1}, master_ema_gp=0.01).action == "reject"


def test_round_metrics_gate_gp_mean_and_catastrophic_gp_max_ceiling() -> None:
    """Round-mean GP gates against threshold while single-step gp_max uses a 10x catastrophic ceiling."""
    guard = SwarmSubmissionGuard(max_gp_spike_ratio=20.0)

    # With master_ema_gp=0.11 (heavy-tailed R1 like DINOv3), floor=1.0 => threshold=20.0, catastrophic=200.0.
    # Healthy single-batch tail spike gp_max=25.0 (or up to 200.0) is ACCEPTED when gp_mean is healthy.
    dec_tail_ok = guard.check_round_metrics(
        1,
        {"nan_steps": 0, "gp_mean": 0.45, "gp_max": 25.0},
        master_ema_gp=0.11,
    )
    assert dec_tail_ok.action == "accept"
    assert guard.check_round_metrics(
        1,
        {"nan_steps": 0, "gp_mean": 20.0, "gp_max": 200.0},
        master_ema_gp=0.11,
    ).action == "accept"

    # Sustained elevated round-mean GP (> 20.0) is REJECTED even if gp_max < 200.0.
    dec_mean_spike = guard.check_round_metrics(
        1,
        {"nan_steps": 0, "gp_mean": 20.1, "gp_max": 35.0},
        master_ema_gp=0.11,
    )
    assert dec_mean_spike.action == "reject"
    assert dec_mean_spike.reason == "gp_spike"
    assert dec_mean_spike.details["metric"] == "gp_mean"
    assert dec_mean_spike.details["value"] == pytest.approx(20.1)
    assert dec_mean_spike.details["threshold"] == pytest.approx(20.0)
    assert dec_mean_spike.details["master_ema_gp"] == pytest.approx(0.11)
    assert dec_mean_spike.details["min_gp_baseline"] == pytest.approx(1.0)

    # Catastrophic single-step R1 explosion (e.g. fwAD/NaN-adjacent gp_max=3668 > 10 * 20 = 200) is REJECTED
    # even when gp_mean itself stays below threshold.
    dec_catastrophic = guard.check_round_metrics(
        1,
        {"nan_steps": 0, "gp_mean": 18.0, "gp_max": 3668.0},
        master_ema_gp=0.11,
    )
    assert dec_catastrophic.action == "reject"
    assert dec_catastrophic.reason == "gp_spike"
    assert dec_catastrophic.details["metric"] == "gp_max"
    assert dec_catastrophic.details["value"] == pytest.approx(3668.0)
    assert dec_catastrophic.details["threshold"] == pytest.approx(200.0)
    assert dec_catastrophic.details["base_threshold"] == pytest.approx(20.0)
    assert dec_catastrophic.details["master_ema_gp"] == pytest.approx(0.11)
    assert dec_catastrophic.details["min_gp_baseline"] == pytest.approx(1.0)

    # Threshold scales above min_gp_baseline: master_ema_gp=2.0 => threshold=40.0, catastrophic=400.0.
    assert guard.check_round_metrics(1, {"gp_mean": 39.9, "gp_max": 399.9}, master_ema_gp=2.0).action == "accept"
    dec_hi_mean = guard.check_round_metrics(1, {"gp_mean": 40.1, "gp_max": 50.0}, master_ema_gp=2.0)
    assert dec_hi_mean.action == "reject"
    assert dec_hi_mean.details["metric"] == "gp_mean"
    assert dec_hi_mean.details["threshold"] == pytest.approx(40.0)
    dec_hi_max = guard.check_round_metrics(1, {"gp_mean": 5.0, "gp_max": 400.1}, master_ema_gp=2.0)
    assert dec_hi_max.action == "reject"
    assert dec_hi_max.details["metric"] == "gp_max"
    assert dec_hi_max.details["threshold"] == pytest.approx(400.0)

    # Alternate round-mean / round-max key aliases are supported.
    dec_alias_mean = guard.check_round_metrics(
        1,
        {"gradient_penalty_mean": 21.0, "gradient_penalty_max": 30.0},
        master_ema_gp=0.2,
    )
    assert dec_alias_mean.action == "reject"
    assert dec_alias_mean.details["metric"] == "gradient_penalty_mean"
    assert guard.check_round_metrics(
        1,
        {"grad_penalty_mean": 0.5, "grad_penalty_max": 25.0},
        master_ema_gp=0.2,
    ).action == "accept"
    dec_alias_max = guard.check_round_metrics(
        1,
        {"grad_penalty_mean": 0.5, "grad_penalty_max": 250.0},
        master_ema_gp=0.2,
    )
    assert dec_alias_max.action == "reject"
    assert dec_alias_max.details["metric"] == "grad_penalty_max"
    assert dec_alias_max.details["threshold"] == pytest.approx(200.0)

    # Non-finite gp_mean is caught before threshold checks.
    dec_nan_mean = guard.check_round_metrics(1, {"gp_mean": float("nan"), "gp_max": 1.0}, master_ema_gp=0.5)
    assert dec_nan_mean.action == "reject"
    assert dec_nan_mean.reason == "non_finite_metric:gp_mean"

    # Legacy callers without a round-mean key keep exact gp_val > threshold behavior.
    for legacy_key in ("gp_max", "gradient_penalty", "gp"):
        dec_legacy = guard.check_round_metrics(1, {legacy_key: 25.0}, master_ema_gp=0.11)
        assert dec_legacy.action == "reject"
        assert dec_legacy.reason == "gp_spike"
        assert dec_legacy.details["metric"] == legacy_key
        assert dec_legacy.details["value"] == pytest.approx(25.0)
        assert dec_legacy.details["threshold"] == pytest.approx(20.0)
        assert dec_legacy.details["master_ema_gp"] == pytest.approx(0.11)
        assert dec_legacy.details["min_gp_baseline"] == pytest.approx(1.0)


# ==============================================================================
# 2. Stage 2: Per-component step-normalized rolling MAD outlier guard
# ==============================================================================


def test_mad_guard_warmup_then_accept_soft_clip_and_reject() -> None:
    guard = SwarmSubmissionGuard(
        outlier_mad_sigma=5.0,
        outlier_soft_sigma=3.5,
        window_size=32,
        min_samples=8,
        min_sigma=0.25,
    )

    # During warmup (< 8 accepted samples and no master baseline), even huge norms pass with reason="warmup".
    warm = guard.check_delta_norms(1, {"generator": 100.0, "critic": 100.0, "prior": 100.0}, local_steps=10)
    assert warm.action == "accept"
    assert warm.reason == "warmup"
    assert warm.clip_scale == 1.0

    # Commit 8 normal accepted syncs with step-normalized r_c = 1.0 (at L=100 => ||Delta_c|| = 10.0).
    for _ in range(8):
        guard.record_accepted({"generator": 10.0, "critic": 10.0, "prior": 10.0}, local_steps=100)

    # Constant baseline => median = log(1.0) = 0.0, MAD = 0.0 => sigma = max(0, 0.25) = 0.25.
    # Soft threshold = exp(0 + 3.5 * 0.25) = exp(0.875) ~= 2.3989.
    # Hard threshold = exp(0 + 5.0 * 0.25) = exp(1.25) ~= 3.4903.
    soft_thresh = math.exp(3.5 * 0.25)
    hard_thresh = math.exp(5.0 * 0.25)

    # Heterogeneous slow worker with L=25 and ||Delta_c|| = 5.0 => r_c = 5 / sqrt(25) = 1.0 => ACCEPTED!
    dec_slow_ok = guard.check_delta_norms(2, {"generator": 5.0, "critic": 5.0, "prior": 5.0}, local_steps=25)
    assert dec_slow_ok.action == "accept"
    assert dec_slow_ok.clip_scale == 1.0

    # Soft-clip band: r_gen = 2.8 (between 2.40 and 3.49) at L=25 => ||Delta_gen|| = 2.8 * 5 = 14.0
    dec_clip = guard.check_delta_norms(2, {"generator": 14.0, "critic": 5.0, "prior": 5.0}, local_steps=25)
    assert dec_clip.action == "clip"
    assert dec_clip.accepted and not dec_clip.rejected
    assert dec_clip.component == "generator"
    assert dec_clip.clip_scale == pytest.approx(soft_thresh / 2.8, rel=1e-5)
    # Scaling r by clip_scale lands exactly on soft_thresh!
    assert 2.8 * dec_clip.clip_scale == pytest.approx(soft_thresh, rel=1e-5)

    # Hard-reject band: r_critic = 5.0 (> 3.49) at L=16 => ||Delta_critic|| = 20.0
    dec_rej = guard.check_delta_norms(3, {"generator": 4.0, "critic": 20.0, "prior": 4.0}, local_steps=16)
    assert dec_rej.action == "reject"
    assert dec_rej.rejected
    assert dec_rej.reason == "delta_norm_outlier:critic"
    assert dec_rej.component == "critic"
    assert dec_rej.z_score > 5.0
    assert dec_rej.clip_scale == 0.0

    # Check snapshot reflects calibrated thresholds.
    snap = guard.snapshot()
    assert snap["accepted_samples"] == 8
    assert snap["median_norm"] == pytest.approx(math.sqrt(3.0), rel=1e-5)
    assert snap["mad_sigma"] == pytest.approx(0.25, rel=1e-5)
    assert snap["soft_threshold"] == pytest.approx(math.sqrt(3.0) * soft_thresh, rel=1e-5)
    assert snap["reject_threshold"] == pytest.approx(math.sqrt(3.0) * hard_thresh, rel=1e-5)


def test_mad_guard_master_baseline_bootstraps_during_warmup() -> None:
    guard = SwarmSubmissionGuard(min_samples=8, outlier_mad_sigma=5.0, outlier_soft_sigma=3.5)

    # Master observes its own local movement during warmup (only 2 observations, < min_samples=8).
    guard.observe_master_baseline({"generator": 2.0, "critic": 2.0, "prior": 0.5}, steps=4)
    guard.observe_master_baseline({"generator": 2.1, "critic": 1.9, "prior": 0.52}, steps=4)

    # Normal worker at L=16 (sqrt(16)=4, 2x sqrt(4)) -> ||Delta|| ~= 4.0 => r ~= 1.0 => accepted!
    ok = guard.check_delta_norms(1, {"generator": 4.0, "critic": 4.0, "prior": 1.0}, local_steps=16)
    assert ok.action == "accept"
    assert ok.reason == "ok"

    # Prior explodes 20x on the very first worker sync while G & D are normal -> caught IMMEDIATELY!
    bad_prior = guard.check_delta_norms(2, {"generator": 4.0, "critic": 4.0, "prior": 20.0}, local_steps=16)
    assert bad_prior.action == "reject"
    assert bad_prior.reason == "delta_norm_outlier:prior"


def test_mad_guard_per_component_catches_single_component_explosion_and_handles_zero_norm() -> None:
    guard = SwarmSubmissionGuard(min_samples=4)
    for _ in range(4):
        guard.record_accepted({"generator": 10.0, "critic": 10.0, "prior": 0.1}, local_steps=1)

    # Prior spikes 10x (0.1 -> 1.0) while global norm barely changes (14.14 -> 14.18).
    dec = guard.check_delta_norms(1, {"generator": 10.0, "critic": 10.0, "prior": 1.0}, local_steps=1)
    assert dec.action == "reject"
    assert dec.reason == "delta_norm_outlier:prior"

    # Zero-norm component (e.g. untouched prior rows in one round) must NEVER trigger upper-tail reject/clip.
    dec_zero = guard.check_delta_norms(1, {"generator": 10.0, "critic": 10.0, "prior": 0.0}, local_steps=1)
    assert dec_zero.action == "accept"

    # Non-finite or negative norm must always be rejected.
    dec_neg = guard.check_delta_norms(1, {"generator": -1.0}, local_steps=1)
    assert dec_neg.action == "reject"
    dec_nan = guard.check_delta_norms(1, {"generator": float("nan")}, local_steps=1)
    assert dec_nan.action == "reject"


def test_mad_guard_rolling_window_eviction_adapts() -> None:
    guard = SwarmSubmissionGuard(window_size=8, min_samples=4, outlier_mad_sigma=5.0)
    for _ in range(8):
        guard.record_accepted({"generator": 1.0}, local_steps=1)
    # 10.0 is initially an outlier (z ~= log(10)/0.25 ~= 9.2)
    assert guard.check_delta_norms(1, {"generator": 10.0}, local_steps=1).action == "reject"

    # Gradually shift accepted norms upward to 10.0 across 8 window slots.
    for _ in range(8):
        guard.record_accepted({"generator": 10.0}, local_steps=1)
    assert guard.check_delta_norms(1, {"generator": 10.0}, local_steps=1).action == "accept"


# ==============================================================================
# 3. Stage 3: Strike counter, probation, and auto-quarantine
# ==============================================================================


def test_strike_counter_probation_and_consecutive_quarantine() -> None:
    guard = SwarmSubmissionGuard(worker_strike_limit=3)
    assert not guard.is_quarantined(7)
    assert guard.trust_weight(7) == 1.0

    # 1st rejection -> probation_remaining = 2, trust_weight = 0.5, not yet quarantined.
    s1 = guard.record_rejection(7, "gp_spike")
    assert isinstance(s1, StrikeResult)
    assert s1.consecutive_rejections == 1
    assert s1.total_rejections == 1
    assert s1.probation_remaining == 2
    assert not s1.quarantined
    assert not s1.newly_quarantined
    assert guard.trust_weight(7) == pytest.approx(0.5)

    # Next 2 accepted rounds decay probation: 2 -> 1 -> 0, restoring trust_weight to 1.0.
    guard.record_acceptance(7)
    assert guard.trust_weight(7) == pytest.approx(0.5)
    guard.record_acceptance(7)
    assert guard.trust_weight(7) == pytest.approx(1.0)
    assert guard.worker_state(7)["consecutive_rejections"] == 0

    # Now 3 consecutive rejections trigger auto-quarantine.
    assert not guard.record_rejection(7, "outlier_1").quarantined
    assert not guard.record_rejection(7, "outlier_2").quarantined
    s3 = guard.record_rejection(7, "outlier_3")
    assert s3.quarantined and s3.newly_quarantined
    assert s3.quarantine_reason is not None and "consecutive_rejections" in s3.quarantine_reason
    assert guard.is_quarantined(7)
    assert guard.trust_weight(7) == 0.0
    assert 7 in guard.snapshot()["quarantined_workers"]

    # Quarantined worker is rejected immediately by both gates.
    assert guard.check_round_metrics(7, {"d_loss": 0.5}).reason == "worker_quarantined"
    assert guard.check_delta_norms(7, {"generator": 0.1}, local_steps=1).reason == "worker_quarantined"


def test_rejection_rate_quarantines_flapping_worker() -> None:
    # worker_strike_limit = 3 => min rate window = max(6, 3 * 2) = 6 submissions.
    guard = SwarmSubmissionGuard(worker_strike_limit=3)

    # Flapping pattern that NEVER hits 3 consecutive rejections: R, A, R, R, A, R => 4/6 = 66.7% > 50%
    assert not guard.record_rejection(9, "bad").quarantined
    guard.record_acceptance(9)
    assert not guard.record_rejection(9, "bad").quarantined
    assert not guard.record_rejection(9, "bad").quarantined
    guard.record_acceptance(9)
    res = guard.record_rejection(9, "bad")
    assert res.consecutive_rejections == 1
    assert res.total_rejections == 4
    assert res.total_accepted == 2
    assert res.quarantined and res.newly_quarantined
    assert res.quarantine_reason is not None and "rejection_rate" in res.quarantine_reason


def test_zero_strike_limit_disables_quarantine() -> None:
    guard = SwarmSubmissionGuard(worker_strike_limit=0)
    for _ in range(10):
        res = guard.record_rejection(5, "bad")
        assert not res.quarantined
    assert not guard.is_quarantined(5)
    assert guard.trust_weight(5) == pytest.approx(0.5)


# ==============================================================================
# 4. Stage 4: Duck-typed config, snapshot JSON, and portable state_dict round-trip
# ==============================================================================


def test_guard_duck_typed_config_and_portable_state_dict(tmp_path) -> None:
    cfg = SimpleNamespace(
        outlier_mad_sigma=4.5,
        outlier_soft_sigma=3.0,
        max_gp_spike_ratio=15.0,
        worker_strike_limit=2,
    )
    g1 = SwarmSubmissionGuard(config=cfg)
    assert g1.outlier_mad_sigma == 4.5
    assert g1.outlier_soft_sigma == 3.0
    assert g1.max_gp_spike_ratio == 15.0
    assert g1.worker_strike_limit == 2

    g1.observe_master_gp(0.4)
    g1.observe_master_baseline({"generator": 1.0, "critic": 2.0, "prior": 0.5}, steps=4)
    for i in range(6):
        g1.record_accepted({"generator": 2.0 + 0.05 * i, "critic": 4.0, "prior": 1.0}, local_steps=16, worker_id=1)
    g1.record_rejection(2, "gp_spike")
    g1.record_rejection(2, "gp_spike")
    assert g1.is_quarantined(2)

    snap = g1.snapshot()
    # Snapshot must be strictly JSON-serializable.
    json.dumps(snap, allow_nan=False)
    assert snap["accepted_samples"] == 6
    assert snap["quarantined_workers"] == [2]

    # Round-trip via JSON AND torch.save/torch.load(weights_only=True).
    sd = g1.state_dict()
    sd_json = json.loads(json.dumps(sd, allow_nan=False))

    ckpt = tmp_path / "guard_state.pt"
    torch.save(sd, ckpt)
    sd_torch = torch.load(ckpt, map_location="cpu", weights_only=True)

    for restored_sd in (sd_json, sd_torch):
        g2 = SwarmSubmissionGuard()
        g2.load_state_dict(restored_sd)
        assert g2.snapshot() == g1.snapshot()
        assert g2.is_quarantined(2)
        assert not g2.is_quarantined(1)
        assert g2.check_delta_norms(1, {"generator": 2.0, "critic": 4.0, "prior": 1.0}, 16).action == "accept"
        assert g2.check_delta_norms(1, {"generator": 50.0, "critic": 4.0, "prior": 1.0}, 16).action == "reject"
