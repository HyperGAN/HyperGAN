"""Tests for corroborated health alerts, pause/parallel eval modes, and live eval progress."""
from __future__ import annotations

import json
import time

import pytest

from hypergan.config import load_config, resolve_config
from hypergan.interval_evaluation import IntervalEvaluations
from hypergan.metrics import (
    evaluation_warnings,
    resolve_evaluation_execution_mode,
    training_gpu_devices,
)
from hypergan.run_state import atomic_json
from hypergan.summary import (
    compute_health_alerts,
    filter_health_alerts,
    is_discriminator_overpowering,
    read_summary_json,
    write_summary_json,
)


class _SlowDeterministicMetric:
    """Test snapshot metric that sleeps briefly per batch so progress/pause can be observed."""

    def __init__(self, delay: float = 0.05):
        self.delay = delay

    def describe(self):
        return {
            "kind": "scalar",
            "label": "Slow check",
            "unit": "score",
            "direction": "minimize",
            "description": "Test metric for pause/parallel execution mode verification.",
        }

    def evaluate(self, *, batches, context):
        total = 0.0
        n = 0
        for batch in batches:
            time.sleep(self.delay)
            total += float(batch["generated"].mean().item())
            n += 1
        return total / max(1, n)


# ---------------------------------------------------------------------------
# Item 2: Health alert corroboration, rolling window, and legacy filtering
# ---------------------------------------------------------------------------


def test_healthy_smooth_critic_high_ranking_accuracy_does_not_alert(tmp_path):
    """Smooth regularized critics (ParticleGAN/HNDL) routinely reach >0.98 ranking accuracy while healthy."""
    run_dir = tmp_path / "healthy_run"
    run_dir.mkdir()
    manifest = {"run_id": "run-healthy", "status": "running", "steps": 5510, "config": {"training": {"steps": 200000}}}
    atomic_json(run_dir / "manifest.json", manifest)

    # Mirrors live cifar10-tiny-transformer-resnet18-v17 where FID dropped 57.8 -> 46.4.
    for step in (5470, 5480, 5490, 5500, 5510):
        manifest["steps"] = step
        write_summary_json(
            run_dir,
            manifest,
            metrics={
                "critic/accuracy": 0.992,
                "critic/margin": 0.41,
                "loss/d_adversarial": 0.89,
                "grad_norm/critic": 3.0,
                "grad_norm/generator": 1.65,
                "diversity/ratio": 1.00,
            },
        )
    summary = read_summary_json(run_dir)
    assert summary["health_alerts"] == []


def test_saturated_critic_triggers_corroborated_overpowering_alert(tmp_path):
    """High ranking accuracy corroborated by saturated logits / tiny d_adv triggers a diagnostic alert."""
    run_dir = tmp_path / "saturated_run"
    run_dir.mkdir()
    manifest = {"run_id": "run-sat", "status": "running", "steps": 11280, "config": {"training": {"steps": 200000}}}
    atomic_json(run_dir / "manifest.json", manifest)

    write_summary_json(
        run_dir,
        manifest,
        metrics={
            "critic/accuracy": 1.0,
            "critic/margin": 9.92,
            "loss/d_adversarial": 0.09,
            "grad_norm/critic": 18.8,
            "grad_norm/generator": 5.48,
            "diversity/ratio": 0.71,
        },
    )
    summary = read_summary_json(run_dir)
    assert len(summary["health_alerts"]) == 1
    alert = summary["health_alerts"][0]
    assert "Discriminator overpowering generator" in alert
    assert "margin=9.92" in alert
    assert "loss/d_adversarial=0.090" in alert


def test_single_batch_spike_does_not_flap_alerts_with_rolling_window(tmp_path):
    """One noisy batch spike surrounded by healthy steps is smoothed out by health_window."""
    run_dir = tmp_path / "noisy_run"
    run_dir.mkdir()
    manifest = {"run_id": "run-noisy", "status": "running", "steps": 100, "config": {"training": {"steps": 1000}}}
    atomic_json(run_dir / "manifest.json", manifest)

    for step in (60, 70, 80, 90):
        manifest["steps"] = step
        write_summary_json(
            run_dir,
            manifest,
            metrics={
                "critic/accuracy": 0.90,
                "critic/margin": 0.5,
                "loss/d_adversarial": 0.9,
                "grad_norm/generator": 2.0,
                "diversity/ratio": 0.95,
            },
        )
    # One anomalous spike
    manifest["steps"] = 100
    write_summary_json(
        run_dir,
        manifest,
        metrics={
            "critic/accuracy": 1.0,
            "critic/margin": 6.0,
            "loss/d_adversarial": 0.05,
            "grad_norm/generator": 1e-6,
            "diversity/ratio": 0.1,
        },
    )
    summary = read_summary_json(run_dir)
    assert summary["health_alerts"] == []


def test_write_summary_without_fresh_metrics_does_not_double_advance_trends(tmp_path):
    """Checkpoint/eval summary writes with metrics=None must not re-apply EMA or duplicate window samples."""
    run_dir = tmp_path / "no_double_ema"
    run_dir.mkdir()
    manifest = {"run_id": "run-ema", "status": "running", "steps": 50, "config": {"training": {"steps": 1000}}}
    atomic_json(run_dir / "manifest.json", manifest)

    write_summary_json(run_dir, manifest, metrics={"critic/margin": 1.0, "critic/accuracy": 0.8})
    write_summary_json(run_dir, manifest, metrics={"critic/margin": 2.0, "critic/accuracy": 0.9})
    before = read_summary_json(run_dir)

    # Simulate checkpoint / eval summary refresh without fresh training metrics
    write_summary_json(run_dir, manifest, metrics=None)
    write_summary_json(run_dir, manifest, metrics=None)
    after = read_summary_json(run_dir)

    assert after["telemetry_trends"] == before["telemetry_trends"]
    assert after["health_window"] == before["health_window"]


def test_filter_health_alerts_cleans_legacy_false_positives_and_preserves_true_positives():
    legacy = ["Discriminator overpowering generator (critic/accuracy > 0.98)"]
    healthy_summary = {
        "telemetry_trends": {
            "critic/accuracy": 0.99,
            "critic/margin": 0.42,
            "loss/d_adversarial": 0.89,
            "grad_norm/generator": 1.65,
            "diversity/ratio": 1.0,
        }
    }
    assert filter_health_alerts(legacy, summary=healthy_summary) == []

    saturated_summary = {
        "telemetry_trends": {
            "critic/accuracy": 1.0,
            "critic/margin": 11.2,
            "loss/d_adversarial": 0.02,
            "grad_norm/generator": 4.0,
            "diversity/ratio": 0.85,
        }
    }
    kept = filter_health_alerts(legacy, summary=saturated_summary)
    assert len(kept) == 1
    assert "margin=11.20" in kept[0]

    # Legacy static interval-eval device warning is always removed from health alerts
    assert filter_health_alerts([
        "Interval evaluation of fid50k_train uses evaluation device cuda:1, which may be the training device cuda:1: the evaluator then shares that GPU with training and slows it down."
    ]) == []

    # Synthetic summary without corroborator metrics keeps explicit alert intact
    assert filter_health_alerts(legacy, summary={"latest": {"loss/g_total": 1.0}}) == legacy

    over, _ = is_discriminator_overpowering({"critic/accuracy": 0.995, "critic/margin": 0.35})
    assert over is False
    assert compute_health_alerts({"critic/accuracy": 0.02, "critic/margin": 0.0}, step=50) == [
        "Critic collapsed (critic/accuracy < 0.05)"
    ]


# ---------------------------------------------------------------------------
# Item 3: Multi-GPU / Multi-host execution mode resolution & validation
# ---------------------------------------------------------------------------


def _eval_config(*, train_device="cuda:1", eval_device="cuda:1", execution_mode=None, run_devices=None):
    custom_spec = {
        "factory": "hypergan.metric_examples:BatchMeanDistance",
        "mode": "snapshot",
        "trigger": "interval",
        "every_steps": 100,
        "inputs": {"generated": "evaluation.generated", "reference": "evaluation.reference"},
        "evaluation": {
            "data": {"factory": "gaussian_grid", "args": {"side": 2, "noise": 0.01}},
            "sample_count": 8,
            "batch_size": 4,
            "seed": 7,
            "device": eval_device,
        },
    }
    if execution_mode is not None:
        custom_spec["execution_mode"] = execution_mode
    raw = {
        "training": {"device": train_device, "steps": 200},
        "metrics": {"custom": {"fid50k_train": custom_spec}},
    }
    if run_devices is not None:
        raw["run"] = {"devices": run_devices}
    return resolve_config(raw)


def test_execution_mode_resolution_single_gpu_multi_gpu_and_ddp():
    # Single GPU overlap: auto -> pause, zero contention warnings
    cfg_same = _eval_config(train_device="cuda:1", eval_device="cuda:1")
    res = resolve_evaluation_execution_mode(cfg_same["metrics"]["custom"]["fid50k_train"], cfg_same)
    assert res["mode"] == "pause"
    assert res["configured"] == "auto"
    assert res["shared_gpu"] is True
    assert not evaluation_warnings(cfg_same)

    # Multi-GPU separate eval device: auto -> parallel, zero warnings
    cfg_sep = _eval_config(train_device="cuda:0", eval_device="cuda:1")
    res_sep = resolve_evaluation_execution_mode(cfg_sep["metrics"]["custom"]["fid50k_train"], cfg_sep)
    assert res_sep["mode"] == "parallel"
    assert res_sep["shared_gpu"] is False
    assert not evaluation_warnings(cfg_sep)

    # Multi-GPU replicated DDP checks ALL local training GPUs (not just cuda:0!)
    cfg_ddp = _eval_config(train_device="cuda:0", eval_device="cuda:1")
    ddp_manifest = {"execution": {"name": "cuda-replicated-nccl", "ranks_per_node": 2, "nodes": 2}}
    assert set(training_gpu_devices(cfg_ddp, ddp_manifest)) >= {"cuda:0", "cuda:1"}
    res_ddp_overlap = resolve_evaluation_execution_mode(
        cfg_ddp["metrics"]["custom"]["fid50k_train"], cfg_ddp, ddp_manifest
    )
    assert res_ddp_overlap["shared_gpu"] is True
    assert res_ddp_overlap["mode"] == "pause"

    # Dedicated spare GPU on a 2-rank DDP node (cuda:2) runs parallel cleanly
    cfg_ddp_spare = _eval_config(train_device="cuda:0", eval_device="cuda:2")
    res_ddp_spare = resolve_evaluation_execution_mode(
        cfg_ddp_spare["metrics"]["custom"]["fid50k_train"], cfg_ddp_spare, ddp_manifest
    )
    assert res_ddp_spare["shared_gpu"] is False
    assert res_ddp_spare["mode"] == "parallel"

    # Explicit run.devices = "0,1" also detected even before manifest.execution exists
    cfg_run_devs = _eval_config(train_device="cuda:0", eval_device="cuda:1", run_devices="0,1")
    res_run_devs = resolve_evaluation_execution_mode(
        cfg_run_devs["metrics"]["custom"]["fid50k_train"], cfg_run_devs
    )
    assert res_run_devs["shared_gpu"] is True
    assert res_run_devs["mode"] == "pause"

    # Explicit parallel on shared GPU resolves to parallel and emits calm advisory note
    cfg_par = _eval_config(train_device="cuda:1", eval_device="cuda:1", execution_mode="parallel")
    res_par = resolve_evaluation_execution_mode(cfg_par["metrics"]["custom"]["fid50k_train"], cfg_par)
    assert res_par["mode"] == "parallel"
    assert res_par["shared_gpu"] is True
    warns = evaluation_warnings(cfg_par)
    assert len(warns) == 1 and "Parallel interval evaluation" in warns[0]


def test_model_file_lowers_execution_mode_and_alias():
    base = load_config("gaussian-grid")
    model_raw = {
        "format": "hypergan-model/1",
        "name": "eval-mode-test",
        "data": {"builtin": "gaussian_grid", "args": {"side": 2, "noise": 0.01}},
        "prior": {"kind": "particles", "num_particles": 64, "z_dim": 4},
        "networks": {
            "generator": {"role": "generator", "module": "mlp", "args": {"in_features": 4, "out_features": 2, "hidden": 8, "layers": 2}, "inputs": {"x": "latent"}},
            "discriminator": {"role": "critic", "module": "mlp", "args": {"in_features": 2, "out_features": 1, "hidden": 8, "layers": 2}, "inputs": {"x": "candidate"}},
        },
        "losses": [{"type": "adversarial", "critic": "discriminator", "weight": 1.0, "penalty": 1.0}],
        "train": {"steps": 10, "batch_size": 4, "device": "cpu"},
        "evaluations": {
            "dist_pause": {
                "factory": "hypergan.metric_examples:BatchMeanDistance",
                "every": 5,
                "device": "cpu",
                "samples": 8,
                "batch_size": 4,
                "seed": 1,
                "execution": "pause",
                "data": "train",
            },
            "dist_parallel": {
                "factory": "hypergan.metric_examples:BatchMeanDistance",
                "every": 5,
                "device": "cpu",
                "samples": 8,
                "batch_size": 4,
                "seed": 1,
                "execution_mode": "parallel",
                "data": "train",
            },
        },
    }
    resolved = load_config(model_raw)
    assert resolved["metrics"]["custom"]["dist_pause"]["execution_mode"] == "pause"
    assert resolved["metrics"]["custom"]["dist_parallel"]["execution_mode"] == "parallel"

    # Invalid execution_mode rejected
    bad = dict(model_raw)
    bad["evaluations"] = {"bad_eval": {**model_raw["evaluations"]["dist_pause"], "execution": "bogus"}}
    with pytest.raises(ValueError, match="execution_mode must be auto, pause or parallel"):
        load_config(bad)


def test_pause_mode_training_waits_for_evaluation_and_records_progress(tmp_path):
    """In execution_mode='pause', training pauses at the eval step until completion, with zero skipped evals."""
    import hypergan as hg

    raw = {
        "training": {"device": "cpu", "steps": 6, "batch_size": 8, "seed": 42},
        "metrics": {
            "every_steps": 1,
            "custom": {
                "slow_pause": {
                    "factory": f"{__name__}:_SlowDeterministicMetric",
                    "args": {"delay": 0.04},
                    "mode": "snapshot",
                    "trigger": "interval",
                    "every_steps": 2,
                    "execution_mode": "pause",
                    "inputs": {"generated": "evaluation.generated", "reference": "evaluation.reference"},
                    "evaluation": {
                        "data": {"factory": "gaussian_grid", "args": {"side": 2, "noise": 0.01}},
                        "sample_count": 12,
                        "batch_size": 4,
                        "seed": 11,
                        "device": "cpu",
                    },
                }
            },
        },
    }
    run_dir = tmp_path / "pause_run"
    result = hg.train(
        raw,
        run_dir,
        steps=6,
        checkpoint_every=6,
    )
    sched = result.manifest["evaluation_schedule"]["slow_pause"]
    assert sched["status"] == "complete"
    assert sched["execution_mode"] == "pause"
    assert sched["training_paused"] is False
    assert sched["skipped_busy"] == 0
    assert sched["source_step"] == 6

    # Prove strict pause ordering from the durable run event log:
    # evaluation_complete at step 2 MUST occur before train step 3!
    observed_order = [
        (ev["event"], ev["step"])
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
        for ev in [json.loads(line)]
        if ev.get("event") in ("train", "evaluation_scheduled", "evaluation_complete")
    ]
    idx_sched_2 = observed_order.index(("evaluation_scheduled", 2))
    idx_comp_2 = observed_order.index(("evaluation_complete", 2))
    idx_train_3 = observed_order.index(("train", 3))
    assert idx_sched_2 < idx_comp_2 < idx_train_3

    # Verify completed evaluation event carries execution_mode & hostname and progress.json was cleaned up
    eval_dirs = [p for p in (run_dir / "metrics" / "evaluations").iterdir() if p.is_dir()]
    assert len(eval_dirs) == 3
    for edir in eval_dirs:
        assert not (edir / "progress.json").exists()
        ev = json.loads((edir / "events.jsonl").read_text(encoding="utf-8").strip())
        assert ev["execution_mode"] == "pause"
        assert ev["training_paused"] is True
        assert isinstance(ev["hostname"], str) and ev["hostname"]


def test_progress_writer_reports_phases_and_eta(tmp_path):
    """_ProgressWriter writes atomic progress JSON with phase, samples, and ETA."""
    from hypergan.metric_evaluation_worker import _ProgressWriter

    prog_path = tmp_path / "progress.json"
    writer = _ProgressWriter(prog_path, sample_count=100, device="cuda:1", hostname="node-a")
    writer.write("initializing", 0, force=True)
    d0 = json.loads(prog_path.read_text(encoding="utf-8"))
    assert d0["phase"] == "initializing"
    assert d0["device"] == "cuda:1"
    assert d0["hostname"] == "node-a"
    assert d0["progress"] == 0.0

    writer.mark_eval_start()
    time.sleep(0.02)
    writer.write("evaluating", 40, force=True)
    d1 = json.loads(prog_path.read_text(encoding="utf-8"))
    assert d1["phase"] == "evaluating"
    assert d1["samples_done"] == 40
    assert d1["sample_count"] == 100
    assert d1["progress"] == 0.4
    assert d1["samples_per_second"] > 0
    assert d1["eta_seconds"] > 0

    writer.write("finalizing", 100, force=True)
    d2 = json.loads(prog_path.read_text(encoding="utf-8"))
    assert d2["phase"] == "finalizing"
    assert d2["progress"] == 1.0
    assert d2["eta_seconds"] == 0.0


def test_wait_while_paused_cancels_promptly_on_stop_request(tmp_path):
    """A pause-mode evaluation cancels immediately when stop_requested fires during the wait loop."""
    from types import SimpleNamespace
    from hypergan.cpu_worker_service import CPUServiceCancelled

    cfg = _eval_config(train_device="cuda:0", eval_device="cuda:0", execution_mode="pause")
    manifest = {"run_id": "run-stop", "attempt_id": "att-1", "attempt_index": 1, "steps": 100}
    events = []
    scheduler = IntervalEvaluations(
        cfg,
        tmp_path,
        manifest,
        SimpleNamespace(evaluation_snapshot=lambda *args: {}),
        lambda event, **values: events.append((event, values)),
    )
    scheduler.start()

    class _HangingWorker:
        def __init__(self):
            self.future = None
            self.source = None
            self.aborted = False

        @property
        def busy(self):
            return self.future is not None

        def submit(self, root, selected, metric_id, identity, snapshot):
            self.source = dict(identity, metric_id=metric_id)
            self.future = SimpleNamespace(done=lambda: False)

        def poll(self):
            return None

        def abort(self, *, preserve_outcome=False):
            self.aborted = True
            self.future = None
            raise CPUServiceCancelled("cancelled by stop")

    worker = _HangingWorker()
    scheduler.worker = worker
    scheduler.schedule()
    assert scheduler.training_paused is True
    assert manifest["evaluation_schedule"]["fid50k_train"]["training_paused"] is True

    ticks = []
    scheduler.wait_while_paused(
        stop_requested=lambda: len(ticks) >= 2,
        on_tick=lambda **kw: ticks.append(kw),
    )
    assert worker.aborted is True
    assert scheduler.training_paused is False
    assert manifest["evaluation_schedule"]["fid50k_train"]["status"] == "cancelled"
    assert manifest["evaluation_schedule"]["fid50k_train"]["training_paused"] is False
    assert any(ev == "evaluation_cancelled" for ev, _ in events)

