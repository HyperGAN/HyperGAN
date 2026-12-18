import asyncio
import json
from pathlib import Path
import time

import pytest
from starlette.testclient import TestClient

from hypergan import inspection
from hypergan.config import load_config
from hypergan.metrics import FEDERATED_METRICS, digest, metric_catalog, validate_update_scalars
from hypergan.run_controller import CompletedUpdate, ExecutionInfo, run_train
from hypergan.run_state import atomic_json
from hypergan.summary import read_summary_json, write_summary_json
from hypergan.web_server import (
    RUN_ROUTES,
    _render_run_row,
    create_app,
    openapi_schema,
    read_run_summary,
)
from hypergan.web_service import (
    _COALESCABLE_CONTROLS,
    ObservationService,
    _ControlSubscriber,
    compute_throughput_and_eta,
    extract_topology_and_batch,
)
from hypergan.web_session import LocalSession


def _write_minimal_catalog(run_dir: Path, *, federated: bool = False) -> str:
    metrics = {
        "loss/g_total": {"kind": "scalar", "source": "g_loss", "label": "Generator loss", "unit": "loss"},
        "loss/d_total": {"kind": "scalar", "source": "d_loss", "label": "Discriminator loss", "unit": "loss"},
    }
    if federated:
        for name, (label, unit) in FEDERATED_METRICS.items():
            metrics[name] = {"kind": "scalar", "source": name, "label": label, "unit": unit}
    for key, definition in metrics.items():
        definition["definition_hash"] = digest(definition)
    catalog = {"schema_version": 1, "metrics": metrics}
    revision = digest(catalog)
    atomic_json(run_dir / "metrics" / f"catalog-{revision}.json", catalog)
    return revision


def _sample_federated_summary(**overrides) -> dict:
    base = {
        "role": "master",
        "phase": "active",
        "merge_rule": "diloco",
        "stop_on": "effective_steps",
        "master_version": 12,
        "master_step": 1500,
        "merged_worker_steps": 2700,
        "effective_steps": 4200,
        "syncs": 27,
        "rejected": 2,
        "active_workers": 2,
        "stale_workers": 0,
        "dropped_workers": 1,
        "quarantined_workers": 0,
        "total_workers": 3,
        "master_gpu_count": 2,
        "active_swarm_gpus": 3,
        "active_islands": 2,
        "gpu_inventory": {"NVIDIA RTX A6000": 2, "NVIDIA RTX 4090": 1},
        "master_steps_per_second": 1.5,
        "effective_steps_per_second": 4.0,
        "speedup_ratio": 2.67,
        "last_staleness": 1,
        "last_delta_norm": 0.84,
        "mean_worker_rtt_ms": 21.5,
        "bytes_in": 48 * 1024 * 1024,
        "bytes_out": 64 * 1024 * 1024,
        "trainable_bytes": 12 * 1024 * 1024,
        "excluded_frozen_bytes": 80 * 1024 * 1024,
        "coordinator_epoch": "epoch-1",
        "uri": "hgfed://127.0.0.1:49100",
        "tls_pin": None,
    }
    base.update(overrides)
    return base


def _sample_v2_federated_doc(now: float | None = None, **overrides) -> dict:
    ts = time.time() if now is None else now
    summary = _sample_federated_summary()
    doc = {
        "schema_version": 2,
        "role": "master",
        "phase": "active",
        "uri": summary["uri"],
        "coordinator_epoch": summary["coordinator_epoch"],
        "merge_rule": summary["merge_rule"],
        "stop_on": summary["stop_on"],
        "updated_at": ts,
        "trainable_bytes": summary["trainable_bytes"],
        "excluded_frozen_bytes": summary["excluded_frozen_bytes"],
        "summary": summary,
        "master": {
            "hostname": "master-dgx",
            "gpu_name": "NVIDIA RTX A6000",
            "gpu_count": 2,
            "steps_per_second": 1.5,
            "batch_size": 256,
            "precision": "bf16",
            "step": 1500,
        },
        "workers": [
            {
                "worker_id": "w-rtx4090-1",
                "session_id": "sess-01",
                "label": "rig-4090",
                "hostname": "workstation-1",
                "remote_addr": "10.0.0.12:51234",
                "gpu_name": "NVIDIA RTX 4090",
                "gpu_count": 1,
                "batch_size": 128,
                "precision": "bf16",
                "state": "training",
                "local_steps_per_second": 2.5,
                "round_progress_steps": 62,
                "round_target_steps": 100,
                "last_seen_at": ts - 4.0,
                "lease_seconds": 30.0,
                "rtt_ms_ema": 18.2,
                "last_staleness": 1,
                "mean_staleness": 1.15,
                "last_delta_norm": 0.84,
                "syncs_accepted": 27,
                "syncs_rejected": 1,
                "consecutive_rejections": 0,
                "total_local_steps": 2700,
                "bytes_in": 48 * 1024 * 1024,
                "bytes_out": 64 * 1024 * 1024,
                "joined_at": ts - 600.0,
                "disconnected_at": None,
                "disconnect_reason": None,
            },
            {
                "worker_id": "w-stale-2",
                "session_id": "sess-02",
                "label": "colab-l4",
                "hostname": "colab-host",
                "remote_addr": "10.0.0.44:59011",
                "gpu_name": "NVIDIA L4",
                "gpu_count": 1,
                "batch_size": 64,
                "precision": "fp16",
                "state": "dropped",
                "local_steps_per_second": 0.9,
                "round_progress_steps": 12,
                "round_target_steps": 100,
                "last_seen_at": ts - 95.0,
                "lease_seconds": 30.0,
                "rtt_ms_ema": 44.5,
                "last_staleness": 4,
                "mean_staleness": 3.5,
                "last_delta_norm": 4.9,
                "syncs_accepted": 3,
                "syncs_rejected": 1,
                "consecutive_rejections": 1,
                "total_local_steps": 300,
                "bytes_in": 5 * 1024 * 1024,
                "bytes_out": 7 * 1024 * 1024,
                "joined_at": ts - 500.0,
                "disconnected_at": ts - 65.0,
                "disconnect_reason": "lease_expired",
            },
        ],
        "guard": {
            "median_norm": 0.82,
            "mad_sigma": 0.14,
            "soft_threshold": 2.1,
            "reject_threshold": 3.5,
            "accepted_samples": 27,
        },
        "recent_events": [
            {
                "ts": ts - 550.0,
                "step": 200,
                "effective_steps": 200,
                "master_version": 1,
                "kind": "worker_joined",
                "worker_id": "w-rtx4090-1",
                "worker_label": "rig-4090",
                "gpu_name": "NVIDIA RTX 4090",
            },
            {
                "ts": ts - 120.0,
                "step": 1200,
                "effective_steps": 3500,
                "master_version": 10,
                "kind": "sync_merged",
                "worker_id": "w-rtx4090-1",
                "worker_label": "rig-4090",
                "gpu_name": "NVIDIA RTX 4090",
                "staleness": 1,
                "local_steps": 100,
                "delta_norm": 0.84,
                "rtt_ms": 18.2,
            },
            {
                "ts": ts - 80.0,
                "step": 1350,
                "effective_steps": 3800,
                "master_version": 11,
                "kind": "sync_rejected",
                "worker_id": "w-stale-2",
                "worker_label": "colab-l4",
                "gpu_name": "NVIDIA L4",
                "staleness": 4,
                "local_steps": 100,
                "delta_norm": 4.9,
                "rtt_ms": 44.5,
                "reason": "delta_norm_above_reject_threshold",
            },
        ],
    }
    doc.update(overrides)
    return doc


def test_federated_metrics_catalog_includes_all_18_scalars():
    expected_new = {
        "federated/total_gpus": ("Federated active GPUs", "GPUs"),
        "federated/effective_steps_per_second": ("Federated effective steps/s", "steps/second"),
        "federated/speedup_ratio": ("Federated speedup vs master", "ratio"),
        "federated/delta_norm": ("Federated latest delta L2 norm", "norm"),
        "federated/delta_norm_median": ("Federated rolling delta norm median", "norm"),
        "federated/queue_depth": ("Federated pending sync queue", "count"),
        "federated/workers_dropped": ("Federated dropped workers", "workers"),
        "federated/workers_quarantined": ("Federated quarantined workers", "workers"),
        "federated/mean_worker_rtt_ms": ("Federated mean worker RTT", "ms"),
        "federated/mean_worker_gpu_util_pct": ("Federated mean worker GPU utilization", "%"),
        "federated/mean_sync_stall_ms": ("Federated mean sync stall", "ms"),
    }
    assert len(FEDERATED_METRICS) == 20
    for key, pair in expected_new.items():
        assert FEDERATED_METRICS[key] == pair

    cfg = load_config(
        {
            "training": {"steps": 10, "device": "cpu", "batch_size": 4},
            "federated": {"role": "master"},
        }
    )
    catalog = metric_catalog(cfg)
    for key, (label, unit) in FEDERATED_METRICS.items():
        assert key in catalog["metrics"]
        entry = catalog["metrics"][key]
        assert entry["label"] == label
        assert entry["unit"] == unit
        assert entry["view"] == {"panel": "Federated"}

    row = {
        "d_loss": 1.0,
        "g_loss": 1.0,
        "d_adversarial": 1.0,
        "g_adversarial": 1.0,
        "prior_loss": 0.0,
        "gradient_penalty": 0.0,
        "lr_scale": 1.0,
        "d_adversarial_weighted": 1.0,
        "g_adversarial_weighted": 1.0,
        "objectives": [],
        **{key: 1.0 for key in FEDERATED_METRICS},
    }
    validate_update_scalars(row, 0)


def test_run_controller_emits_completed_update_extra_events(tmp_path):
    assert CompletedUpdate(step=1, metrics={}).extra_events == ()

    class FakeFederatedExecution:
        def __init__(self, config):
            self.config = config
            self.step = 0

        def environment(self):
            return {"runtime": {"device": "cpu"}, "source": {"hypergan_version": "test"}}

        def start(self):
            return ExecutionInfo(step=0, data_identity={"kind": "synthetic"}, recovery_reasons=["synthetic"], checkpoint_metadata={})

        def federated_manifest_summary(self):
            return _sample_federated_summary(
                master_step=self.step,
                effective_steps=self.step * 3,
                effective_steps_per_second=6.0,
                master_steps_per_second=2.0,
                speedup_ratio=3.0,
            )

        def update(self):
            self.step += 1
            extra = ()
            if self.step == 1:
                extra = (
                    {
                        "event": "federated",
                        "kind": "worker_joined",
                        "effective_steps": 3,
                        "master_version": 1,
                        "worker_id": "w-1",
                        "worker_label": "rig-1",
                        "gpu_name": "NVIDIA RTX 4090",
                        "gpu_count": 1,
                    },
                )
            elif self.step == 2:
                extra = (
                    {
                        "event": "federated",
                        "kind": "sync_merged",
                        "step": 2,  # ensure controller strips reserved 'step' safely
                        "effective_steps": 6,
                        "master_version": 2,
                        "worker_id": "w-1",
                        "worker_label": "rig-1",
                        "staleness": 1,
                        "local_steps": 4,
                        "delta_norm": 0.72,
                        "effective_scale": 0.5,
                        "rtt_ms": 14.2,
                    },
                )
            return CompletedUpdate(
                step=self.step,
                metrics={
                    "d_loss": 0.5,
                    "g_loss": 0.6,
                    "d_adversarial": 0.5,
                    "g_adversarial": 0.6,
                    "prior_loss": 0.0,
                    "gradient_penalty": 0.0,
                    "lr_scale": 1.0,
                    "d_adversarial_weighted": 0.5,
                    "g_adversarial_weighted": 0.6,
                    "objectives": [],
                    "federated/effective_steps": self.step * 3,
                    "federated/total_gpus": 3,
                },
                extra_events=extra,
            )

        def checkpoint(self, run_dir, metadata):
            raise AssertionError("unsupported")

        def preview(self, run_dir, identity, *, keep):
            return None

        @property
        def inference_available(self):
            return False

        def inference(self, bundle_dir, identity):
            raise AssertionError("unsupported")

        def observe(self, callback, event):
            callback(event)

        def shutdown(self):
            pass

    run_dir = tmp_path / "fed_run"
    config_dict = {
        "training": {"steps": 12, "device": "cpu", "batch_size": 4},
        "metrics": {"preset": "standard", "every_steps": 1, "cadence": "fixed"},
    }
    run_train(
        config_dict,
        run_dir,
        steps=12,
        stop_after_steps=2,
        preview_every=0,
        execution_factory=FakeFederatedExecution,
    )

    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    fed_events = [ev for ev in events if ev.get("event") == "federated"]
    assert len(fed_events) == 2
    assert fed_events[0]["kind"] == "worker_joined"
    assert fed_events[0]["step"] == 1
    assert fed_events[0]["worker_id"] == "w-1"
    assert fed_events[1]["kind"] == "sync_merged"
    assert fed_events[1]["step"] == 2
    assert fed_events[1]["delta_norm"] == pytest.approx(0.72)
    assert fed_events[1]["rtt_ms"] == pytest.approx(14.2)

    summary_doc = read_summary_json(run_dir)
    assert summary_doc is not None
    assert isinstance(summary_doc.get("federated"), dict)
    assert summary_doc["federated"]["effective_steps"] == 6
    assert summary_doc["eta_seconds"] == pytest.approx((12 - 6) / 6.0)


def test_summary_json_persists_federated_and_effective_steps_eta(tmp_path):
    run_dir = tmp_path / "summary_fed"
    run_dir.mkdir()
    manifest = {
        "schema_version": 1,
        "run_id": "fed-summary-1",
        "status": "running",
        "steps": 1000,
        "total_steps": 10000,
        "steps_per_second": 2.0,
        "federated": _sample_federated_summary(
            stop_on="effective_steps",
            master_step=1000,
            effective_steps=4000,
            effective_steps_per_second=6.0,
        ),
    }
    atomic_json(run_dir / "manifest.json", manifest)
    write_summary_json(run_dir, manifest)
    summary = read_summary_json(run_dir)
    assert summary["federated"]["effective_steps"] == 4000
    assert summary["eta_seconds"] == pytest.approx((10000 - 4000) / 6.0)

    # When effective_steps already reached total_steps, ETA must not fall back to master step
    manifest_done = {
        **manifest,
        "federated": _sample_federated_summary(
            stop_on="effective_steps",
            master_step=3000,
            effective_steps=10000,
            effective_steps_per_second=6.0,
        ),
    }
    write_summary_json(run_dir, manifest_done)
    summary_done = read_summary_json(run_dir)
    assert summary_done["eta_seconds"] is None

    # When stop_on == "master_steps", ETA uses master step and master sps
    manifest_master = {
        **manifest,
        "federated": _sample_federated_summary(
            stop_on="master_steps",
            master_step=1000,
            effective_steps=4000,
            effective_steps_per_second=6.0,
        ),
    }
    write_summary_json(run_dir, manifest_master)
    summary_master = read_summary_json(run_dir)
    assert summary_master["eta_seconds"] == pytest.approx((10000 - 1000) / 2.0)

    # Non-federated run omits "federated" key cleanly
    plain_dir = tmp_path / "plain_run"
    plain_dir.mkdir()
    plain_manifest = {
        "schema_version": 1,
        "run_id": "plain-1",
        "status": "running",
        "steps": 100,
        "total_steps": 500,
        "steps_per_second": 4.0,
    }
    atomic_json(plain_dir / "manifest.json", plain_manifest)
    write_summary_json(plain_dir, plain_manifest)
    plain_summary = read_summary_json(plain_dir)
    assert "federated" not in plain_summary
    assert plain_summary["eta_seconds"] == pytest.approx(100.0)


def test_extract_topology_and_batch_federated_swarm_and_non_regression():
    # Heterogeneous GPU swarm: master 2× A6000 + worker 1× 4090
    fed_manifest = {
        "run_id": "swarm-hetero",
        "global_batch_size": 256,
        "execution": {
            "name": "cuda-replicated-nccl",
            "world_size": 2,
            "nodes": 1,
            "ranks_per_node": 2,
            "global_batch_size": 256,
            "local_batch_size": 128,
        },
        "runtime": {
            "device": "cuda:0",
            "cuda": {"name": "NVIDIA RTX A6000"},
        },
        "federated": _sample_federated_summary(
            active_swarm_gpus=3,
            active_islands=2,
            active_workers=1,
            master_gpu_count=2,
            gpu_inventory={"NVIDIA RTX A6000": 2, "NVIDIA RTX 4090": 1},
        ),
    }
    res = extract_topology_and_batch(fed_manifest)
    topo = res["topology"]
    assert topo["gpu_count"] == 3
    assert topo["nodes"] == 2
    assert topo["label"] == "3 GPUs · 2 islands (swarm)"
    assert topo["detail"] == "2× RTX A6000 + 1× RTX 4090"
    assert topo["gpu_name"] == "RTX A6000 + RTX 4090"
    # Local batch split stays anchored to master's local execution, never corrupted by swarm GPU count
    assert res["global_batch_size"] == 256
    assert res["local_batch_size"] == 128
    assert res["batch_detail"] == "128 / GPU"

    # CPU swarm
    cpu_swarm = {
        "run_id": "swarm-cpu",
        "runtime": {"device": "cpu"},
        "config": {"training": {"device": "cpu", "batch_size": 32}},
        "federated": {
            "role": "master",
            "active_swarm_gpus": 0,
            "active_workers": 2,
            "active_islands": 3,
            "master_gpu_count": 0,
        },
    }
    res_cpu = extract_topology_and_batch(cpu_swarm)
    assert res_cpu["topology"]["device_kind"] == "cpu"
    assert res_cpu["topology"]["gpu_count"] == 0
    assert res_cpu["topology"]["label"] == "CPU · 3 islands (swarm)"

    # Fallback gpu_count = master_gpu_count + active_workers when active_swarm_gpus omitted
    fallback_swarm = {
        "run_id": "swarm-fallback",
        "runtime": {"device": "cuda:0", "cuda": {"name": "NVIDIA H100"}},
        "federated": {
            "role": "master",
            "master_gpu_count": 1,
            "active_workers": 2,
            "active_islands": 3,
        },
    }
    res_fb = extract_topology_and_batch(fallback_swarm)
    assert res_fb["topology"]["gpu_count"] == 3
    assert res_fb["topology"]["label"] == "3 GPUs · 3 islands (swarm)"

    # Throughput + ETA helper with stop_on == effective_steps
    _, eta_eff = compute_throughput_and_eta(
        active=True,
        step=1500,
        total_steps=10000,
        steps_per_second=1.5,
        global_batch_size=256,
        federated=fed_manifest["federated"],
    )
    assert eta_eff == pytest.approx((10000 - 4200) / 4.0)


def test_federated_endpoint_v2_enrichment_v1_degradation_and_404(tmp_path):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()

    # 1. Non-federated run -> 404
    plain_dir = runs_root / "plain_run"
    plain_dir.mkdir()
    rev_plain = _write_minimal_catalog(plain_dir)
    atomic_json(
        plain_dir / "manifest.json",
        {"schema_version": 1, "run_id": "plain_run", "status": "stopped", "steps": 50, "metrics_catalog": rev_plain},
    )

    # 2. v2 federated run with live workers
    v2_dir = runs_root / "fed_v2"
    v2_dir.mkdir()
    rev_v2 = _write_minimal_catalog(v2_dir, federated=True)
    v2_doc = _sample_v2_federated_doc()
    atomic_json(
        v2_dir / "manifest.json",
        {
            "schema_version": 1,
            "run_id": "fed_v2",
            "status": "running",
            "steps": 1500,
            "total_steps": 10000,
            "steps_per_second": 1.5,
            "global_batch_size": 256,
            "metrics_catalog": rev_v2,
            "federated": v2_doc["summary"],
        },
    )
    atomic_json(v2_dir / "federated.json", v2_doc)

    # 3. Legacy v1 federated.json (without workers/summary/guard)
    v1_dir = runs_root / "fed_v1"
    v1_dir.mkdir()
    rev_v1 = _write_minimal_catalog(v1_dir, federated=True)
    atomic_json(
        v1_dir / "manifest.json",
        {"schema_version": 1, "run_id": "fed_v1", "status": "stopped", "steps": 300, "metrics_catalog": rev_v1},
    )
    atomic_json(
        v1_dir / "federated.json",
        {
            "role": "master",
            "bind": "0.0.0.0:49100",
            "host": "127.0.0.1",
            "port": 49100,
            "uri": "hgfed://127.0.0.1:49100",
            "phase": "active",
            "trainable_bytes": 4096,
            "excluded_frozen_bytes": 8192,
            "pid": 12345,
        },
    )

    # 4. Manifest-only federated run (no federated.json on disk)
    mf_dir = runs_root / "fed_manifest_only"
    mf_dir.mkdir()
    rev_mf = _write_minimal_catalog(mf_dir, federated=True)
    atomic_json(
        mf_dir / "manifest.json",
        {
            "schema_version": 1,
            "run_id": "fed_manifest_only",
            "status": "stopped",
            "steps": 500,
            "metrics_catalog": rev_mf,
            "federated": _sample_federated_summary(active_workers=0, active_islands=1),
        },
    )

    session = LocalSession(8765)
    app = create_app(runs_root, session=session, poll_seconds=0.05)
    with TestClient(app, base_url=session.origin) as client:
        assert client.get("/api/v1/runs/plain_run/federated").status_code == 404

        r_v2 = client.get("/api/v1/runs/fed_v2/federated")
        assert r_v2.status_code == 200
        body = r_v2.json()
        assert body["schema_version"] == 2
        assert body["phase"] == "active"
        assert body["summary"]["active_swarm_gpus"] == 3
        assert body["guard"]["reject_threshold"] == pytest.approx(3.5)
        assert len(body["workers"]) == 2
        w0 = body["workers"][0]
        assert w0["worker_id"] == "w-rtx4090-1"
        assert w0["heartbeat_age_s"] >= 3.5
        assert 0.0 <= w0["lease_remaining_s"] <= 30.0
        # Dropped worker past lease has lease_remaining_s clamped to 0.0
        assert body["workers"][1]["lease_remaining_s"] == 0.0
        assert len(body["recent_events"]) == 3

        # Public manifest includes federated summary and swarm topology
        r_pub = client.get("/api/v1/runs/fed_v2").json()
        assert r_pub["federated"]["effective_steps"] == 4200
        assert r_pub["topology"]["label"] == "3 GPUs · 2 islands (swarm)"
        assert r_pub["topology"]["detail"] == "2× RTX A6000 + 1× RTX 4090"

        # v1 graceful degradation
        r_v1 = client.get("/api/v1/runs/fed_v1/federated")
        assert r_v1.status_code == 200
        v1_body = r_v1.json()
        assert v1_body["schema_version"] == 1
        assert v1_body["phase"] == "active"
        assert v1_body["workers"] == []
        assert v1_body["guard"] == {}
        assert v1_body["recent_events"] == []
        assert v1_body["summary"]["uri"] == "hgfed://127.0.0.1:49100"

        # Manifest-only fallback
        r_mf = client.get("/api/v1/runs/fed_manifest_only/federated")
        assert r_mf.status_code == 200
        mf_body = r_mf.json()
        assert mf_body["workers"] == []
        assert mf_body["summary"]["effective_steps"] == 4200


def test_federated_sse_event_emitted_and_coalesced_on_file_change(tmp_path):
    assert "federated" in _COALESCABLE_CONTROLS

    # Verify _ControlSubscriber coalesces multiple federated updates to the latest one
    sub = _ControlSubscriber("*")
    sub.offer("federated", {"federated": {"phase": "warmup"}})
    sub.offer("federated", {"federated": {"phase": "active"}})
    first = sub.pop_nowait()
    assert first is not None
    assert b"event: federated" in first
    assert b'"active"' in first
    assert sub.pop_nowait() is None

    # Verify ObservationService._watch() detects federated.json changes and pushes SSE 'federated'
    run_dir = tmp_path / "live_fed"
    run_dir.mkdir()
    rev = _write_minimal_catalog(run_dir, federated=True)
    atomic_json(
        run_dir / "manifest.json",
        {
            "schema_version": 1,
            "run_id": "live_fed",
            "status": "running",
            "steps": 100,
            "metrics_catalog": rev,
            "federated": _sample_federated_summary(phase="warmup", active_workers=0),
        },
    )
    atomic_json(run_dir / "federated.json", _sample_v2_federated_doc(phase="warmup"))

    async def exercise():
        svc = await ObservationService(run_dir, poll_seconds=0.02).start()
        try:
            subscriber, _ = svc._subscribe_control("*", frames=False)
            try:
                # Update federated.json with a new phase + extra worker (distinct size & mtime)
                updated = _sample_v2_federated_doc(phase="cooldown")
                updated["summary"]["phase"] = "cooldown"
                updated["summary"]["effective_steps"] = 9999
                atomic_json(run_dir / "federated.json", updated)

                received = None
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    try:
                        chunk = await subscriber._poll(0.2)
                    except asyncio.TimeoutError:
                        continue
                    if chunk and b"event: federated" in chunk:
                        received = chunk.decode("utf-8")
                        break
                assert received is not None
                assert '"cooldown"' in received
                assert '"effective_steps":9999' in received
                assert '"heartbeat_age_s"' in received
            finally:
                svc.subscribers.discard(subscriber)
        finally:
            await svc.close()

    asyncio.run(exercise())


def test_multi_run_dashboard_and_openapi_federated_contract(tmp_path, monkeypatch):
    run_dir = tmp_path / "dash_fed"
    run_dir.mkdir()
    rev = _write_minimal_catalog(run_dir, federated=True)
    fed_summary = _sample_federated_summary()
    atomic_json(
        run_dir / "manifest.json",
        {
            "schema_version": 1,
            "run_id": "dash_fed",
            "name": "Swarm CIFAR-10",
            "status": "running",
            "steps": 1500,
            "total_steps": 10000,
            "steps_per_second": 1.5,
            "global_batch_size": 256,
            "metrics_catalog": rev,
            "federated": fed_summary,
        },
    )
    monkeypatch.setattr(inspection, "check_run_active", lambda p: (Path(p).resolve() == run_dir.resolve(), 7777))

    row_data = read_run_summary(run_dir)
    assert row_data["federated"]["effective_steps"] == 4200
    assert row_data["topology"]["label"] == "3 GPUs · 2 islands (swarm)"
    assert row_data["topology"]["detail"] == "2× RTX A6000 + 1× RTX 4090"
    assert row_data["eta_seconds"] == pytest.approx((10000 - 4200) / 4.0)

    rendered = _render_run_row(row_data)
    assert "3 GPUs · 2 islands (swarm)" in rendered
    assert "2× RTX A6000 + 1× RTX 4090" in rendered
    assert "4,200 / 10,000 eff" in rendered
    assert "master 1,500" in rendered
    assert "4.0 eff/s" in rendered
    assert "2.67×" in rendered
    assert 'data-step="4200"' in rendered

    # Route table & OpenAPI schema checks
    assert ("/federated", "federated", None) in RUN_ROUTES
    schema = openapi_schema()
    assert "/api/v1/runs/{run_id}/federated" in schema["paths"]
    fed_op = schema["paths"]["/api/v1/runs/{run_id}/federated"]["get"]
    assert fed_op["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/FederatedSnapshot"
    }
    assert "federated" in schema["components"]["schemas"]["Run"]["properties"]
    assert "FederatedSnapshot" in schema["components"]["schemas"]
    assert "last_step_delta_norm" in schema["components"]["schemas"]["FederatedSummary"]["properties"]
    assert "last_step_delta_norm" in schema["components"]["schemas"]["FederatedWorker"]["properties"]
    assert "last_local_steps" in schema["components"]["schemas"]["FederatedWorker"]["properties"]
    assert "federated" in schema["paths"]["/api/v1/runs/{run_id}/stream"]["get"]["x-sse-events"]


def test_federated_snapshot_normalizes_historical_and_heterogeneous_delta_norms(tmp_path):
    """Historical v2 federated.json lacking step_delta_norm/last_step_delta_norm enriches accurately."""
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "glacial_legacy"
    run_dir.mkdir(parents=True)
    rev = _write_minimal_catalog(run_dir, federated=True)

    now = time.time()
    legacy_summary = _sample_federated_summary(last_delta_norm=6.35, sync_every_steps=100)
    legacy_doc = _sample_v2_federated_doc(
        now=now,
        summary=legacy_summary,
        workers=[
            {
                "worker_id": 1,
                "label": "gpu-100",
                "state": "training",
                "round_target_steps": 100,
                "last_seen_at": now - 1.0,
                "lease_seconds": 30.0,
                "last_delta_norm": 6.35,
                "syncs_accepted": 481,
                "syncs_rejected": 0,
                "consecutive_rejections": 0,
                "total_local_steps": 48100,
                "bytes_in": 1024,
                "bytes_out": 1024,
            },
            {
                "worker_id": 2,
                "label": "hetero-25",
                "state": "training",
                "round_target_steps": 100,  # changed after last 25-step sync!
                "last_seen_at": now - 2.0,
                "lease_seconds": 30.0,
                "last_delta_norm": 3.0,
                "syncs_accepted": 5,
                "syncs_rejected": 0,
                "consecutive_rejections": 0,
                "total_local_steps": 125,
                "bytes_in": 512,
                "bytes_out": 512,
            },
        ],
        guard={
            "median_norm": 0.635,
            "mad_sigma": 0.44,
            "soft_threshold": 2.97,
            "reject_threshold": 5.74,
            "accepted_samples": 481,
        },
        recent_events=[
            {"ts": now - 20.0, "step": 1000, "kind": "sync_merged", "worker_id": 1, "local_steps": 100, "delta_norm": 6.35},
            {"ts": now - 15.0, "step": 1025, "kind": "sync_merged", "worker_id": 2, "local_steps": 25, "delta_norm": 3.0},
            {"ts": now - 10.0, "step": 1050, "kind": "sync_rejected", "worker_id": 2, "local_steps": 50, "delta_norm": None, "reason": "nan_steps"},
            {"ts": now - 5.0, "step": 1100, "kind": "sync_rejected", "worker_id": 3, "local_steps": 100, "delta_norm": 60.0, "reason": "delta_norm_outlier:all"},
        ],
    )
    atomic_json(
        run_dir / "manifest.json",
        {
            "schema_version": 1,
            "run_id": "glacial_legacy",
            "status": "running",
            "steps": 1100,
            "metrics_catalog": rev,
            "federated": legacy_summary,
        },
    )
    atomic_json(run_dir / "federated.json", legacy_doc)

    session = LocalSession(8765)
    app = create_app(runs_root, session=session, poll_seconds=0.05)
    with TestClient(app, base_url=session.origin) as client:
        resp = client.get("/api/v1/runs/glacial_legacy/federated")
        assert resp.status_code == 200
        body = resp.json()

        # Raw fields preserved for backward compatibility
        assert body["summary"]["last_delta_norm"] == pytest.approx(6.35)
        assert body["summary"]["last_step_delta_norm"] == pytest.approx(0.635)

        w1, w2 = body["workers"]
        assert w1["last_delta_norm"] == pytest.approx(6.35)
        assert w1["last_local_steps"] == 100
        assert w1["last_step_delta_norm"] == pytest.approx(0.635)
        assert w1["last_step_delta_norm"] < body["guard"]["soft_threshold"]

        # Worker 2 uses its latest delta-bearing sync event's local_steps (25),
        # ignoring both the subsequent delta_norm=None nan_steps rejection (50) and current round_target_steps (100).
        assert w2["last_delta_norm"] == pytest.approx(3.0)
        assert w2["last_local_steps"] == 25
        assert w2["last_step_delta_norm"] == pytest.approx(0.6)

        ev0, ev1, ev2, ev3 = body["recent_events"]
        assert ev0["delta_norm"] == pytest.approx(6.35)
        assert ev0["step_delta_norm"] == pytest.approx(0.635)
        assert ev1["step_delta_norm"] == pytest.approx(0.6)
        assert ev2.get("step_delta_norm") is None
        assert ev3["delta_norm"] == pytest.approx(60.0)
        assert ev3["step_delta_norm"] == pytest.approx(6.0)
        assert ev3["step_delta_norm"] >= body["guard"]["reject_threshold"]
