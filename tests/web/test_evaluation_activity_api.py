"""Web API tests for active evaluations, progress caching, external/multi-host evals, and legacy alert cleanup."""
from __future__ import annotations

import os

from starlette.testclient import TestClient

from hypergan.run_state import atomic_json
from hypergan.web_server import LocalSession, create_app
from hypergan.web_service import ObservationService
from tests.web.test_web_service import fixture_run


def test_active_evaluations_and_paused_flag_in_run_payload_and_schema(tmp_path):
    manifest = fixture_run(tmp_path)
    eid = "step-00005000-fid50k_train-abcd1234"
    manifest["status"] = "running"
    manifest["pid"] = os.getpid()
    manifest["evaluation_schedule"] = {
        "fid50k_train": {
            "status": "running",
            "source_step": 5000,
            "next_step": 10000,
            "evaluation_id": eid,
            "execution_mode": "pause",
            "configured_execution_mode": "auto",
            "training_paused": True,
            "shared_gpu": True,
            "device": "cuda:1",
            "hostname": "train-host-01",
            "sample_count": 50000,
        },
        "dinov2_fd": {
            "status": "pending",
            "queued": True,
            "queued_step": 5000,
            "next_step": 10000,
            "execution_mode": "pause",
            "device": "cuda:1",
        },
    }
    atomic_json(tmp_path / "manifest.json", manifest)

    edir = tmp_path / "metrics" / "evaluations" / eid
    edir.mkdir(parents=True)
    atomic_json(edir / "receipt.json", {
        "schema_version": 1,
        "status": "running",
        "run_id": manifest["run_id"],
        "evaluation_id": eid,
        "metric_id": "fid50k_train",
        "source_step": 5000,
        "execution_mode": "pause",
        "configured_execution_mode": "auto",
        "training_paused": True,
        "shared_gpu": True,
        "device": "cuda:1",
        "hostname": "train-host-01",
        "sample_count": 50000,
    })
    atomic_json(edir / "progress.json", {
        "schema_version": 1,
        "phase": "evaluating",
        "samples_done": 15000,
        "sample_count": 50000,
        "progress": 0.3,
        "samples_per_second": 300.0,
        "elapsed_seconds": 50.0,
        "eta_seconds": 116.7,
        "device": "cuda:1",
        "hostname": "train-host-01",
    })

    session = LocalSession(8124, auth="none")
    app = create_app(tmp_path, session, poll_seconds=0.05)
    with TestClient(app, base_url=session.origin) as client:
        data = client.get("/api/v1/runs/run").json()
        assert data["training_paused_for_evaluation"] is True
        assert len(data["active_evaluations"]) == 1
        active = data["active_evaluations"][0]
        assert active["metric_id"] == "fid50k_train"
        assert active["execution_mode"] == "pause"
        assert active["phase"] == "evaluating"
        assert active["samples_done"] == 15000
        assert active["progress"] == 0.3
        assert active["eta_seconds"] == 116.7
        assert active["device"] == "cuda:1"
        assert active["hostname"] == "train-host-01"

        # Merged into evaluation_schedule too
        sched = data["evaluation_schedule"]["fid50k_train"]
        assert sched["samples_done"] == 15000
        assert sched["phase"] == "evaluating"
        assert data["evaluation_schedule"]["dinov2_fd"]["queued"] is True

        # OpenAPI schema documents new fields
        run_props = client.get("/api/v1/openapi.json").json()["components"]["schemas"]["Run"]["properties"]
        assert "active_evaluations" in run_props
        assert "training_paused_for_evaluation" in run_props


def test_external_remote_host_eval_visible_even_when_training_stopped(tmp_path):
    from foldlitedb.fileio import file_lock

    manifest = fixture_run(tmp_path)
    manifest["status"] = "complete"
    atomic_json(tmp_path / "manifest.json", manifest)

    eid = "step-00005000-dinov2_fd-deadbeef"
    edir = tmp_path / "metrics" / "evaluations" / eid
    edir.mkdir(parents=True)
    atomic_json(edir / "receipt.json", {
        "schema_version": 1,
        "status": "running",
        "run_id": manifest["run_id"],
        "evaluation_id": eid,
        "metric_id": "dinov2_fd",
        "source_step": 5000,
        "execution_mode": "external",
        "training_paused": False,
        "device": "cuda:0",
        "hostname": "remote-eval-node-02",
        "sample_count": 10000,
    })
    atomic_json(edir / "progress.json", {
        "schema_version": 1,
        "phase": "evaluating",
        "samples_done": 5000,
        "sample_count": 10000,
        "progress": 0.5,
        "elapsed_seconds": 20.0,
        "eta_seconds": 20.0,
        "device": "cuda:0",
        "hostname": "remote-eval-node-02",
    })

    # Hold the .owner.lock just like `hypergan evaluate` does on a separate host
    with file_lock(edir, name=".owner.lock"):
        session = LocalSession(8125, auth="none")
        app = create_app(tmp_path, session, poll_seconds=0.05)
        with TestClient(app, base_url=session.origin) as client:
            data = client.get("/api/v1/runs/run").json()
            assert data["training_paused_for_evaluation"] is False
            assert len(data["active_evaluations"]) == 1
            ev = data["active_evaluations"][0]
            assert ev["execution_mode"] == "external"
            assert ev["hostname"] == "remote-eval-node-02"
            assert ev["samples_done"] == 5000


def test_completed_eval_dirs_cached_and_legacy_false_positive_filtered_by_api(tmp_path):
    manifest = fixture_run(tmp_path)
    manifest["status"] = "running"
    manifest["pid"] = os.getpid()
    atomic_json(tmp_path / "manifest.json", manifest)

    # Legacy summary.json containing stale uncorroborated critic/accuracy > 0.98 alert on healthy metrics
    atomic_json(tmp_path / "summary.json", {
        "run_id": manifest["run_id"],
        "status": "running",
        "step": 5500,
        "latest": {
            "critic/accuracy": 0.99,
            "critic/margin": 0.40,
            "loss/d_adversarial": 0.90,
            "grad_norm/generator": 1.8,
            "diversity/ratio": 1.0,
        },
        "telemetry_trends": {
            "critic/accuracy": 0.985,
            "critic/margin": 0.40,
            "loss/d_adversarial": 0.90,
            "grad_norm/generator": 1.8,
            "diversity/ratio": 1.0,
        },
        "health_alerts": ["Discriminator overpowering generator (critic/accuracy > 0.98)"],
    })

    # Completed eval directory with stream.json
    done_id = "step-00005000-fid50k_train-11112222"
    done_dir = tmp_path / "metrics" / "evaluations" / done_id
    done_dir.mkdir(parents=True)
    atomic_json(done_dir / "stream.json", {
        "schema_version": 1,
        "stream_id": f"evaluation:{done_id}",
        "stream_generation": done_id,
        "run_id": manifest["run_id"],
        "path": f"metrics/evaluations/{done_id}/events.jsonl",
    })

    svc = ObservationService(tmp_path)
    svc.manifest = manifest
    svc.run_id = manifest["run_id"]
    assert svc._scan_active_evaluations(run_active=True) == []
    assert done_id in svc._completed_eval_dirs
    # Second call hits fast stat cache without touching completed dir
    assert svc._scan_active_evaluations(run_active=True) == []

    session = LocalSession(8126, auth="none")
    app = create_app(tmp_path, session, poll_seconds=0.05)
    with TestClient(app, base_url=session.origin) as client:
        data = client.get("/api/v1/runs/run").json()
        assert data["health_alerts"] == []
        assert data["active_evaluations"] == []


def test_scan_detects_eval_created_between_mkdir_and_receipt_write(tmp_path):
    """Regression: mkdir -> scan -> write receipt.json/progress.json must not hide the active eval."""
    manifest = fixture_run(tmp_path)
    manifest["status"] = "running"
    atomic_json(tmp_path / "manifest.json", manifest)

    svc = ObservationService(tmp_path)
    svc.manifest = manifest
    svc.run_id = manifest["run_id"]

    eid = "step-00001000-fid50k_train-face1234"
    edir = tmp_path / "metrics" / "evaluations" / eid
    edir.mkdir(parents=True)

    # Scan during snapshot-persistence window before receipt.json exists
    assert svc._scan_active_evaluations(run_active=True) == []

    # Writing receipt.json + progress.json inside subdir does NOT bump eval_root mtime,
    # yet the next scan must immediately pick up the running evaluation.
    atomic_json(edir / "receipt.json", {
        "schema_version": 1,
        "status": "running",
        "run_id": manifest["run_id"],
        "evaluation_id": eid,
        "metric_id": "fid50k_train",
        "source_step": 1000,
        "execution_mode": "pause",
        "training_paused": True,
        "device": "cuda:1",
        "hostname": "train-host-01",
        "sample_count": 50000,
    })
    atomic_json(edir / "progress.json", {
        "schema_version": 1,
        "phase": "evaluating",
        "samples_done": 10000,
        "sample_count": 50000,
        "progress": 0.2,
        "elapsed_seconds": 15.0,
        "eta_seconds": 60.0,
        "device": "cuda:1",
        "hostname": "train-host-01",
    })
    found = svc._scan_active_evaluations(run_active=True)
    assert len(found) == 1
    assert found[0]["evaluation_id"] == eid
    assert found[0]["samples_done"] == 10000

    # Once stream.json is written, the directory moves to _completed_eval_dirs and drops out of active list
    atomic_json(edir / "stream.json", {
        "schema_version": 1,
        "stream_id": f"evaluation:{eid}",
        "stream_generation": eid,
        "run_id": manifest["run_id"],
        "path": f"metrics/evaluations/{eid}/events.jsonl",
    })
    assert svc._scan_active_evaluations(run_active=True) == []
    assert eid in svc._completed_eval_dirs


def test_remote_synced_external_eval_visible_via_fresh_progress_without_local_flock(tmp_path):
    """Non-NFS synced remote evals with .owner.lock and fresh progress.json remain visible."""
    manifest = fixture_run(tmp_path)
    manifest["status"] = "complete"
    atomic_json(tmp_path / "manifest.json", manifest)

    eid = "step-00002000-dinov2_fd-cafe5678"
    edir = tmp_path / "metrics" / "evaluations" / eid
    edir.mkdir(parents=True)
    # Unlocked .owner.lock file (simulates rsync/Colab copy from another host)
    (edir / ".owner.lock").write_text("", encoding="utf-8")
    atomic_json(edir / "receipt.json", {
        "schema_version": 1,
        "status": "running",
        "run_id": manifest["run_id"],
        "evaluation_id": eid,
        "metric_id": "dinov2_fd",
        "source_step": 2000,
        "execution_mode": "external",
        "device": "cuda:0",
        "hostname": "remote-colab-host-99",
        "sample_count": 10000,
    })
    atomic_json(edir / "progress.json", {
        "schema_version": 1,
        "phase": "evaluating",
        "samples_done": 4000,
        "sample_count": 10000,
        "progress": 0.4,
        "elapsed_seconds": 12.0,
        "eta_seconds": 18.0,
        "device": "cuda:0",
        "hostname": "remote-colab-host-99",
    })

    svc = ObservationService(tmp_path)
    svc.manifest = manifest
    svc.run_id = manifest["run_id"]
    found = svc._scan_active_evaluations(run_active=False)
    assert len(found) == 1
    assert found[0]["hostname"] == "remote-colab-host-99"
    assert found[0]["execution_mode"] == "external"
