"""Fast CPU end-to-end integration test uniting live Federated Swarm + Observatory API.

Exercises the full cross-layer path on loopback without mocks:
- Real ``run_federated_master`` (``FederatedMasterExecution`` + ``run_controller.run_train``)
  with ``tls="auto"`` self-signed certificate pinning and ``stop_on="effective_steps"``.
- Real Worker 1 joining via the ``hypergan join`` CLI entrypoint (``cli.main`` +
  ``HYPERGAN_FED_TOKEN`` env var + pinned ``tls://...?pin=sha256:...`` URI + heterogeneous
  ``--batch-size 4`` + ``--json`` receipt).
- Real Worker 2 joining via ``join_federated_swarm`` Python API (heterogeneous ``batch_size=6``).
- Real Observatory Starlette ASGI app (``create_app`` + ``LocalSession``) serving:
  ``GET /api/v1/runs``, ``GET /api/v1/runs/{id}``, ``GET /api/v1/runs/{id}/federated``,
  ``GET /api/v1/runs/{id}/metrics/catalog``, ``GET /api/v1/runs/{id}/events``,
  both mid-run while workers are active AND after completion.
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import pytest
from starlette.testclient import TestClient

pytest.importorskip("torch")
pytest.importorskip("particlegan")

from hypergan import cli
from hypergan.config import resolve_config
from hypergan.federated.config import DEFAULT_TOKEN_ENV, FederatedConfig
from hypergan.federated.master import run_federated_master
from hypergan.federated.worker import join_federated_swarm
from hypergan.metrics import FEDERATED_METRICS
from hypergan.web_server import create_app
from hypergan.web_session import LocalSession


def _default_particlegan_preset() -> str:
    try:
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v18")
        return "particlegan:unified_v18"
    except Exception:
        return "particlegan:unified_v17"


_DEFAULT_PARTICLEGAN_PRESET = _default_particlegan_preset()


def _make_fast_cpu_swarm_config(*, steps: int = 40, batch_size: int = 8, seed: int = 42) -> dict[str, Any]:
    return resolve_config(
        {
            "schema_version": 1,
            "name": "federated-swarm-e2e",
            "defaults": _DEFAULT_PARTICLEGAN_PRESET,
            "training": {
                "steps": steps,
                "batch_size": batch_size,
                "device": "cpu",
                "precision": "float32",
                "seed": seed,
                "lr_floor": 1.0,
            },
            "metrics": {
                "cadence": "fixed",
                "every_steps": 1,
            },
            "prior": {"kind": "particles", "args": {"num_particles": 32, "z_dim": 4}},
            "optimizer": {"lr": 0.0006},
            "components": {
                "generator": {
                    "factory": "mlp",
                    "inputs": {"x": "latent"},
                    "args": {"input_dim": 4, "output_dim": 2, "hidden": [12]},
                },
                "discriminator": {
                    "factory": "mlp",
                    "inputs": {"x": "candidate"},
                    "args": {"input_dim": 2, "output_dim": 1, "hidden": [12]},
                },
            },
            "data": {"factory": "gaussian_grid", "args": {"side": 4}},
        }
    )


def _wait_for_json(path: Path, predicate, *, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_doc: Any = None
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                last_doc = doc
                if isinstance(doc, dict) and predicate(doc):
                    return doc
            except (OSError, ValueError):
                pass
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {path}; last_doc={last_doc!r}")


def test_federated_swarm_live_tls_cli_join_and_observatory_e2e(tmp_path: Path, monkeypatch) -> None:
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    master_dir = runs_root / "swarm-e2e"
    worker_cli_dir = tmp_path / "worker-cli"
    worker_api_dir = tmp_path / "worker-api"

    secret = "e2e-swarm-tls-token"
    monkeypatch.setenv(DEFAULT_TOKEN_ENV, secret)

    # Capture `hypergan join --json` output without mutating global sys.stdout across threads.
    cli_receipts: list[Any] = []
    monkeypatch.setattr(cli, "_print_json", lambda payload: cli_receipts.append(payload))

    cfg = _make_fast_cpu_swarm_config(steps=40, batch_size=8, seed=42)
    fed_cfg = FederatedConfig(
        role="master",
        bind="127.0.0.1:0",
        token=secret,
        tls="auto",
        warmup_steps=0,
        sync_every_steps=2,
        cooldown_steps=0,
        stop_on="effective_steps",
        heartbeat_interval=0.5,
        worker_lease_seconds=15.0,
        sync_timeout=15.0,
    )

    both_workers_registered = threading.Event()
    both_workers_merged = threading.Event()
    live_inspected = threading.Event()
    merged_worker_ids: set[int] = set()
    observed_events: list[dict[str, Any]] = []

    def _on_master_event(row: dict[str, Any]) -> None:
        observed_events.append(row)
        ev = row.get("event")
        if ev == "federated" and row.get("kind") == "sync_merged":
            wid = row.get("worker_id")
            if isinstance(wid, int):
                merged_worker_ids.add(wid)
            if len(merged_worker_ids) >= 2 and not both_workers_merged.is_set():
                both_workers_merged.set()
                # Hold Master mid-run while main thread inspects live Observatory endpoints.
                live_inspected.wait(timeout=15.0)
        elif ev == "train":
            if row.get("step") == 1:
                # REGISTER executes on coordinator's accept thread, so pausing here guarantees
                # Master does not race through all steps before both workers join.
                both_workers_registered.wait(timeout=15.0)
            elif not both_workers_merged.is_set():
                time.sleep(0.015)

    master_result: list[dict[str, Any]] = []
    master_errors: list[BaseException] = []

    def _run_master() -> None:
        try:
            master_result.append(
                run_federated_master(
                    cfg,
                    master_dir,
                    federated_config=fed_cfg,
                    checkpoint_every=1000,
                    preview_every=0,
                    on_event=_on_master_event,
                )
            )
        except BaseException as exc:
            master_errors.append(exc)
            both_workers_merged.set()

    master_thread = threading.Thread(target=_run_master, name="e2e-master", daemon=True)
    master_thread.start()

    # Wait for Master to bind auto-TLS and publish v2 federated.json.
    fed_json_path = master_dir / "federated.json"
    boot_doc = _wait_for_json(
        fed_json_path,
        lambda d: (
            d.get("schema_version") == 2
            and d.get("phase") == "active"
            and isinstance(d.get("uri"), str)
            and d["uri"].startswith("tls://127.0.0.1:")
            and isinstance(d.get("tls_pin"), str)
            and d["tls_pin"].startswith("sha256:")
        ),
        timeout=15.0,
    )
    uri = boot_doc["uri"]
    tls_pin = boot_doc["tls_pin"]
    pinned_uri = f"{uri}?pin={tls_pin}"

    cli_exit_codes: list[int] = []
    cli_errors: list[BaseException] = []
    api_receipts: list[dict[str, Any]] = []
    api_errors: list[BaseException] = []

    def _run_cli_worker() -> None:
        try:
            rc = cli.main(
                [
                    "join",
                    pinned_uri,
                    "--run-dir",
                    str(worker_cli_dir),
                    "--device",
                    "cpu",
                    "--batch-size",
                    "4",
                    "--label",
                    "cli-e2e-worker",
                    "--sync-every",
                    "2",
                    "--stop-after-steps",
                    "12",
                    "--json",
                ]
            )
            cli_exit_codes.append(int(rc))
        except BaseException as exc:
            cli_errors.append(exc)

    def _run_api_worker() -> None:
        try:
            api_receipts.append(
                join_federated_swarm(
                    pinned_uri,
                    worker_api_dir,
                    token=secret,
                    device="cpu",
                    batch_size=6,
                    label="api-e2e-worker",
                    sync_every_steps=2,
                    stop_after_steps=12,
                )
            )
        except BaseException as exc:
            api_errors.append(exc)

    t_cli = threading.Thread(target=_run_cli_worker, name="e2e-worker-cli", daemon=True)
    t_api = threading.Thread(target=_run_api_worker, name="e2e-worker-api", daemon=True)
    t_cli.start()
    t_api.start()

    try:
        # Wait until both workers have registered and appear in federated.json.
        _wait_for_json(
            fed_json_path,
            lambda d: isinstance(d.get("workers"), list) and len(d["workers"]) >= 2,
            timeout=15.0,
        )
        both_workers_registered.set()

        # Wait until Master has merged at least one round from EACH worker.
        assert both_workers_merged.wait(timeout=20.0), (
            f"Timed out waiting for both workers to merge; master_errors={master_errors!r}, "
            f"cli_errors={cli_errors!r}, api_errors={api_errors!r}"
        )
        assert not master_errors, f"Master failed: {master_errors[0]!r}"

        # --- LIVE Observatory assertions while Master is active ---
        session = LocalSession(8765)
        app = create_app(runs_root, session=session, poll_seconds=0.05)
        with TestClient(app, base_url=session.origin) as client:
            runs_resp = client.get("/api/v1/runs")
            assert runs_resp.status_code == 200
            runs_list = runs_resp.json()
            assert isinstance(runs_list, list) and len(runs_list) == 1
            live_entry = runs_list[0]
            run_id = live_entry["run_id"]

            # Multi-worker swarm topology (must NOT regress to "1 GPU" or plain "CPU").
            assert live_entry["topology"]["label"] != "1 GPU"
            assert "(swarm)" in live_entry["topology"]["label"]
            assert "islands" in live_entry["topology"]["label"]
            assert live_entry["federated"]["role"] == "master"
            assert live_entry["federated"]["tls_pin"] == tls_pin
            assert live_entry["federated"]["syncs"] >= 2
            assert live_entry["federated"]["total_workers"] == 2
            assert live_entry["federated"]["effective_steps"] > live_entry["federated"]["master_step"]

            # GET /api/v1/runs/{id}
            run_resp = client.get(f"/api/v1/runs/{run_id}")
            assert run_resp.status_code == 200
            live_run = run_resp.json()
            assert live_run["topology"]["label"] != "1 GPU"
            assert "(swarm)" in live_run["topology"]["label"]
            assert live_run["federated"]["tls_pin"] == tls_pin
            assert live_run["federated"]["syncs"] >= 2

            # GET /api/v1/runs/{id}/federated (v2 schema + live enrichment)
            fed_resp = client.get(f"/api/v1/runs/{run_id}/federated")
            assert fed_resp.status_code == 200
            live_fed = fed_resp.json()
            assert live_fed["schema_version"] == 2
            assert live_fed["role"] == "master"
            assert live_fed["phase"] == "active"
            assert live_fed["uri"] == uri
            assert live_fed["tls_pin"] == tls_pin
            assert isinstance(live_fed.get("coordinator_epoch"), str) and live_fed["coordinator_epoch"]
            assert live_fed["stop_on"] == "effective_steps"

            workers = live_fed["workers"]
            assert len(workers) == 2
            by_label = {w["label"]: w for w in workers}
            assert set(by_label) == {"cli-e2e-worker", "api-e2e-worker"}
            assert by_label["cli-e2e-worker"]["batch_size"] == 4
            assert by_label["api-e2e-worker"]["batch_size"] == 6
            for w in workers:
                assert isinstance(w["worker_id"], int)
                assert w["syncs_accepted"] >= 1
                assert w["total_local_steps"] >= 2
                assert isinstance(w["heartbeat_age_s"], (int, float)) and w["heartbeat_age_s"] >= 0.0
                assert isinstance(w["lease_remaining_s"], (int, float)) and w["lease_remaining_s"] > 0.0

            guard = live_fed["guard"]
            assert isinstance(guard, dict)
            assert {"median_norm", "mad_sigma", "soft_threshold", "reject_threshold", "accepted_samples"}.issubset(guard)
            assert guard["accepted_samples"] >= 2
            if guard["median_norm"] is not None:
                assert guard["median_norm"] > 0.0

            recent_kinds = {ev.get("kind") for ev in live_fed["recent_events"]}
            assert "worker_joined" in recent_kinds
            assert "sync_merged" in recent_kinds

            # GET /api/v1/runs/{id}/metrics/catalog includes all 18 federated scalar metrics
            cat_resp = client.get(f"/api/v1/runs/{run_id}/metrics/catalog")
            assert cat_resp.status_code == 200
            cat_metrics = cat_resp.json()["metrics"]
            for metric_name in FEDERATED_METRICS:
                assert metric_name in cat_metrics, f"Missing {metric_name} from live catalog"

            # Release Master to run cleanly to completion.
            live_inspected.set()

            master_thread.join(timeout=20.0)
            t_cli.join(timeout=15.0)
            t_api.join(timeout=15.0)
            assert not master_thread.is_alive(), "Master thread did not finish cleanly"
            assert not t_cli.is_alive(), "CLI worker thread did not finish cleanly"
            assert not t_api.is_alive(), "API worker thread did not finish cleanly"

            assert not master_errors, f"Master error: {master_errors[0]!r}"
            assert not cli_errors, f"CLI join error: {cli_errors[0]!r}"
            assert not api_errors, f"API join error: {api_errors[0]!r}"

            assert master_result and master_result[0]["status"] == "complete"
            assert cli_exit_codes == [0]
            assert len(cli_receipts) == 1
            assert cli_receipts[0]["label"] == "cli-e2e-worker"
            assert cli_receipts[0]["sync_count"] >= 1
            assert len(api_receipts) == 1
            assert api_receipts[0]["label"] == "api-e2e-worker"
            assert api_receipts[0]["sync_count"] >= 1

            # --- POST-COMPLETION Observatory & artifact assertions ---
            # Wait briefly for Observatory background poll to observe terminal manifest/events.
            deadline = time.monotonic() + 5.0
            final_run = None
            while time.monotonic() < deadline:
                cand = client.get(f"/api/v1/runs/{run_id}").json()
                final_run = cand
                if cand.get("status") == "complete":
                    break
                time.sleep(0.05)
            assert final_run is not None and final_run["status"] == "complete"
            # Completed swarm preserves "(swarm)" topology even after workers deregister.
            assert "(swarm)" in final_run["topology"]["label"]
            assert final_run["federated"]["phase"] == "stopped"
            assert final_run["federated"]["syncs"] >= 2
            assert final_run["federated"]["effective_steps"] >= 40

            final_fed = client.get(f"/api/v1/runs/{run_id}/federated").json()
            assert final_fed["schema_version"] == 2
            assert final_fed["phase"] == "stopped"
            assert final_fed["tls_pin"] == tls_pin
            assert final_fed["summary"]["total_workers"] == 2
            assert final_fed["guard"]["accepted_samples"] >= 2
            assert final_fed["guard"]["median_norm"] is not None and final_fed["guard"]["median_norm"] > 0.0

            # summary.json persisted federated section cleanly
            summary_doc = json.loads((master_dir / "summary.json").read_text(encoding="utf-8"))
            assert isinstance(summary_doc.get("federated"), dict)
            assert summary_doc["federated"]["syncs"] >= 2
            assert summary_doc["federated"]["tls_pin"] == tls_pin

            # GET /api/v1/runs/{id}/events exposes discrete event="federated" rows AND
            # scalar federated/* series on train events.
            events_resp = client.get(f"/api/v1/runs/{run_id}/events?limit=500")
            assert events_resp.status_code == 200
            api_events = events_resp.json()["events"]
            fed_events = [e for e in api_events if e.get("event") == "federated"]
            fed_kinds = {e.get("kind") for e in fed_events}
            assert "worker_joined" in fed_kinds
            assert "sync_merged" in fed_kinds
            sync_ev = next(e for e in fed_events if e.get("kind") == "sync_merged")
            assert isinstance(sync_ev.get("worker_id"), int)
            assert sync_ev.get("worker_label") in {"cli-e2e-worker", "api-e2e-worker"}
            assert isinstance(sync_ev.get("delta_norm"), (int, float)) and sync_ev["delta_norm"] > 0.0
            assert isinstance(sync_ev.get("effective_steps"), int) and sync_ev["effective_steps"] >= 2

            train_events = [e for e in api_events if e.get("event") == "train"]
            assert len(train_events) >= 2
            scalar_keys_seen: set[str] = set()
            max_eff_steps = 0
            max_syncs = 0
            max_delta_norm = 0.0
            for te in train_events:
                metrics_map = te.get("metrics") or {}
                for k, v in metrics_map.items():
                    if k.startswith("federated/"):
                        scalar_keys_seen.add(k)
                        if k == "federated/effective_steps":
                            max_eff_steps = max(max_eff_steps, int(v))
                        elif k == "federated/syncs":
                            max_syncs = max(max_syncs, int(v))
                        elif k == "federated/delta_norm":
                            max_delta_norm = max(max_delta_norm, float(v))
            assert set(FEDERATED_METRICS).issubset(scalar_keys_seen), (
                f"Missing federated scalar series in train events: "
                f"{set(FEDERATED_METRICS) - scalar_keys_seen}"
            )
            assert max_eff_steps >= 40
            assert max_syncs >= 2
            assert max_delta_norm > 0.0

            # Verify raw events.jsonl on disk agrees with API.
            disk_lines = [
                json.loads(line)
                for line in (master_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert any(r.get("event") == "federated" and r.get("kind") == "worker_joined" for r in disk_lines)
            assert any(r.get("event") == "federated" and r.get("kind") == "sync_merged" for r in disk_lines)
    finally:
        both_workers_registered.set()
        live_inspected.set()
        master_thread.join(timeout=10.0)
        t_cli.join(timeout=10.0)
        t_api.join(timeout=10.0)
