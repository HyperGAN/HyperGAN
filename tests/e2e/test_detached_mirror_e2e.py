"""Comprehensive end-to-end integration tests for HyperGAN Detached Remote Mirror.

Exercises the full integrated stack end-to-end without mocks:
- Master `hypergan.train` / `hypergan.resume` / `LocalFederatedLauncher`
- `MirrorPublisher` (dual-lane telemetry + async chunked artifacts)
- `MirrorServer` (`RunRecorder` + Starlette/Uvicorn + lease reaper + Projector)
- `MirrorFollower` (3-tier `--from` pull/follow + Range resume + command forwarding)
- Web Observatory (`/api/v1/runs*`, `/events`, `/artifacts`, `/federated`, SSE, controls)
- CLI (`hypergan mirror --help`, `hypergan train --help`, `hypergan train --mirror ...`)
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Any

import httpx
import pytest

import hypergan as hg
from hypergan import inspection
from hypergan.federated.config import FederatedConfig
from hypergan.federated.local import run_federated_local
from hypergan.mirror import (
    MIRROR_CERT_PIN_ENV,
    MIRROR_ROOT_MARKER,
    MIRROR_STATE_FILE,
    MIRROR_TOKEN_ENV,
    MIRROR_URL_ENV,
    MirrorServer,
    MirrorServerConfig,
)
from hypergan.mirror.server import _EmbeddedUvicornServer, _bind_tcp_socket
from hypergan.run_state import validate_event_boundary
from hypergan.toml_writer import dumps as toml_dumps
from hypergan.web_server import create_app as create_observatory_app
from hypergan.web_session import LocalSession
from tests.e2e.harness_v2 import create_synthetic_image_folder

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = str(REPO_ROOT / "src")

_CLUSTER_ENV_KEYS = (
    "SLURM_NNODES",
    "SLURM_NODEID",
    "NNODES",
    "NODE_RANK",
    "GROUP_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
)


def _wait_until(predicate, *, timeout: float = 15.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tiny_image_config(
    data_dir: Path,
    *,
    steps: int = 12,
    batch_size: int = 4,
    with_eval: bool = False,
) -> dict[str, Any]:
    """Minimal deterministic 8x8 RGB CPU config with fast PNG previews and optional interval eval."""
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "name": "e2e/mirror-image",
        "defaults": "particlegan",
        "data": {
            "factory": "image_folder",
            "args": {
                "root": str(data_dir),
                "height": 8,
                "width": 8,
                "mode": "RGB",
                "resize": "none",
                "workers": 0,
                "manifest_cache": False,
            },
        },
        "components": {
            "generator": {
                "factory": "hndl",
                "inputs": {"x": "latent"},
                "args": {
                    "input_shape": ["B", 4],
                    "output_shape": ["B", 3, 8, 8],
                    "source": "linear(192)\nreshape(3, 8, 8)\ntanh()\n",
                },
            },
            "discriminator": {
                "factory": "hndl",
                "inputs": {"x": "candidate"},
                "args": {
                    "input_shape": ["B", 3, 8, 8],
                    "output_shape": ["B", 1],
                    "source": "flatten()\nlinear(16)\nleaky_relu(0.2)\nlinear()\n",
                },
            },
        },
        "prior": {"kind": "particles", "args": {"num_particles": 16, "z_dim": 4}},
        "optimizer": {"lr": 0.0006},
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "seed": 42,
            "device": "cpu",
            "precision": "float32",
            "ema": 0.99,
            "lr_anneal_start": 0.6,
            "lr_floor": 1.0,
        },
        "metrics": {"every_steps": 1},
        "sampling": {"count": 4, "seed": 7},
    }
    if with_eval:
        cfg["metrics"]["custom"] = {
            "color_dist": {
                "factory": "hypergan.metric_examples:ColorMomentDistance",
                "mode": "snapshot",
                "trigger": "interval",
                "every_steps": 6,
                "execution_mode": "pause",
                "inputs": {
                    "generated": "evaluation.generated",
                    "reference": "evaluation.reference",
                },
                "evaluation": {
                    "device": "cpu",
                    "sample_count": 4,
                    "batch_size": 4,
                    "seed": 5,
                    "data": {
                        "factory": "image_folder",
                        "args": {
                            "root": str(data_dir),
                            "height": 8,
                            "width": 8,
                            "mode": "RGB",
                            "resize": "none",
                            "shuffle": False,
                            "workers": 0,
                            "manifest_cache": False,
                        },
                    },
                },
            }
        }
    return cfg


def _tiny_mlp_config(*, steps: int = 16, batch_size: int = 8) -> dict[str, Any]:
    """Minimal deterministic 2D gaussian-grid CPU config for fast federated/resilience/CLI tests."""
    return {
        "schema_version": 1,
        "name": "e2e/mirror-mlp",
        "defaults": "particlegan",
        "data": {"factory": "gaussian_grid", "args": {"side": 4, "noise": 0.02}},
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
        "prior": {"kind": "particles", "args": {"num_particles": 32, "z_dim": 4}},
        "optimizer": {"lr": 0.0006},
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "seed": 42,
            "device": "cpu",
            "precision": "float32",
            "ema": 0.99,
            "lr_anneal_start": 0.6,
            "lr_floor": 1.0,
        },
        "metrics": {"every_steps": 1},
        "sampling": {"count": 16, "seed": 7},
    }


@contextmanager
def _standalone_observatory(runs_root: Path):
    """Run an independent loopback Web Observatory watching ``runs_root``."""
    runs_root.mkdir(parents=True, exist_ok=True)
    listener = _bind_tcp_socket("127.0.0.1", 0)
    bound_port = listener.getsockname()[1]
    session = LocalSession(bound_port, host="127.0.0.1", auth="none")
    app = create_observatory_app(runs_root, session, poll_seconds=0.1)
    runner = _EmbeddedUvicornServer(
        app,
        listener,
        host="127.0.0.1",
        port=bound_port,
        name="e2e-standalone-observatory",
    )
    runner.start()
    try:
        yield session.origin
    finally:
        runner.stop(timeout=5.0)


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate HyperGAN state, cache, mirror env vars, and cluster env vars."""
    state_dir = tmp_path / "hypergan_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = tmp_path / "hypergan_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    for key in (*_CLUSTER_ENV_KEYS, MIRROR_TOKEN_ENV, MIRROR_URL_ENV, MIRROR_CERT_PIN_ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HYPERGAN_HOME", str(state_dir))
    monkeypatch.setenv("HYPERGAN_STATE_DIR", str(state_dir))
    monkeypatch.setenv("HYPERGAN_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("HYPERGAN_QUEUE_FILE", str(state_dir / "queue.json"))
    monkeypatch.setenv("HYPERGAN_NO_SERVER", "1")
    return state_dir


# ===========================================================================
# Scenario 1: 2-Tier Detached Master -> Mirror + Live Observatory + Local Resume
# ===========================================================================


def test_e2e_two_tier_train_live_observatory_and_local_resume(tmp_path: Path, isolated_env: Path) -> None:
    data_dir = create_synthetic_image_folder(tmp_path / "dataset", count=8, resolution=8)
    master_run_dir = tmp_path / "remote_master" / "run-2tier"
    mirror_root = tmp_path / "local_mirror_runs"
    token = "e2e-two-tier-secret-token"

    cfg = _tiny_image_config(data_dir, steps=12, batch_size=4, with_eval=True)
    model = hg.from_dict(cfg)

    server_cfg = MirrorServerConfig(
        root=str(mirror_root),
        host="127.0.0.1",
        port=0,
        auth="token",
        token=token,
        view=True,
        view_host="127.0.0.1",
        view_port=0,
        view_auth="none",
        project=True,
    )

    step6_reached = threading.Event()
    release_master = threading.Event()
    train_holder: dict[str, Any] = {}

    def _on_event(ev: dict[str, Any]) -> None:
        if ev.get("event") == "train" and ev.get("step") == 6:
            step6_reached.set()
            release_master.wait(timeout=20.0)

    server = MirrorServer(server_cfg)
    train_thread: threading.Thread | None = None
    try:
        server.start()
        assert server.url is not None and server.view_url is not None
        assert (mirror_root / MIRROR_ROOT_MARKER).is_file()

        # Empty mirror root serves multi-run dashboard mode immediately.
        initial_runs = httpx.get(f"{server.view_url}/api/v1/runs", timeout=5.0)
        assert initial_runs.status_code == 200
        assert initial_runs.json() == []

        def _run_master() -> None:
            try:
                train_holder["run"] = hg.train(
                    model,
                    run_dir=master_run_dir,
                    checkpoint_every=6,
                    preview_every=4,
                    mirror=server.url,
                    mirror_token=token,
                    mirror_checkpoints="latest",
                    mirror_drain_timeout=10.0,
                    on_event=_on_event,
                )
            except BaseException as exc:
                train_holder["error"] = exc
            finally:
                step6_reached.set()

        train_thread = threading.Thread(target=_run_master, name="e2e-master-2tier", daemon=True)
        train_thread.start()

        assert step6_reached.wait(timeout=20.0), "Master did not reach step 6"
        assert "error" not in train_holder, f"Master training failed early: {train_holder.get('error')!r}"

        # Verify live Observatory sees the mirrored run WHILE Master is actively training!
        live_run_id: str | None = None

        def _mirror_is_live() -> bool:
            nonlocal live_run_id
            resp = httpx.get(f"{server.view_url}/api/v1/runs", timeout=5.0)
            if resp.status_code != 200:
                return False
            rows = resp.json()
            if not rows:
                return False
            row = rows[0]
            mirror_meta = row.get("mirror") or {}
            if mirror_meta.get("state") == "live" and mirror_meta.get("connected") is True and row.get("active") is True:
                live_run_id = row["run_id"]
                return True
            return False

        assert _wait_until(_mirror_is_live, timeout=10.0), "Observatory never saw mirrored run become live"
        assert live_run_id is not None

        # Inspect /api/v1/runs/{id} and /events while live.
        live_detail = httpx.get(f"{server.view_url}/api/v1/runs/{live_run_id}", timeout=5.0).json()
        assert live_detail["active"] is True
        assert live_detail["mirror"]["state"] == "live"
        assert live_detail["mirror"]["connected"] is True
        assert live_detail["mirror"]["remote_host"]

        assert _wait_until(
            lambda: any(
                e.get("event") == "train" and (e.get("metrics") or {})
                for e in httpx.get(
                    f"{server.view_url}/api/v1/runs/{live_run_id}/events",
                    params={"limit": "100"},
                    timeout=5.0,
                ).json().get("events", [])
            ),
            timeout=10.0,
        ), "Observatory /events did not stream live training metrics"

        # Stream live SSE while releasing Master to train steps 7..12 and finish!
        async def _observe_live_sse_to_finish() -> list[tuple[str, dict[str, Any]]]:
            seen: list[tuple[str, dict[str, Any]]] = []
            async with httpx.AsyncClient(base_url=server.view_url, timeout=20.0) as client:
                async with client.stream(
                    "GET",
                    f"/api/v1/runs/{live_run_id}/stream",
                    params={"stream_id": "*", "frames": "1"},
                ) as resp:
                    assert resp.status_code == 200
                    release_master.set()
                    ev_name: str | None = None
                    async for line in resp.aiter_lines():
                        if line.startswith("event: "):
                            ev_name = line[7:].strip()
                        elif line.startswith("data: ") and ev_name:
                            payload = json.loads(line[6:])
                            seen.append((ev_name, payload))
                            ev_name = None
                            if any(
                                name == "metadata"
                                and (p.get("run", {}).get("mirror") or {}).get("state") == "finished"
                                for name, p in seen
                            ):
                                return seen
            return seen

        sse_events = asyncio.run(asyncio.wait_for(_observe_live_sse_to_finish(), timeout=20.0))
        assert any(name in ("events", "frames", "ready", "metadata") for name, _ in sse_events)
        assert any(
            name == "metadata" and (p.get("run", {}).get("mirror") or {}).get("state") == "finished"
            for name, p in sse_events
        ), f"SSE did not observe mirror finished transition: {[n for n, _ in sse_events]}"

        train_thread.join(timeout=20.0)
        assert not train_thread.is_alive(), "Master training thread did not finish"
        assert "error" not in train_holder, f"Master training failed: {train_holder.get('error')!r}"
        master_run = train_holder["run"]
        assert master_run.manifest["steps"] == 12
        assert master_run.manifest["status"] == "complete"
        run_id = master_run.manifest["run_id"]
        assert run_id == live_run_id

        # Verify final Observatory endpoints: /runs, /runs/{id}, /events, /artifacts, /views.
        runs_after = httpx.get(f"{server.view_url}/api/v1/runs", timeout=5.0).json()
        assert len(runs_after) == 1
        assert runs_after[0]["run_id"] == run_id
        assert runs_after[0]["active"] is False
        assert runs_after[0]["status"] == "complete"
        assert runs_after[0]["mirror"]["state"] == "finished"
        assert runs_after[0]["mirror"]["checkpoints_mirrored"] >= 1

        detail_after = httpx.get(f"{server.view_url}/api/v1/runs/{run_id}", timeout=5.0).json()
        assert detail_after["mirror"]["state"] == "finished"
        assert detail_after["mirror"]["connected"] is False
        assert detail_after["mirror"]["remote_host"]
        assert detail_after["mirror"]["checkpoints_mirrored"] >= 1

        events_after = httpx.get(
            f"{server.view_url}/api/v1/runs/{run_id}/events",
            params={"limit": "200"},
            timeout=5.0,
        ).json()
        train_steps = [e["step"] for e in events_after["events"] if e.get("event") == "train"]
        assert 1 in train_steps and 12 in train_steps
        assert any(e.get("event") == "complete" for e in events_after["events"])

        # Preview PNG artifacts indexed and readable via Observatory!
        artifacts_resp = httpx.get(f"{server.view_url}/api/v1/runs/{run_id}/artifacts", timeout=5.0)
        assert artifacts_resp.status_code == 200
        artifacts_payload = artifacts_resp.json()
        artifact_map = artifacts_payload.get("artifacts", {})
        assert isinstance(artifact_map, dict)
        png_artifacts = [
            (art_id, meta)
            for art_id, meta in artifact_map.items()
            if isinstance(meta, dict)
            and meta.get("media_type") == "image/png"
            and meta.get("status") != "unavailable"
        ]
        assert png_artifacts, f"Expected mirrored PNG preview artifacts, got: {artifacts_payload}"
        png_id = png_artifacts[0][0]
        png_resp = httpx.get(
            f"{server.view_url}/api/v1/runs/{run_id}/artifacts/{png_id}",
            timeout=5.0,
        )
        assert png_resp.status_code == 200
        assert png_resp.headers["content-type"].startswith("image/png")
        assert png_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

        # FoldLiteDB projection is available on mirrored run.
        assert _wait_until(
            lambda: httpx.get(f"{server.view_url}/api/v1/runs/{run_id}/views", timeout=5.0).json().get("status")
            == "available",
            timeout=5.0,
        ), "FoldLiteDB projection not available for mirrored run"

        # Byte-exact events.jsonl & validate_event_boundary on mirrored checkpoint!
        mirrored_dir = mirror_root / run_id
        assert (mirrored_dir / "events.jsonl").read_bytes() == (master_run_dir / "events.jsonl").read_bytes()

        latest_ptr = json.loads((mirrored_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        assert latest_ptr["step"] == 12
        mirrored_ckpt_manifest = json.loads(
            (mirrored_dir / "checkpoints" / latest_ptr["checkpoint"] / "manifest.json").read_text(encoding="utf-8")
        )
        validate_event_boundary(mirrored_dir, mirrored_ckpt_manifest)

        # Interval evaluation mirrored cleanly!
        mirrored_evals = hg.evaluations(mirrored_dir)
        assert "color_dist" in mirrored_evals and len(mirrored_evals["color_dist"]) >= 1
        eval_streams = list((mirrored_dir / "metrics" / "evaluations").glob("*/stream.json"))
        assert eval_streams, "Expected mirrored evaluation stream.json"

        # Secret hygiene: token never persisted in mirrored files.
        for fname in (MIRROR_STATE_FILE, "manifest.json", ".run.lock"):
            fpath = mirrored_dir / fname
            if fpath.is_file():
                content = (
                    inspection._read_lock_bytes(fpath).decode("utf-8")
                    if fname == ".run.lock"
                    else fpath.read_text(encoding="utf-8")
                )
                assert token not in content
    finally:
        release_master.set()
        if train_thread is not None and train_thread.is_alive():
            train_thread.join(timeout=10.0)
        server.stop()

    # Local resume directly against the locally mirrored run directory!
    # Also assert check_run_active() reports the local resume as active even though
    # mirror.json ("finished") remains on disk (cross-slice .run.lock mirrored=false fix).
    mirrored_dir = mirror_root / run_id
    active_during_local_resume: list[tuple[bool, int | None]] = []

    def _check_active_on_resume(ev: dict[str, Any]) -> None:
        if ev.get("event") == "train" and not active_during_local_resume:
            active_during_local_resume.append(inspection.check_run_active(mirrored_dir))

    resumed = hg.resume(
        mirrored_dir,
        steps=16,
        checkpoint_every=4,
        preview_every=0,
        on_event=_check_active_on_resume,
    )
    assert active_during_local_resume and active_during_local_resume[0][0] is True, (
        f"Locally resumed mirrored run must report active: {active_during_local_resume}"
    )
    assert inspection.check_run_active(mirrored_dir) == (False, None)
    assert resumed.manifest["status"] == "complete"
    assert resumed.manifest["steps"] == 16
    assert resumed.manifest["run_id"] == run_id

    resumed_latest = json.loads((mirrored_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
    assert resumed_latest["step"] == 16
    resumed_ckpt_manifest = json.loads(
        (mirrored_dir / "checkpoints" / resumed_latest["checkpoint"] / "manifest.json").read_text(encoding="utf-8")
    )
    validate_event_boundary(mirrored_dir, resumed_ckpt_manifest)
    resumed_attempts = [p for p in (mirrored_dir / "attempts").iterdir() if p.is_dir()]
    assert len(resumed_attempts) >= 2


# ===========================================================================
# Scenario 2: 3-Tier Relay (`Master -> Upstream -> Downstream --from + View`) + Controls
# ===========================================================================


def test_e2e_three_tier_relay_and_control_command_roundtrip(tmp_path: Path, isolated_env: Path) -> None:
    data_dir = create_synthetic_image_folder(tmp_path / "dataset_3tier", count=8, resolution=8)
    master_run_dir = tmp_path / "master_3tier"
    upstream_root = tmp_path / "upstream_vps_runs"
    downstream_root = tmp_path / "downstream_laptop_runs"
    upstream_token = "e2e-upstream-vps-token"

    # Enough steps with gentle pacing after step 4 so Master remains live while
    # Downstream discovers it, requests a checkpoint, and requests graceful stop!
    cfg = _tiny_image_config(data_dir, steps=400, batch_size=4, with_eval=False)
    model = hg.from_dict(cfg)

    upstream = MirrorServer(
        MirrorServerConfig(
            root=str(upstream_root),
            host="127.0.0.1",
            port=0,
            auth="token",
            token=upstream_token,
            project=False,
        )
    )
    downstream: MirrorServer | None = None
    train_thread: threading.Thread | None = None
    stop_pacing = threading.Event()
    train_holder: dict[str, Any] = {}

    def _paced_on_event(ev: dict[str, Any]) -> None:
        if ev.get("event") == "train" and int(ev.get("step") or 0) >= 4 and not stop_pacing.is_set():
            stop_pacing.wait(timeout=0.06)

    try:
        upstream.start()
        assert upstream.url is not None

        downstream = MirrorServer(
            MirrorServerConfig(
                root=str(downstream_root),
                host="127.0.0.1",
                port=0,
                auth="none",
                token=upstream_token,
                source_url=upstream.url,
                view=True,
                view_host="127.0.0.1",
                view_port=0,
                view_auth="none",
                checkpoints="latest",
                project=True,
            )
        )
        downstream.start()
        assert downstream.view_url is not None

        def _run_master() -> None:
            try:
                train_holder["run"] = hg.train(
                    model,
                    run_dir=master_run_dir,
                    checkpoint_every=100,
                    preview_every=4,
                    mirror=upstream.url,
                    mirror_token=upstream_token,
                    mirror_checkpoints="latest",
                    mirror_drain_timeout=10.0,
                    on_event=_paced_on_event,
                )
            except BaseException as exc:
                train_holder["error"] = exc

        train_thread = threading.Thread(target=_run_master, name="e2e-master-3tier", daemon=True)
        train_thread.start()

        # Wait for Downstream Observatory to discover the live mirrored run via Upstream!
        run_id: str | None = None

        def _downstream_sees_live_run() -> bool:
            nonlocal run_id
            assert downstream is not None and downstream.view_url is not None
            resp = httpx.get(f"{downstream.view_url}/api/v1/runs", timeout=5.0)
            if resp.status_code != 200:
                return False
            rows = resp.json()
            if not rows:
                return False
            row = rows[0]
            if row.get("active") is True and (row.get("mirror") or {}).get("state") == "live":
                run_id = row["run_id"]
                return True
            return False

        assert _wait_until(_downstream_sees_live_run, timeout=15.0), (
            "Downstream MirrorServer (--from + --view) did not discover live run"
        )
        assert run_id is not None

        # Wait until manifest.json on Downstream is past initializing (step >= 1, attempt_id set).
        def _downstream_ready_for_controls() -> bool:
            assert "error" not in train_holder, f"Master failed early: {train_holder.get('error')!r}"
            pub = httpx.get(f"{downstream.view_url}/api/v1/runs/{run_id}", timeout=5.0).json()
            raw_steps = pub.get("steps")
            if raw_steps is None:
                raw_steps = pub.get("step")
            return (
                pub.get("active") is True
                and pub.get("status") == "running"
                and isinstance(pub.get("attempt_id"), str)
                and int(raw_steps or 0) >= 1
            )

        assert _wait_until(_downstream_ready_for_controls, timeout=15.0), (
            "Downstream run did not reach active step >= 1 ready for controls"
        )

        # 1. Forward `checkpoint` command: Downstream Observatory -> Downstream Mirror -> Upstream Mirror -> Master -> Receipt!
        ckpt_post = httpx.post(
            f"{downstream.view_url}/api/v1/runs/{run_id}/checkpoint",
            json={},
            timeout=5.0,
        )
        assert ckpt_post.status_code == 200, ckpt_post.text
        ckpt_payload = ckpt_post.json()
        assert ckpt_payload["ok"] is True
        ckpt_req_id = ckpt_payload["request_id"]

        ckpt_receipt: dict[str, Any] = {}

        def _ckpt_receipt_succeeded() -> bool:
            nonlocal ckpt_receipt
            r = httpx.get(
                f"{downstream.view_url}/api/v1/runs/{run_id}/requests/{ckpt_req_id}",
                timeout=5.0,
            )
            if r.status_code == 200:
                body = r.json()
                if body.get("status") == "succeeded":
                    ckpt_receipt = body
                    return True
            return False

        assert _wait_until(_ckpt_receipt_succeeded, timeout=15.0), (
            "3-tier checkpoint control receipt did not propagate back to Downstream Observatory"
        )
        assert isinstance(ckpt_receipt.get("step"), int) and ckpt_receipt["step"] >= 1
        assert ckpt_receipt.get("checkpoint_path")

        # 2. Forward `stop` command all the way from Downstream Observatory -> Master -> Receipt!
        stop_post = httpx.post(
            f"{downstream.view_url}/api/v1/runs/{run_id}/stop",
            json={},
            timeout=5.0,
        )
        assert stop_post.status_code == 200, stop_post.text
        stop_payload = stop_post.json()
        assert stop_payload["ok"] is True
        assert stop_payload["remote"] is True
        assert stop_payload["signaled"] is False
        stop_req_id = stop_payload["request_id"]

        # Master must exit gracefully well before step 400 due to the forwarded stop command.
        train_thread.join(timeout=20.0)
        assert not train_thread.is_alive(), "Master did not stop in response to 3-tier stop command"
        assert "error" not in train_holder, f"Master raised error: {train_holder.get('error')!r}"
        master_run = train_holder["run"]
        assert master_run.manifest["status"] == "stopped"
        assert master_run.manifest["stop_reason"] == "stop_request"
        assert master_run.manifest["steps"] < 400

        # Wait for stop receipt + finished state + checkpoint to settle on Downstream!
        def _downstream_finished_and_receipted() -> bool:
            pub = httpx.get(f"{downstream.view_url}/api/v1/runs/{run_id}", timeout=5.0).json()
            if (pub.get("mirror") or {}).get("state") != "finished":
                return False
            rec = httpx.get(
                f"{downstream.view_url}/api/v1/runs/{run_id}/requests/{stop_req_id}",
                timeout=5.0,
            )
            if rec.status_code != 200 or rec.json().get("status") != "succeeded":
                return False
            return (downstream_root / run_id / "checkpoints" / "latest.json").is_file()

        assert _wait_until(_downstream_finished_and_receipted, timeout=15.0), (
            "Downstream Mirror did not receive stop receipt, checkpoint, and finished state"
        )

        # Byte-exact events.jsonl across all 3 tiers!
        master_events = (master_run_dir / "events.jsonl").read_bytes()
        upstream_events = (upstream_root / run_id / "events.jsonl").read_bytes()
        downstream_events = (downstream_root / run_id / "events.jsonl").read_bytes()
        assert upstream_events == master_events
        assert downstream_events == master_events

        # Downstream checkpoint passes validate_event_boundary()!
        ds_dir = downstream_root / run_id
        ds_latest = json.loads((ds_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        ds_ckpt_manifest = json.loads(
            (ds_dir / "checkpoints" / ds_latest["checkpoint"] / "manifest.json").read_text(encoding="utf-8")
        )
        validate_event_boundary(ds_dir, ds_ckpt_manifest)

        # Downstream manifest paths are rewritten to Downstream's own local directory (not stale Upstream paths)!
        ds_manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
        assert ds_manifest["run_dir"] == str(ds_dir.resolve())
        assert ds_manifest["checkpoint_path"].startswith(str(ds_dir.resolve()))

        # Downstream Observatory serves PNG previews and projected views cleanly!
        ds_artifacts = httpx.get(f"{downstream.view_url}/api/v1/runs/{run_id}/artifacts", timeout=5.0).json()
        ds_artifact_map = ds_artifacts.get("artifacts", {})
        assert isinstance(ds_artifact_map, dict)
        ds_pngs = [
            (art_id, meta)
            for art_id, meta in ds_artifact_map.items()
            if isinstance(meta, dict)
            and meta.get("media_type") == "image/png"
            and meta.get("status") != "unavailable"
        ]
        assert ds_pngs, f"Expected preview PNGs on Downstream Observatory, got: {ds_artifacts}"
        assert httpx.get(
            f"{downstream.view_url}/api/v1/runs/{run_id}/artifacts/{ds_pngs[0][0]}",
            timeout=5.0,
        ).content.startswith(b"\x89PNG\r\n\x1a\n")

        assert _wait_until(
            lambda: httpx.get(f"{downstream.view_url}/api/v1/runs/{run_id}/views", timeout=5.0).json().get("status")
            == "available",
            timeout=5.0,
        )
    finally:
        stop_pacing.set()
        if train_thread is not None and train_thread.is_alive():
            train_thread.join(timeout=10.0)
        if downstream is not None:
            downstream.stop()
        upstream.stop()


# ===========================================================================
# Scenario 3: Federated Master + Mirror (`LocalFederatedLauncher`)
# ===========================================================================


def test_e2e_federated_master_mirror_and_worker_secret_isolation(
    tmp_path: Path,
    isolated_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mirror_root = tmp_path / "fed_mirror_runs"
    fed_run_dir = tmp_path / "fed_master_run"
    mirror_token = "e2e-federated-mirror-secret-only-master"

    server = MirrorServer(
        MirrorServerConfig(
            root=str(mirror_root),
            host="127.0.0.1",
            port=0,
            auth="token",
            token=mirror_token,
            view=True,
            view_host="127.0.0.1",
            view_port=0,
            view_auth="none",
            project=True,
        )
    )

    monkeypatch.setenv(MIRROR_TOKEN_ENV, mirror_token)

    try:
        server.start()
        assert server.url is not None and server.view_url is not None

        # Enough warmup/active steps so the isolated worker subprocess completes
        # Python+Torch import, joins over loopback, and syncs >= 1 round with Master.
        fed_model_cfg = _tiny_mlp_config(steps=320, batch_size=8)
        result = run_federated_local(
            fed_model_cfg,
            fed_run_dir,
            federated_config=FederatedConfig(
                role="local",
                islands=("cpu", "cpu"),
                tls="off",
                warmup_steps=140,
                sync_every_steps=4,
                cooldown_steps=2,
                fail_on_worker_error=True,
            ),
            checkpoint_every=160,
            preview_every=0,
            mirror=server.url,
        )

        assert result["status"] == "complete"
        assert result["local_federated"]["master_returncode"] == 0
        assert result["local_federated"]["worker_returncodes"] == [0]
        assert result["federated"]["syncs"] >= 1
        run_id = result["run_id"]

        # Verify Mirror received ONLY the master run (worker never talked to Mirror).
        mirrored_runs = server.recorder.list_runs()
        assert [r["run_id"] for r in mirrored_runs] == [run_id]

        mirrored_dir = mirror_root / run_id
        assert (mirrored_dir / "federated.json").is_file()
        mirrored_fed = json.loads((mirrored_dir / "federated.json").read_text(encoding="utf-8"))
        assert mirrored_fed.get("syncs", 0) >= 1 or (mirrored_fed.get("summary") or {}).get("syncs", 0) >= 1

        # Observatory /federated endpoint serves mirrored federated state cleanly!
        fed_api = httpx.get(f"{server.view_url}/api/v1/runs/{run_id}/federated", timeout=5.0)
        assert fed_api.status_code == 200, fed_api.text

        # Byte-exact events.jsonl with federated/* metrics present!
        master_events = (fed_run_dir / "events.jsonl").read_bytes()
        mirrored_events = (mirrored_dir / "events.jsonl").read_bytes()
        assert mirrored_events == master_events

        fed_metric_keys: set[str] = set()
        for line in mirrored_events.decode("utf-8").splitlines():
            row = json.loads(line)
            for key in (row.get("metrics") or {}):
                if key.startswith("federated/"):
                    fed_metric_keys.add(key)
        assert "federated/syncs" in fed_metric_keys
        assert "federated/effective_steps" in fed_metric_keys

        # Mirrored checkpoint artifacts & event boundary valid!
        latest_ptr = json.loads((mirrored_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        ckpt_dir = mirrored_dir / "checkpoints" / latest_ptr["checkpoint"]
        assert (ckpt_dir / "state.pt").is_file()
        assert (ckpt_dir / "federated_state.json").is_file()
        ckpt_manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
        validate_event_boundary(mirrored_dir, ckpt_manifest)

        # Secret hygiene & worker isolation:
        # 1. master.json carries non-secret mirror URL, never the bearer token.
        master_spec_text = (fed_run_dir / ".federated-launch" / "master.json").read_text(encoding="utf-8")
        master_spec = json.loads(master_spec_text)
        assert master_spec["mirror"]["url"] == server.url
        assert mirror_token not in master_spec_text

        # 2. worker-1.json has NO mirror config and NEVER contains the mirror token.
        worker_spec_text = (fed_run_dir / ".federated-launch" / "worker-1.json").read_text(encoding="utf-8")
        worker_spec = json.loads(worker_spec_text)
        assert "mirror" not in worker_spec
        assert mirror_token not in worker_spec_text
        assert server.url not in worker_spec_text

        # 3. Worker log never references mirror URL or token, and mirrored mirror.json is secret-free.
        worker_log = (fed_run_dir / "federated-workers" / "worker-1" / "worker.log").read_text(encoding="utf-8")
        assert mirror_token not in worker_log
        assert server.url not in worker_log
        assert mirror_token not in (mirrored_dir / MIRROR_STATE_FILE).read_text(encoding="utf-8")
    finally:
        server.stop()


# ===========================================================================
# Scenario 4: Disconnect / Reconnect Resilience + Observatory State Transitions
# ===========================================================================


def test_e2e_disconnect_reconnect_resilience_and_observatory_states(
    tmp_path: Path,
    isolated_env: Path,
) -> None:
    master_run_dir = tmp_path / "master_resilience"
    mirror_root = tmp_path / "mirror_resilience"
    token = "e2e-reconnect-secret"
    mirror_port = _find_free_loopback_port()
    mirror_url = f"http://127.0.0.1:{mirror_port}"

    cfg = _tiny_mlp_config(steps=28, batch_size=8)
    model = hg.from_dict(cfg)

    reached_step8 = threading.Event()
    gate_after_live = threading.Event()
    reached_step16 = threading.Event()
    gate_after_down = threading.Event()
    reached_step22 = threading.Event()
    gate_after_reconnected = threading.Event()
    step_times_while_down: list[float] = []
    train_holder: dict[str, Any] = {}
    last_step_t = [0.0]

    def _on_event(ev: dict[str, Any]) -> None:
        if ev.get("event") != "train":
            return
        step = int(ev.get("step") or 0)
        now = time.monotonic()
        if 9 <= step <= 16 and last_step_t[0] > 0.0:
            step_times_while_down.append(now - last_step_t[0])
        last_step_t[0] = now

        if step == 8:
            reached_step8.set()
            gate_after_live.wait(timeout=20.0)
            last_step_t[0] = time.monotonic()
        elif step == 16:
            reached_step16.set()
            gate_after_down.wait(timeout=20.0)
        elif step == 22:
            reached_step22.set()
            gate_after_reconnected.wait(timeout=20.0)

    def _make_server() -> MirrorServer:
        return MirrorServer(
            MirrorServerConfig(
                root=str(mirror_root),
                host="127.0.0.1",
                port=mirror_port,
                auth="token",
                token=token,
                lease_seconds=2.0,
                project=True,
            )
        )

    server1 = _make_server()
    server2: MirrorServer | None = None
    train_thread: threading.Thread | None = None

    # Standalone Observatory watches mirror_root continuously across the Mirror bounce!
    with _standalone_observatory(mirror_root) as obs_url:
        try:
            server1.start()

            def _run_master() -> None:
                try:
                    train_holder["run"] = hg.train(
                        model,
                        run_dir=master_run_dir,
                        checkpoint_every=14,
                        preview_every=0,
                        mirror=mirror_url,
                        mirror_token=token,
                        mirror_checkpoints="latest",
                        mirror_drain_timeout=10.0,
                        on_event=_on_event,
                    )
                except BaseException as exc:
                    train_holder["error"] = exc

            train_thread = threading.Thread(target=_run_master, name="e2e-master-reconnect", daemon=True)
            train_thread.start()

            # Phase 1: Wait until step 8 and Observatory confirms `live`.
            assert reached_step8.wait(timeout=15.0)
            run_id: str | None = None

            def _obs_sees_live() -> bool:
                nonlocal run_id
                assert "error" not in train_holder, f"Master failed early: {train_holder.get('error')!r}"
                rows = httpx.get(f"{obs_url}/api/v1/runs", timeout=5.0).json()
                if not rows:
                    return False
                row = rows[0]
                mirror_meta = row.get("mirror") or {}
                if (
                    row.get("active") is True
                    and mirror_meta.get("state") == "live"
                    and int(mirror_meta.get("events_offset") or 0) > 0
                ):
                    run_id = row["run_id"]
                    return True
                return False

            assert _wait_until(_obs_sees_live, timeout=10.0)
            assert run_id is not None
            pub_live1 = httpx.get(f"{obs_url}/api/v1/runs/{run_id}", timeout=5.0).json()
            assert pub_live1["mirror"]["state"] == "live"
            assert pub_live1["active"] is True
            assert pub_live1["status"] == "running"
            # Server's configured --lease-seconds 2.0 must NOT be overwritten to 30.0 by Master!
            assert pub_live1["mirror"]["lease_seconds"] == pytest.approx(2.0)
            offset_before_bounce = int(pub_live1["mirror"]["events_offset"])
            assert offset_before_bounce > 0

            # Input validation hardening: malformed lease_seconds, session_id, and timeout=nan return 400 (never 500).
            auth_hdr = {"Authorization": f"Bearer {token}"}
            for bad_body in (
                {"lease_seconds": True},
                {"lease_seconds": "invalid"},
                {"lease_seconds": -1},
                {"session_id": 12345},
                {"session_id": "   "},
            ):
                bad_reg = httpx.post(
                    f"{mirror_url}/api/mirror/v1/runs/run-bad-input/register",
                    headers=auth_hdr,
                    json=bad_body,
                    timeout=5.0,
                )
                assert bad_reg.status_code == 400, (bad_body, bad_reg.status_code, bad_reg.text)
            bad_timeout = httpx.get(
                f"{mirror_url}/api/mirror/v1/runs/{run_id}/events",
                params={"offset": "0", "follow": "1", "timeout": "nan"},
                headers=auth_hdr,
                timeout=5.0,
            )
            assert bad_timeout.status_code == 400, (bad_timeout.status_code, bad_timeout.text)

            # Phase 2: Bounce (stop) MirrorServer #1 mid-run!
            server1.stop()

            # Observatory immediately transitions `live -> disconnected`!
            assert _wait_until(
                lambda: (
                    httpx.get(f"{obs_url}/api/v1/runs/{run_id}", timeout=5.0).json().get("mirror") or {}
                ).get("state") == "disconnected",
                timeout=8.0,
            ), "Observatory did not transition to disconnected when Mirror stopped"
            pub_disc = httpx.get(f"{obs_url}/api/v1/runs/{run_id}", timeout=5.0).json()
            assert pub_disc["active"] is False
            assert pub_disc["status"] == "stopped"
            assert pub_disc["mirror"]["connected"] is False
            assert inspection.check_run_active(mirror_root / run_id) == (False, None)

            # Release Master to train steps 9..16 while Mirror is completely offline!
            gate_after_live.set()
            assert reached_step16.wait(timeout=10.0), "Master stalled or failed while Mirror was offline"
            assert "error" not in train_holder
            # Confirm Master did not stall waiting on dead network (each tiny CPU step << 0.5s).
            assert step_times_while_down and max(step_times_while_down) < 1.0, (
                f"Master step stalled while Mirror offline: {step_times_while_down}"
            )

            # Phase 3: Restart MirrorServer #2 on the SAME runs_root and SAME port!
            server2 = _make_server()
            server2.start()
            gate_after_down.set()
            assert reached_step22.wait(timeout=10.0)

            # Master reconnects automatically, catches up from exact events_offset,
            # and Observatory transitions `disconnected -> live`!
            assert _wait_until(
                lambda: (
                    (pub := httpx.get(f"{obs_url}/api/v1/runs/{run_id}", timeout=5.0).json())
                    and (pub.get("mirror") or {}).get("state") == "live"
                    and pub.get("active") is True
                    and int((pub.get("mirror") or {}).get("events_offset") or 0) > offset_before_bounce
                ),
                timeout=12.0,
            ), "Master did not reconnect and flip Observatory back to live"

            # Phase 4: Release Master to finish steps 23..28 -> Observatory transitions `live -> finished`!
            gate_after_reconnected.set()
            train_thread.join(timeout=15.0)
            assert not train_thread.is_alive()
            assert "error" not in train_holder, f"Master failed: {train_holder.get('error')!r}"
            assert train_holder["run"].manifest["status"] == "complete"
            assert train_holder["run"].manifest["steps"] == 28

            assert _wait_until(
                lambda: (
                    (pub := httpx.get(f"{obs_url}/api/v1/runs/{run_id}", timeout=5.0).json())
                    and (pub.get("mirror") or {}).get("state") == "finished"
                    and pub.get("active") is False
                    and pub.get("status") == "complete"
                ),
                timeout=10.0,
            ), "Observatory did not transition to finished after Master completed"

            # Byte-exact events.jsonl with zero duplicate or corrupt JSONL lines!
            mirrored_dir = mirror_root / run_id
            master_bytes = (master_run_dir / "events.jsonl").read_bytes()
            mirrored_bytes = (mirrored_dir / "events.jsonl").read_bytes()
            assert mirrored_bytes == master_bytes

            seqs: list[int] = []
            for raw_line in mirrored_bytes.decode("utf-8").splitlines():
                row = json.loads(raw_line)
                assert isinstance(row, dict)
                seqs.append(int(row["sequence"]))
            assert seqs == sorted(set(seqs)), f"Duplicate or out-of-order sequences detected: {seqs}"

            latest_ptr = json.loads((mirrored_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
            assert latest_ptr["step"] == 28
            ckpt_manifest = json.loads(
                (mirrored_dir / "checkpoints" / latest_ptr["checkpoint"] / "manifest.json").read_text(encoding="utf-8")
            )
            validate_event_boundary(mirrored_dir, ckpt_manifest)
        finally:
            gate_after_live.set()
            gate_after_down.set()
            gate_after_reconnected.set()
            if train_thread is not None and train_thread.is_alive():
                train_thread.join(timeout=10.0)
            server1.stop()
            if server2 is not None:
                server2.stop()


# ===========================================================================
# Scenario 5: CLI Subprocess Smoke (`mirror --help`, `train --help`, `train --mirror`)
# ===========================================================================


def test_e2e_cli_subprocess_smoke(tmp_path: Path, isolated_env: Path) -> None:
    sub_env = dict(os.environ)
    existing_pp = sub_env.get("PYTHONPATH", "")
    sub_env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_pp}" if existing_pp else SRC_DIR
    # Explicitly remove HYPERGAN_NO_SERVER so we verify `--mirror` suppresses local viewer autostart itself!
    sub_env.pop("HYPERGAN_NO_SERVER", None)
    sub_env.pop("CI", None)

    # 1. `hypergan mirror --help`
    res_mirror_help = subprocess.run(
        [sys.executable, "-m", "hypergan", "mirror", "--help"],
        cwd=tmp_path,
        env=sub_env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res_mirror_help.returncode == 0, res_mirror_help.stderr
    for flag in ("--host", "--port", "--auth", "--token-file", "--view", "--from", "--checkpoints", "--lease-seconds", "--json"):
        assert flag in res_mirror_help.stdout, f"Missing {flag} in `hypergan mirror --help`"

    # 2. `hypergan train --help`
    res_train_help = subprocess.run(
        [sys.executable, "-m", "hypergan", "train", "--help"],
        cwd=tmp_path,
        env=sub_env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res_train_help.returncode == 0, res_train_help.stderr
    for flag in ("--mirror", "--mirror-checkpoints", "--mirror-token-file", "--mirror-ca-cert", "--mirror-drain-timeout"):
        assert flag in res_train_help.stdout, f"Missing {flag} in `hypergan train --help`"

    # 3. `hypergan train ... --mirror ...` via subprocess with HYPERGAN_MIRROR_TOKEN in env
    mirror_root = tmp_path / "cli_mirror_runs"
    cli_run_dir = tmp_path / "cli_master_run"
    cli_token = "e2e-cli-subprocess-token"

    cfg_path = tmp_path / "tiny_cli_model.toml"
    cfg_path.write_text(toml_dumps(_tiny_mlp_config(steps=6, batch_size=8)), encoding="utf-8")

    server = MirrorServer(
        MirrorServerConfig(
            root=str(mirror_root),
            host="127.0.0.1",
            port=0,
            auth="token",
            token=cli_token,
            project=False,
        )
    )
    try:
        server.start()
        assert server.url is not None

        train_env = dict(sub_env)
        train_env[MIRROR_TOKEN_ENV] = cli_token

        res_train = subprocess.run(
            [
                sys.executable,
                "-m",
                "hypergan",
                "train",
                str(cfg_path),
                "--run-dir",
                str(cli_run_dir),
                "--steps",
                "6",
                "--checkpoint-every",
                "3",
                "--no-previews",
                "--mirror",
                server.url,
                "--mirror-checkpoints",
                "latest",
                "--mirror-drain-timeout",
                "10",
            ],
            cwd=tmp_path,
            env=train_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res_train.returncode == 0, f"STDOUT:\n{res_train.stdout}\nSTDERR:\n{res_train.stderr}"

        # No local viewer/dashboard was autostarted!
        assert not (isolated_env / "dashboard.json").exists(), "Local dashboard should not autostart with --mirror"
        assert not list(isolated_env.glob("*viewer*")), "Local viewer state should not be created with --mirror"
        assert "headless (viewer disabled)" in res_train.stdout
        assert "http://127.0.0.1:8765" not in res_train.stdout
        assert "http://localhost:8765" not in res_train.stdout

        # Mirrored run matches Master byte-for-byte and validates cleanly.
        master_manifest = json.loads((cli_run_dir / "manifest.json").read_text(encoding="utf-8"))
        run_id = master_manifest["run_id"]
        mirrored_dir = mirror_root / run_id
        assert (mirrored_dir / "events.jsonl").read_bytes() == (cli_run_dir / "events.jsonl").read_bytes()

        mirror_doc = json.loads((mirrored_dir / MIRROR_STATE_FILE).read_text(encoding="utf-8"))
        assert mirror_doc["state"] == "finished"
        assert cli_token not in json.dumps(mirror_doc)

        latest_ptr = json.loads((mirrored_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        assert latest_ptr["step"] == 6
        ckpt_manifest = json.loads(
            (mirrored_dir / "checkpoints" / latest_ptr["checkpoint"] / "manifest.json").read_text(encoding="utf-8")
        )
        validate_event_boundary(mirrored_dir, ckpt_manifest)
    finally:
        server.stop()
