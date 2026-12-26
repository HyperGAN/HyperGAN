"""Tests for HyperGAN Mirror Server, Observatory mirror liveness/SSE, controls, and 3-tier fan-out."""
from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import httpx
import pytest
from starlette.testclient import TestClient

from hypergan import inspection, run_requests
from hypergan.event_views import MapSpec
from hypergan.metrics import digest as metric_digest
from hypergan.mirror import (
    HEADER_CHUNK_SHA256,
    HEADER_NEXT_OFFSET,
    HEADER_OFFSET,
    HEADER_PROTOCOL_VERSION,
    HEADER_SESSION,
    HEADER_SHA256,
    HEADER_TOTAL_BYTES,
    MAX_EVENT_REQUEST_BYTES,
    MIRROR_API_PREFIX,
    MIRROR_PROTOCOL_VERSION,
    MIRROR_ROOT_MARKER,
    MIRROR_STATE_FILE,
    MirrorAuthError,
    MirrorFollower,
    MirrorServer,
    MirrorServerConfig,
    RunRecorder,
    create_mirror_app,
    serve_mirror,
)
from hypergan.run_state import EventJournal, validate_event_boundary
from hypergan.web_server import ServiceRegistry, create_app, read_run_summary
from hypergan.web_session import LocalSession


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_catalog() -> tuple[dict, str, bytes]:
    definition = {"kind": "scalar", "source": "g_loss", "label": "Generator loss"}
    definition["definition_hash"] = metric_digest(definition)
    catalog = {"schema_version": 1, "metrics": {"loss/g_total": definition}}
    revision = metric_digest(catalog)
    raw = (json.dumps(catalog, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    return catalog, revision, raw


def _make_events_bytes(run_id: str, attempt_id: str, catalog_rev: str, steps: list[int], *, start_seq: int = 1) -> bytes:
    lines: list[bytes] = []
    seq = start_seq
    if start_seq == 1:
        start_row = {
            "schema_version": 2,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "stream_id": "training",
            "stream_generation": run_id,
            "sequence": seq,
            "step": 0,
            "event": "start",
            "catalog": catalog_rev,
            "parent_attempt_id": None,
            "restored_step": 0,
        }
        lines.append((json.dumps(start_row, separators=(",", ":")) + "\n").encode("utf-8"))
        seq += 1
    for step in steps:
        row = {
            "schema_version": 2,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "stream_id": "training",
            "stream_generation": run_id,
            "sequence": seq,
            "step": step,
            "event": "train",
            "catalog": catalog_rev,
            "metrics": {"loss/g_total": round(1.5 / (step + 1), 4)},
            "steps_per_second": 12.5,
        }
        lines.append((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))
        seq += 1
    return b"".join(lines)


def _make_journal_events(
    ref_dir: Path,
    run_id: str,
    attempt_id: str,
    catalog_rev: str,
    steps: list[int],
) -> tuple[bytes, dict]:
    ref_dir.mkdir(parents=True, exist_ok=True)
    journal = EventJournal(ref_dir)
    journal.append(
        {
            "schema_version": 2,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "stream_id": "training",
            "stream_generation": run_id,
            "sequence": 1,
            "step": 0,
            "event": "start",
            "catalog": catalog_rev,
            "parent_attempt_id": None,
            "restored_step": 0,
        }
    )
    for idx, step in enumerate(steps, start=2):
        journal.append(
            {
                "schema_version": 2,
                "run_id": run_id,
                "attempt_id": attempt_id,
                "stream_id": "training",
                "stream_generation": run_id,
                "sequence": idx,
                "step": step,
                "event": "train",
                "catalog": catalog_rev,
                "metrics": {"loss/g_total": round(1.5 / (step + 1), 4)},
                "steps_per_second": 12.5,
            }
        )
    boundary = journal.commit_boundary()
    return (ref_dir / "events.jsonl").read_bytes(), boundary


def _make_succeeded_receipt(req_obj: dict, *, step: int) -> dict:
    action = req_obj["action"]
    doc: dict = {
        "schema_version": 1,
        "request": req_obj,
        "status": "succeeded",
        "attempt_id": req_obj["attempt_id"],
        "checkpoint_path": None,
        "step": step,
        "error": None,
    }
    if action == "checkpoint":
        doc["checkpoint_path"] = f"checkpoints/{req_obj['attempt_id']}-step-{step:08d}-deadbeef"
    elif action == "sample":
        doc["preview_path"] = f"previews/000000000001-{req_obj['attempt_id']}-step-{step:08d}/grid.png"
    return doc


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: bytes | dict | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], dict]:
    req_headers = dict(headers or {})
    raw_body: bytes | None
    if isinstance(body, dict):
        raw_body = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    else:
        raw_body = body
    req = urllib.request.Request(url, data=raw_body, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_headers, json.loads(data.decode("utf-8")) if data else {}
    except urllib.error.HTTPError as err:
        data = err.read()
        resp_headers = {k.lower(): v for k, v in err.headers.items()}
        parsed = json.loads(data.decode("utf-8")) if data else {}
        return err.code, resp_headers, parsed


# ---------------------------------------------------------------------------
# 1. Torch-free isolation & lazy exports
# ---------------------------------------------------------------------------


def test_mirror_server_import_is_torch_free():
    code = (
        "import sys; "
        "from hypergan.mirror import create_mirror_app, MirrorServer, serve_mirror; "
        "assert callable(create_mirror_app) and callable(serve_mirror); "
        "forbidden = [m for m in ('torch', 'particlegan') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden imports loaded: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Auth, Origin CSRF protection, non-loopback guard, and gzip-bomb protection
# ---------------------------------------------------------------------------


def test_auth_origin_rejection_and_gzip_bomb_protection(tmp_path):
    recorder = RunRecorder(tmp_path / "runs")
    secret = "test-mirror-bearer-token-xyz"
    app = create_mirror_app(recorder, auth="token", token=secret)

    # Refusing --auth none on non-loopback bind
    with pytest.raises(MirrorAuthError):
        MirrorServer(MirrorServerConfig(root=str(tmp_path / "r2"), host="0.0.0.0", auth="none"))
    with pytest.raises(MirrorAuthError):
        MirrorServer(MirrorServerConfig(root=str(tmp_path / "r2"), host="192.168.1.5", auth="none"))

    with TestClient(app) as client:
        # /health requires no bearer token and exposes zero run data
        h = client.get(f"{MIRROR_API_PREFIX}/health")
        assert h.status_code == 200
        assert h.json() == {
            "ok": True,
            "protocol_version": MIRROR_PROTOCOL_VERSION,
            "auth_required": True,
        }
        assert h.headers[HEADER_PROTOCOL_VERSION.lower()] == str(MIRROR_PROTOCOL_VERSION)
        assert h.headers["cache-control"] == "no-store"

        # ANY Origin header is rejected with 403, even on /health and even with valid auth
        for path in (f"{MIRROR_API_PREFIX}/health", f"{MIRROR_API_PREFIX}/runs"):
            blocked = client.get(
                path,
                headers={"Origin": "https://evil.example", "Authorization": f"Bearer {secret}"},
            )
            assert blocked.status_code == 403
            assert blocked.json()["code"] == "origin_forbidden"

        # Missing or wrong bearer token -> 401
        assert client.get(f"{MIRROR_API_PREFIX}/runs").status_code == 401
        bad = client.get(f"{MIRROR_API_PREFIX}/runs", headers={"Authorization": "Bearer wrong-token"})
        assert bad.status_code == 401
        assert bad.headers.get("www-authenticate") == "Bearer"

        # Valid bearer token succeeds
        auth_headers = {"Authorization": f"Bearer {secret}"}
        ok = client.get(f"{MIRROR_API_PREFIX}/runs", headers=auth_headers)
        assert ok.status_code == 200
        assert ok.json() == {"protocol_version": MIRROR_PROTOCOL_VERSION, "runs": []}

        # Register run to test gzip bomb rejection on /events
        reg = client.post(
            f"{MIRROR_API_PREFIX}/runs/run-bomb/register",
            headers=auth_headers,
            json={"remote_host": "colab-t4", "remote_pid": 4242},
        )
        assert reg.status_code == 200
        session_id = reg.json()["session_id"]

        # Gzip bomb: tiny compressed payload (~10 KiB) expanding past MAX_EVENT_REQUEST_BYTES (8 MiB)
        bomb_raw = b"a" * (MAX_EVENT_REQUEST_BYTES + 65536)
        bomb_gz = gzip.compress(bomb_raw, compresslevel=9)
        assert len(bomb_gz) < 64 * 1024
        resp_bomb = client.post(
            f"{MIRROR_API_PREFIX}/runs/run-bomb/events",
            headers={
                **auth_headers,
                HEADER_SESSION: session_id,
                HEADER_OFFSET: "0",
                "Content-Encoding": "gzip",
            },
            content=bomb_gz,
        )
        assert resp_bomb.status_code == 413
        assert resp_bomb.json()["code"] == "payload_too_large"

        # Corrupt gzip rejected cleanly with 400
        resp_bad_gz = client.post(
            f"{MIRROR_API_PREFIX}/runs/run-bomb/events",
            headers={
                **auth_headers,
                HEADER_SESSION: session_id,
                HEADER_OFFSET: "0",
                "Content-Encoding": "gzip",
            },
            content=b"not-valid-gzip",
        )
        assert resp_bad_gz.status_code == 400
        assert resp_bad_gz.json()["code"] == "invalid_encoding"


def test_mirror_server_autogenerates_token_and_never_persists_secrets(tmp_path):
    cfg = MirrorServerConfig(root=str(tmp_path / "runs"), host="127.0.0.1", port=0, auth="token", project=False)
    server = MirrorServer(cfg)
    assert server.token is not None and len(server.token) >= 32
    assert server.token_generated is True

    with server:
        assert server.url is not None
        status, _, payload = _http_json(
            f"{server.url}{MIRROR_API_PREFIX}/runs/run-sec/register",
            method="POST",
            body={"remote_host": "colab-gpu", "remote_pid": 777},
            headers={"Authorization": f"Bearer {server.token}"},
        )
        assert status == 200
        assert payload["run_id"] == "run-sec"

        # Neither mirror.json nor .run.lock ever contains the bearer token
        mirror_text = (tmp_path / "runs" / "run-sec" / MIRROR_STATE_FILE).read_text(encoding="utf-8")
        lock_text = inspection._read_lock_bytes(tmp_path / "runs" / "run-sec" / ".run.lock").decode("utf-8")
        assert server.token not in mirror_text
        assert server.token not in lock_text


# ---------------------------------------------------------------------------
# 3. Full ingest lifecycle (register -> gzip events -> state -> chunked artifact resume -> checkpoint -> finish)
# ---------------------------------------------------------------------------


def test_full_ingest_lifecycle_with_resume_and_event_boundary(tmp_path):
    runs_root = tmp_path / "runs"
    recorder = RunRecorder(runs_root)
    token = "ingest-secret-token"
    app = create_mirror_app(recorder, auth="token", token=token)
    auth = {"Authorization": f"Bearer {token}"}

    run_id = "run-full-01"
    attempt_id = "att-0001"
    _, cat_rev, cat_bytes = _make_catalog()
    full_events, boundary = _make_journal_events(tmp_path / "ref_master", run_id, attempt_id, cat_rev, [1, 2, 3, 4])
    lines = full_events.splitlines(keepends=True)
    ev_batch1 = b"".join(lines[:3])
    ev_batch2 = b"".join(lines[3:])

    with TestClient(app) as client:
        # 1. Register
        r_reg = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/register",
            headers=auth,
            json={
                "protocol_version": MIRROR_PROTOCOL_VERSION,
                "run_id": run_id,
                "remote_host": "colab-t4",
                "remote_pid": 9001,
                "remote_run_dir": f"/content/runs/{run_id}",
                "checkpoints_policy": "latest",
            },
        )
        assert r_reg.status_code == 200
        reg = r_reg.json()
        sid = reg["session_id"]
        assert reg["events_offset"] == 0
        s_hdr = {**auth, HEADER_SESSION: sid}

        # 2. Events referencing missing catalog -> 409 missing_artifacts
        r_missing_cat = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/events",
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_SHA256: _sha256(ev_batch1)},
            content=ev_batch1,
        )
        assert r_missing_cat.status_code == 409
        assert r_missing_cat.json()["code"] == "missing_artifacts"

        # 3. Upload catalog + manifest via PUT /state
        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "name": "colab-mirror-demo",
            "status": "running",
            "steps": 2,
            "total_steps": 100,
            "metrics_catalog": cat_rev,
            "checkpoint_path": f"/content/runs/{run_id}/checkpoints/att-0001-step-00000004-abcdef",
        }
        r_state = client.put(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/state",
            headers=s_hdr,
            json={
                "protocol_version": MIRROR_PROTOCOL_VERSION,
                "files": [
                    {"path": f"metrics/catalog-{cat_rev}.json", "content": cat_bytes.decode("utf-8"), "sha256": _sha256(cat_bytes)},
                    {"path": "manifest.json", "json": manifest},
                ],
            },
        )
        assert r_state.status_code == 200
        assert f"metrics/catalog-{cat_rev}.json" in r_state.json()["written"]

        # 4. Upload gzipped event batch 1
        r_ev1 = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/events",
            headers={
                **s_hdr,
                HEADER_OFFSET: "0",
                HEADER_SHA256: _sha256(ev_batch1),
                "Content-Encoding": "gzip",
            },
            content=gzip.compress(ev_batch1),
        )
        assert r_ev1.status_code == 200
        assert r_ev1.json()["accepted_offset"] == len(ev_batch1)

        # Idempotent retry of batch 1 succeeds without duplicating bytes
        r_ev1_dup = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/events",
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_SHA256: _sha256(ev_batch1)},
            content=ev_batch1,
        )
        assert r_ev1_dup.status_code == 200
        assert r_ev1_dup.json()["accepted_offset"] == len(ev_batch1)

        # Out-of-order gap -> 409 offset_mismatch
        r_gap = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/events",
            headers={**s_hdr, HEADER_OFFSET: str(len(ev_batch1) + 10)},
            content=ev_batch2,
        )
        assert r_gap.status_code == 409
        assert r_gap.json()["expected_offset"] == len(ev_batch1)

        # Upload batch 2
        r_ev2 = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/events",
            headers={
                **s_hdr,
                HEADER_OFFSET: str(len(ev_batch1)),
                HEADER_SHA256: _sha256(ev_batch2),
                "Content-Encoding": "gzip",
            },
            content=gzip.compress(ev_batch2),
        )
        assert r_ev2.status_code == 200
        assert r_ev2.json()["accepted_offset"] == len(full_events)

        # 5. Chunked artifact upload with mid-upload resume (model.pt)
        bundle_bytes = os.urandom(32768)
        bundle_sha = _sha256(bundle_bytes)
        r_init1 = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/init",
            headers=s_hdr,
            json={"path": "model.pt", "size": len(bundle_bytes), "sha256": bundle_sha},
        )
        assert r_init1.status_code == 200
        upload_id = r_init1.json()["upload_id"]
        assert r_init1.json()["received_bytes"] == 0

        # Upload first half
        half = len(bundle_bytes) // 2
        r_c1 = client.put(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/{upload_id}/chunk",
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_CHUNK_SHA256: _sha256(bundle_bytes[:half])},
            content=bundle_bytes[:half],
        )
        assert r_c1.status_code == 200
        assert r_c1.json()["received_bytes"] == half

        # Simulate reconnect: re-init resumes at `half`
        r_init2 = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/init",
            headers=s_hdr,
            json={"path": "model.pt", "size": len(bundle_bytes), "sha256": bundle_sha},
        )
        assert r_init2.status_code == 200
        assert r_init2.json()["upload_id"] == upload_id
        assert r_init2.json()["received_bytes"] == half

        # Upload second half and commit
        r_c2 = client.put(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/{upload_id}/chunk",
            headers={**s_hdr, HEADER_OFFSET: str(half), HEADER_CHUNK_SHA256: _sha256(bundle_bytes[half:])},
            content=bundle_bytes[half:],
        )
        assert r_c2.status_code == 200
        r_commit = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/{upload_id}/commit",
            headers=s_hdr,
            json={"sha256": bundle_sha},
        )
        assert r_commit.status_code == 200
        assert (runs_root / run_id / "model.pt").read_bytes() == bundle_bytes

        # 6. Stage checkpoint files and atomically commit checkpoint
        ckpt_name = "att-0001-step-00000004-abcdef"
        state_pt = b"fake-checkpoint-tensor-payload" * 512
        state_sha = _sha256(state_pt)
        ckpt_manifest = {
            "schema_version": 1,
            "kind": "hypergan-training-checkpoint",
            "run_id": run_id,
            "attempt_id": attempt_id,
            "step": 4,
            "state_sha256": state_sha,
            "event_boundary": boundary,
        }
        ckpt_manifest_bytes = (json.dumps(ckpt_manifest, indent=2) + "\n").encode("utf-8")

        # Upload state.pt via artifact chunk API into checkpoint staging
        r_ci = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/init",
            headers=s_hdr,
            json={
                "path": f"checkpoints/{ckpt_name}/state.pt",
                "size": len(state_pt),
                "sha256": state_sha,
                "checkpoint_name": ckpt_name,
                "checkpoint_root": "checkpoints",
            },
        )
        assert r_ci.status_code == 200
        ck_uid = r_ci.json()["upload_id"]
        assert client.put(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/{ck_uid}/chunk",
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_CHUNK_SHA256: state_sha},
            content=state_pt,
        ).status_code == 200
        assert client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/{ck_uid}/commit",
            headers=s_hdr,
            json={"sha256": state_sha},
        ).status_code == 200

        # Upload checkpoint manifest.json via /state (staged automatically)
        assert client.put(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/state",
            headers=s_hdr,
            json={
                "files": [
                    {
                        "path": f"checkpoints/{ckpt_name}/manifest.json",
                        "content_b64": base64.b64encode(ckpt_manifest_bytes).decode("ascii"),
                        "sha256": _sha256(ckpt_manifest_bytes),
                    }
                ]
            },
        ).status_code == 200
        assert not (runs_root / run_id / "checkpoints" / ckpt_name).exists()

        # Commit checkpoint atomically
        r_ckpt = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/checkpoints/{ckpt_name}/commit",
            headers=s_hdr,
            json={"checkpoint_root": "checkpoints", "update_latest": True},
        )
        assert r_ckpt.status_code == 200
        assert r_ckpt.json()["ok"] is True
        assert (runs_root / run_id / "checkpoints" / ckpt_name / "state.pt").read_bytes() == state_pt
        assert json.loads((runs_root / run_id / "checkpoints" / "latest.json").read_text())["checkpoint"] == ckpt_name
        # Real validate_event_boundary succeeds on mirrored directory
        validate_event_boundary(runs_root / run_id, ckpt_manifest)

        # Remote checkpoint_path in manifest.json was rewritten to local mirrored path
        local_manifest = json.loads((runs_root / run_id / "manifest.json").read_text(encoding="utf-8"))
        assert local_manifest["checkpoint_path"] == str(runs_root / run_id / "checkpoints" / ckpt_name)

        # 7. Heartbeat & Finish
        r_hb = client.post(f"{MIRROR_API_PREFIX}/runs/{run_id}/heartbeat", headers=s_hdr, json={})
        assert r_hb.status_code == 200
        assert r_hb.json()["ok"] is True

        r_fin = client.post(
            f"{MIRROR_API_PREFIX}/runs/{run_id}/finish",
            headers=s_hdr,
            json={"status": "complete", "reason": "done"},
        )
        assert r_fin.status_code == 200
        assert r_fin.json()["state"] == "finished"

    # After finish, mirror.json records finished and check_run_active is False immediately
    m_state = inspection.inspect_mirror_state(runs_root / run_id)
    assert m_state is not None and m_state["state"] == "finished" and m_state["connected"] is False
    assert inspection.check_run_active(runs_root / run_id) == (False, None)


# ---------------------------------------------------------------------------
# 4. Bidirectional Control Roundtrip (Web Observatory -> Mirror -> Master -> Receipt)
# ---------------------------------------------------------------------------


def test_control_roundtrip_checkpoint_sample_and_stop(tmp_path):
    runs_root = tmp_path / "runs"
    cfg = MirrorServerConfig(
        root=str(runs_root),
        host="127.0.0.1",
        port=0,
        auth="token",
        token="ctrl-secret",
        view=True,
        view_host="127.0.0.1",
        view_port=0,
        view_auth="none",
        project=False,
    )
    run_id = "run-ctrl-01"
    attempt_id = "att-ctrl-1"
    _, cat_rev, cat_bytes = _make_catalog()
    ev_bytes = _make_events_bytes(run_id, attempt_id, cat_rev, [1, 2], start_seq=1)

    with MirrorServer(cfg) as server:
        m_auth = {"Authorization": f"Bearer {server.token}"}
        # Register using local hostname to also prove localhost mirrored stop NEVER signals local MirrorServer!
        local_host = socket.gethostname()
        st, _, reg = _http_json(
            f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/register",
            method="POST",
            body={"remote_host": local_host, "remote_pid": os.getpid()},
            headers=m_auth,
        )
        assert st == 200
        sid = reg["session_id"]
        s_hdr = {**m_auth, HEADER_SESSION: sid}

        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "name": "ctrl-demo",
            "status": "running",
            "steps": 2,
            "total_steps": 50,
            "metrics_catalog": cat_rev,
        }
        st, _, _ = _http_json(
            f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/state",
            method="PUT",
            body={
                "files": [
                    {"path": f"metrics/catalog-{cat_rev}.json", "content": cat_bytes.decode("utf-8")},
                    {"path": "manifest.json", "json": manifest},
                ]
            },
            headers=s_hdr,
        )
        assert st == 200
        st, _, _ = _http_json(
            f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/events",
            method="POST",
            body=ev_bytes,
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_SHA256: _sha256(ev_bytes)},
        )
        assert st == 200

        # Localhost mirrored run must report active accurately
        is_active, active_pid = inspection.check_run_active(runs_root / run_id)
        assert is_active is True
        assert active_pid == os.getpid()

        # Submit checkpoint, sample, and stop from the Web Observatory API
        submitted_ids: dict[str, str] = {}
        for action in ("checkpoint", "sample", "stop"):
            st, _, resp = _http_json(
                f"{server.view_url}/api/v1/runs/{run_id}/{action}",
                method="POST",
                body={},
            )
            assert st == 200, (action, resp)
            assert resp["ok"] is True
            assert resp["action"] == action
            if action == "stop":
                assert resp["remote"] is True
                assert resp["signaled"] is False
            submitted_ids[action] = resp["request_id"]

        # Heartbeat on MirrorServer delivers all 3 pending commands to the Master
        st, _, hb = _http_json(
            f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/heartbeat",
            method="POST",
            body={},
            headers=s_hdr,
        )
        assert st == 200
        cmds = {c["request_id"]: c for c in hb["commands"]}
        assert set(submitted_ids.values()) <= set(cmds.keys())

        # Master executes commands and uploads durable receipts via PUT /state
        receipt_files = []
        for action, req_id in submitted_ids.items():
            req_obj = cmds[req_id]
            receipt_files.append(
                {
                    "path": f"checkpoint_requests/receipts/request-{req_id}.json",
                    "json": _make_succeeded_receipt(req_obj, step=3),
                }
            )
        st, _, st_resp = _http_json(
            f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/state",
            method="PUT",
            body={"files": receipt_files},
            headers=s_hdr,
        )
        assert st == 200, st_resp
        assert st_resp["commands"] == []

        # Web Observatory sees every receipt as succeeded!
        for action, req_id in submitted_ids.items():
            st, _, rec = _http_json(f"{server.view_url}/api/v1/runs/{run_id}/requests/{req_id}")
            assert st == 200
            assert rec["status"] == "succeeded"
            assert rec["request"]["action"] == action


# ---------------------------------------------------------------------------
# 5. Live SSE, Empty Mirror Root Dashboard Mode, Active Eval & Lease Expiry
# ---------------------------------------------------------------------------


def test_empty_mirror_root_dashboard_and_live_sse_with_lease_expiry(tmp_path):
    runs_root = tmp_path / "mirror-runs"
    cfg = MirrorServerConfig(
        root=str(runs_root),
        host="127.0.0.1",
        port=0,
        auth="none",
        view=True,
        view_host="127.0.0.1",
        view_port=0,
        view_auth="none",
        project=True,
    )

    run_id = "run-live-sse"
    attempt_id = "att-sse-1"
    _, cat_rev, cat_bytes = _make_catalog()
    ev_bytes = _make_events_bytes(run_id, attempt_id, cat_rev, [1, 2, 3], start_seq=1)

    with MirrorServer(cfg) as server:
        # 1. Empty directory with .hypergan-mirror-root MUST be multi-run dashboard mode
        assert (runs_root / MIRROR_ROOT_MARKER).is_file()
        assert ServiceRegistry(runs_root).is_single() is False
        res_root = httpx.get(f"{server.view_url}/", timeout=5.0)
        assert res_root.status_code == 200
        assert "Training runs" in res_root.text
        assert "No training runs yet" in res_root.text

        # 2. Register run, push catalog + manifest + events + active evaluation
        reg_resp = httpx.post(
            f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/register",
            json={"remote_host": "colab-l4", "remote_pid": 5555},
            timeout=5.0,
        )
        assert reg_resp.status_code == 200
        sid = reg_resp.json()["session_id"]
        s_hdr = {HEADER_SESSION: sid}

        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "name": "live-colab-run",
            "status": "running",
            "steps": 3,
            "total_steps": 100,
            "metrics_catalog": cat_rev,
        }
        eval_id = "step-00000003-eval01"
        eval_receipt = {
            "schema_version": 1,
            "evaluation_id": eval_id,
            "run_id": run_id,
            "metric_id": "fid50k_train",
            "status": "running",
            "source_step": 3,
            "sample_count": 1000,
            "hostname": "colab-l4",
        }
        eval_progress = {
            "phase": "evaluating",
            "samples_done": 400,
            "sample_count": 1000,
            "progress": 0.4,
            "hostname": "colab-l4",
            "device": "cuda:0",
        }
        assert httpx.put(
            f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/state",
            headers=s_hdr,
            json={
                "files": [
                    {"path": f"metrics/catalog-{cat_rev}.json", "content": cat_bytes.decode("utf-8")},
                    {"path": "manifest.json", "json": manifest},
                    {"path": f"metrics/evaluations/{eval_id}/receipt.json", "json": eval_receipt},
                    {"path": f"metrics/evaluations/{eval_id}/progress.json", "json": eval_progress},
                ]
            },
            timeout=5.0,
        ).status_code == 200

        assert httpx.post(
            f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/events",
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_SHA256: _sha256(ev_bytes)},
            content=ev_bytes,
            timeout=5.0,
        ).status_code == 200

        # Wait briefly for background Projector to project mirrored events
        deadline = time.monotonic() + 5.0
        projected_ready = False
        while time.monotonic() < deadline:
            v = httpx.get(f"{server.view_url}/api/v1/runs/{run_id}/views", timeout=5.0).json()
            if v.get("status") == "available":
                projected_ready = True
                break
            time.sleep(0.05)
        assert projected_ready, "Background Projector did not project mirrored events"

        # 3. Verify public_manifest(), read_run_summary(), /api/v1/runs, and SSR HTML badge
        pub = httpx.get(f"{server.view_url}/api/v1/runs/{run_id}", timeout=5.0).json()
        assert pub["status"] == "running"
        assert pub["active"] is True
        assert pub["running"] is True
        assert pub["hostname"] == "colab-l4"
        assert pub["mirror"]["state"] == "live"
        assert pub["mirror"]["connected"] is True
        assert pub["mirror"]["remote_host"] == "colab-l4"
        assert pub["mirror"]["events_offset"] == len(ev_bytes)
        assert pub["mirror"]["lease_seconds"] == pytest.approx(cfg.lease_seconds)
        assert len(pub["active_evaluations"]) == 1
        assert pub["active_evaluations"][0]["metric_id"] == "fid50k_train"

        runs_api = httpx.get(f"{server.view_url}/api/v1/runs", timeout=5.0).json()
        assert len(runs_api) == 1
        assert runs_api[0]["mirror"]["state"] == "live"
        assert runs_api[0]["active"] is True

        summary_direct = read_run_summary(runs_root / run_id)
        assert summary_direct["mirror"]["state"] == "live"
        assert summary_direct["active"] is True

        dash_html = httpx.get(f"{server.view_url}/", timeout=5.0).text
        assert "Mirror · colab-l4 · Live" in dash_html
        assert 'data-mirror-state="live"' in dash_html

        # 4. Subscribe to BOTH run SSE and root SSE, let lease expire, and assert immediate SSE updates!
        async def observe_lease_expiry_and_reconnect():
            run_events: list[tuple[str, dict]] = []
            root_events: list[tuple[str, dict]] = []
            subscribed = asyncio.Barrier(2)

            async with httpx.AsyncClient(base_url=server.view_url, timeout=10.0) as client:
                async def read_run_sse():
                    async with client.stream(
                        "GET",
                        f"/api/v1/runs/{run_id}/stream",
                        params={"stream_id": "*", "frames": "0"},
                    ) as resp:
                        assert resp.status_code == 200
                        ev_name = None
                        async for line in resp.aiter_lines():
                            if line.startswith("event: "):
                                ev_name = line[7:].strip()
                            elif line.startswith("data: ") and ev_name:
                                payload = json.loads(line[6:])
                                run_events.append((ev_name, payload))
                                if ev_name == "ready":
                                    assert payload["run"]["mirror"]["state"] == "live"
                                    # Give setup the normal lease. Start the short expiry
                                    # window only once both streams can see the transition.
                                    await subscribed.wait()
                                    hb = await client.post(
                                        f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/heartbeat",
                                        headers=s_hdr,
                                        json={"lease_seconds": 1.5},
                                        timeout=5.0,
                                    )
                                    assert hb.status_code == 200
                                    assert hb.json()["lease_seconds"] == pytest.approx(1.5)
                                ev_name = None
                                if any(
                                    e == "metadata"
                                    and (p.get("run", {}).get("mirror") or {}).get("state") == "disconnected"
                                    for e, p in run_events
                                ):
                                    return

                async def read_root_sse():
                    async with client.stream("GET", "/api/v1/stream") as resp:
                        assert resp.status_code == 200
                        ev_name = None
                        async for line in resp.aiter_lines():
                            if line.startswith("event: "):
                                ev_name = line[7:].strip()
                            elif line.startswith("data: ") and ev_name:
                                payload = json.loads(line[6:])
                                root_events.append((ev_name, payload))
                                if ev_name == "ready":
                                    await subscribed.wait()
                                ev_name = None
                                if any(
                                    e == "runs"
                                    and any(
                                        r.get("run_id") == run_id
                                        and (r.get("mirror") or {}).get("state") == "disconnected"
                                        for r in p.get("runs", [])
                                    )
                                    for e, p in root_events
                                ):
                                    return

                await asyncio.wait_for(
                    asyncio.gather(read_run_sse(), read_root_sse()),
                    timeout=8.0,
                )
            return run_events, root_events

        run_sse_ev, root_sse_ev = asyncio.run(observe_lease_expiry_and_reconnect())
        disconnected_meta = [
            p["run"]
            for e, p in run_sse_ev
            if e == "metadata" and (p.get("run", {}).get("mirror") or {}).get("state") == "disconnected"
        ]
        assert disconnected_meta
        assert disconnected_meta[-1]["active"] is False
        assert disconnected_meta[-1]["status"] == "stopped"
        assert disconnected_meta[-1]["mirror"]["connected"] is False
        assert disconnected_meta[-1]["active_evaluations"] == []

        assert any(e == "runs" for e, _ in root_sse_ev)
        # Immediately inactive in inspection.check_run_active too (NOT 3600s stale window!)
        assert inspection.check_run_active(runs_root / run_id) == (False, None)
        # Disconnected mirrored run immediately refuses new control requests
        for action in ("checkpoint", "sample", "stop"):
            c_resp = httpx.post(f"{server.view_url}/api/v1/runs/{run_id}/{action}", json={}, timeout=5.0)
            assert c_resp.status_code == 400
            assert "not active" in c_resp.json()["error"].lower()

        dash_after = httpx.get(f"{server.view_url}/", timeout=5.0).text
        assert "Mirror · colab-l4 · Disconnected" in dash_after
        assert 'data-mirror-state="disconnected"' in dash_after

        # 5. Reconnect via /register -> immediately flips back to live/active!
        re_reg = httpx.post(
            f"{server.url}{MIRROR_API_PREFIX}/runs/{run_id}/register",
            json={"remote_host": "colab-l4", "remote_pid": 5556},
            timeout=5.0,
        )
        assert re_reg.status_code == 200
        pub_reconnected = httpx.get(f"{server.view_url}/api/v1/runs/{run_id}", timeout=5.0).json()
        assert pub_reconnected["active"] is True
        assert pub_reconnected["status"] == "running"
        assert pub_reconnected["mirror"]["state"] == "live"
        assert pub_reconnected["mirror"]["connected"] is True


# ---------------------------------------------------------------------------
# 6. 3-Tier Downstream Feed (MirrorServer #1 -> MirrorFollower -> RunRecorder #2)
# ---------------------------------------------------------------------------


def test_three_tier_downstream_feed_range_resume_follow_and_commands(tmp_path):
    tier1_root = tmp_path / "tier1_vps"
    tier2_root = tmp_path / "tier2_laptop"
    token = "vps-tier1-token"

    cfg1 = MirrorServerConfig(
        root=str(tier1_root),
        host="127.0.0.1",
        port=0,
        auth="token",
        token=token,
        project=False,
    )

    run_id = "run-3tier-01"
    attempt_id = "att-3t-1"
    _, cat_rev, cat_bytes = _make_catalog()
    full_events, boundary = _make_journal_events(tmp_path / "ref_3tier", run_id, attempt_id, cat_rev, [1, 2, 3])
    ev_lines = full_events.splitlines(keepends=True)
    ev1 = b"".join(ev_lines[:3])
    ev2 = b"".join(ev_lines[3:])

    with MirrorServer(cfg1) as server1:
        auth = {"Authorization": f"Bearer {token}"}
        reg = httpx.post(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/register",
            headers=auth,
            json={"remote_host": "colab-a100", "remote_pid": 8888},
            timeout=5.0,
        ).json()
        sid = reg["session_id"]
        s_hdr = {**auth, HEADER_SESSION: sid}

        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "name": "3tier-run",
            "status": "running",
            "steps": 3,
            "total_steps": 10,
            "metrics_catalog": cat_rev,
        }
        assert httpx.put(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/state",
            headers=s_hdr,
            json={
                "files": [
                    {"path": f"metrics/catalog-{cat_rev}.json", "content": cat_bytes.decode("utf-8")},
                    {"path": "manifest.json", "json": manifest},
                ]
            },
            timeout=5.0,
        ).status_code == 200
        assert httpx.post(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/events",
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_SHA256: _sha256(ev1)},
            content=ev1,
            timeout=5.0,
        ).status_code == 200

        # Test follow=1 short-wait wakes up immediately when ev2 is pushed!
        follow_result: dict[str, object] = {}

        def _do_follow():
            t0 = time.monotonic()
            resp = httpx.get(
                f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/events",
                params={"offset": str(len(ev1)), "follow": "1", "timeout": "3.0"},
                headers={**auth, "Accept-Encoding": "gzip"},
                timeout=5.0,
            )
            follow_result["elapsed"] = time.monotonic() - t0
            follow_result["status"] = resp.status_code
            follow_result["body"] = resp.content
            follow_result["headers"] = dict(resp.headers)

        t = threading.Thread(target=_do_follow, daemon=True)
        t.start()
        time.sleep(0.1)
        assert httpx.post(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/events",
            headers={**s_hdr, HEADER_OFFSET: str(len(ev1)), HEADER_SHA256: _sha256(ev2)},
            content=ev2,
            timeout=5.0,
        ).status_code == 200
        t.join(timeout=5.0)
        assert follow_result["status"] == 200
        assert follow_result["body"] == ev2
        assert follow_result["headers"][HEADER_OFFSET.lower()] == str(len(ev1))
        assert follow_result["headers"][HEADER_NEXT_OFFSET.lower()] == str(len(full_events))
        assert follow_result["headers"][HEADER_TOTAL_BYTES.lower()] == str(len(full_events))
        assert follow_result["headers"][HEADER_SHA256.lower()] == _sha256(ev2)
        assert follow_result["elapsed"] < 1.5

        # Upload a multi-chunk artifact + checkpoint onto tier #1
        model_bytes = bytes(range(256)) * 64  # 16 KiB -> 4 chunks of 4 KiB
        model_sha = _sha256(model_bytes)
        r_mi = httpx.post(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/init",
            headers=s_hdr,
            json={"path": "model.pt", "size": len(model_bytes), "sha256": model_sha},
            timeout=5.0,
        ).json()
        assert httpx.put(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/{r_mi['upload_id']}/chunk",
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_CHUNK_SHA256: model_sha},
            content=model_bytes,
            timeout=5.0,
        ).status_code == 200
        assert httpx.post(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/{r_mi['upload_id']}/commit",
            headers=s_hdr,
            json={"sha256": model_sha},
            timeout=5.0,
        ).status_code == 200

        # Verify Range 206 and 416 directly on feed /files endpoint
        r_partial = httpx.get(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/files/model.pt",
            headers={**auth, "Range": "bytes=100-199"},
            timeout=5.0,
        )
        assert r_partial.status_code == 206
        assert r_partial.headers["content-range"] == f"bytes 100-199/{len(model_bytes)}"
        assert r_partial.content == model_bytes[100:200]
        r_oos = httpx.get(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/files/model.pt",
            headers={**auth, "Range": f"bytes={len(model_bytes) + 10}-"},
            timeout=5.0,
        )
        assert r_oos.status_code == 416

        # Commit checkpoint on tier #1
        ckpt_name = "att-3t-1-step-00000003-112233"
        state_pt = b"checkpoint-state-bytes-" * 400
        state_sha = _sha256(state_pt)
        ckpt_manifest = {
            "schema_version": 1,
            "kind": "hypergan-training-checkpoint",
            "run_id": run_id,
            "attempt_id": attempt_id,
            "step": 3,
            "state_sha256": state_sha,
            "event_boundary": boundary,
        }
        r_ci = httpx.post(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/init",
            headers=s_hdr,
            json={
                "path": f"checkpoints/{ckpt_name}/state.pt",
                "size": len(state_pt),
                "sha256": state_sha,
                "checkpoint_name": ckpt_name,
                "checkpoint_root": "checkpoints",
            },
            timeout=5.0,
        ).json()
        assert httpx.put(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/{r_ci['upload_id']}/chunk",
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_CHUNK_SHA256: state_sha},
            content=state_pt,
            timeout=5.0,
        ).status_code == 200
        assert httpx.post(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/artifacts/{r_ci['upload_id']}/commit",
            headers=s_hdr,
            json={"sha256": state_sha},
            timeout=5.0,
        ).status_code == 200
        assert httpx.put(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/state",
            headers=s_hdr,
            json={"files": [{"path": f"checkpoints/{ckpt_name}/manifest.json", "json": ckpt_manifest}]},
            timeout=5.0,
        ).status_code == 200
        assert httpx.post(
            f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/checkpoints/{ckpt_name}/commit",
            headers=s_hdr,
            json={"checkpoint_root": "checkpoints", "update_latest": True},
            timeout=5.0,
        ).status_code == 200

        # Tier #2 MirrorFollower pulls from Tier #1 into RunRecorder #2 using 4 KiB Range chunks!
        recorder2 = RunRecorder(tier2_root)
        try:
            follower = MirrorFollower(
                server1.url,
                recorder2,
                token=token,
                checkpoints="latest",
                chunk_size=4096,
                follow_events=False,
            )
            sync_res = follower.sync_once()
            assert sync_res["runs"] == [run_id]

            # Byte-exact events, model.pt, and checkpoint passing validate_event_boundary on Tier #2!
            assert (tier2_root / run_id / "events.jsonl").read_bytes() == full_events
            assert (tier2_root / run_id / "model.pt").read_bytes() == model_bytes
            assert (tier2_root / run_id / "checkpoints" / ckpt_name / "state.pt").read_bytes() == state_pt
            validate_event_boundary(tier2_root / run_id, ckpt_manifest)

            # Enqueue a control command on Tier #2 -> forwarded via /commands to Tier #1 -> heartbeat -> receipt back!
            req_receipt = run_requests.submit_checkpoint_request(
                tier2_root / run_id,
                run_id=run_id,
                attempt_id=attempt_id,
                request_id="req-3tier-ckpt",
            )
            assert req_receipt["status"] == "pending"

            follower.sync_once()
            hb = httpx.post(
                f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/heartbeat",
                headers=s_hdr,
                json={},
                timeout=5.0,
            ).json()
            assert any(c["request_id"] == "req-3tier-ckpt" for c in hb["commands"])

            # Master pushes succeeded receipt to Tier #1
            done_receipt = _make_succeeded_receipt(req_receipt["request"], step=4)
            assert httpx.put(
                f"{server1.url}{MIRROR_API_PREFIX}/runs/{run_id}/state",
                headers=s_hdr,
                json={"files": [{"path": "checkpoint_requests/receipts/request-req-3tier-ckpt.json", "json": done_receipt}]},
                timeout=5.0,
            ).status_code == 200

            # Follower pulls completed receipt back to Tier #2
            follower.sync_once()
            t2_status = run_requests.request_status(tier2_root / run_id, "req-3tier-ckpt")
            assert t2_status["status"] == "succeeded"
        finally:
            recorder2.close()


# ---------------------------------------------------------------------------
# 7. serve_mirror startup JSON output & clean shutdown
# ---------------------------------------------------------------------------


def test_mirror_server_integrated_from_follower_with_view(tmp_path):
    """Verify 1-command `MirrorServer(..., source_url=upstream, view=True, project=True)` end-to-end."""
    vps_root = tmp_path / "vps"
    laptop_root = tmp_path / "laptop"
    token = "integrated-3tier-token"

    run_id = "run-integrated-3t"
    attempt_id = "att-int-1"
    _, cat_rev, cat_bytes = _make_catalog()
    ev_bytes = _make_events_bytes(run_id, attempt_id, cat_rev, [1, 2], start_seq=1)

    vps_cfg = MirrorServerConfig(
        root=str(vps_root),
        host="127.0.0.1",
        port=0,
        auth="token",
        token=token,
        project=False,
    )
    with MirrorServer(vps_cfg) as vps:
        auth = {"Authorization": f"Bearer {token}"}
        reg = httpx.post(
            f"{vps.url}{MIRROR_API_PREFIX}/runs/{run_id}/register",
            headers=auth,
            json={"remote_host": "colab-h100", "remote_pid": 1234},
            timeout=5.0,
        ).json()
        s_hdr = {**auth, HEADER_SESSION: reg["session_id"]}
        assert httpx.put(
            f"{vps.url}{MIRROR_API_PREFIX}/runs/{run_id}/state",
            headers=s_hdr,
            json={
                "files": [
                    {"path": f"metrics/catalog-{cat_rev}.json", "content": cat_bytes.decode("utf-8")},
                    {
                        "path": "manifest.json",
                        "json": {
                            "schema_version": 1,
                            "run_id": run_id,
                            "attempt_id": attempt_id,
                            "name": "colab-h100-run",
                            "status": "running",
                            "steps": 2,
                            "total_steps": 100,
                            "metrics_catalog": cat_rev,
                        },
                    },
                ]
            },
            timeout=5.0,
        ).status_code == 200
        assert httpx.post(
            f"{vps.url}{MIRROR_API_PREFIX}/runs/{run_id}/events",
            headers={**s_hdr, HEADER_OFFSET: "0", HEADER_SHA256: _sha256(ev_bytes)},
            content=ev_bytes,
            timeout=5.0,
        ).status_code == 200

        laptop_cfg = MirrorServerConfig(
            root=str(laptop_root),
            host="127.0.0.1",
            port=0,
            auth="none",
            token=token,
            source_url=vps.url,
            view=True,
            view_host="127.0.0.1",
            view_port=0,
            view_auth="none",
            project=True,
        )
        with MirrorServer(laptop_cfg) as laptop:
            deadline = time.monotonic() + 8.0
            synced = False
            while time.monotonic() < deadline:
                runs_resp = httpx.get(f"{laptop.view_url}/api/v1/runs", timeout=5.0).json()
                if runs_resp and runs_resp[0]["run_id"] == run_id:
                    v = httpx.get(f"{laptop.view_url}/api/v1/runs/{run_id}/views", timeout=5.0).json()
                    if v.get("status") == "available":
                        synced = True
                        break
                time.sleep(0.05)
            assert synced, "Laptop MirrorServer(--from + --view) did not sync & project run"
            pub = httpx.get(f"{laptop.view_url}/api/v1/runs/{run_id}", timeout=5.0).json()
            assert pub["mirror"]["state"] == "live"
            assert pub["mirror"]["remote_host"] == "colab-h100"
            assert (laptop_root / run_id / "events.jsonl").read_bytes() == ev_bytes


def test_serve_mirror_json_output_and_clean_exit(tmp_path, capsys):
    cfg = MirrorServerConfig(
        root=str(tmp_path / "sm_runs"),
        host="127.0.0.1",
        port=0,
        auth="token",
        view=True,
        view_host="127.0.0.1",
        view_port=0,
        project=False,
        json_output=True,
    )
    orig_wait = threading.Event.wait

    def _stop_after_first_wait(self, timeout=None):
        if timeout == 0.5:
            return True
        return orig_wait(self, timeout=timeout)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(threading.Event, "wait", _stop_after_first_wait)
        rc = serve_mirror(cfg)
    assert rc == 0
    out = capsys.readouterr().out.strip()
    info = json.loads(out)
    assert info["protocol_version"] == MIRROR_PROTOCOL_VERSION
    assert info["auth"] == "token"
    assert info["token_generated"] is True
    assert isinstance(info["token"], str) and len(info["token"]) >= 32
    assert info["url"].startswith("http://127.0.0.1:")
    assert info["view_url"].startswith("http://127.0.0.1:")
    assert (tmp_path / "sm_runs" / MIRROR_ROOT_MARKER).is_file()
