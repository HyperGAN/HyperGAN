"""End-to-end unit tests for MirrorPublisher, ObservationIO.on_write, checkpoint pinning, and run_controller wiring."""
from __future__ import annotations

import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any
from urllib.parse import unquote, urlsplit

import pytest

from hypergan import run_requests
from hypergan.checkpoints import _prune_run_checkpoints, prune_checkpoints
from hypergan.mirror import (
    DEFAULT_DRAIN_TIMEOUT,
    HEADER_CHUNK_SHA256,
    HEADER_OFFSET,
    HEADER_PROTOCOL_VERSION,
    HEADER_SESSION,
    HEADER_SHA256,
    MIRROR_API_PREFIX,
    MIRROR_STATE_FILE,
    MirrorConfig,
    MirrorProtocolError,
    RunRecorder,
    verify_bearer_token,
)
from hypergan.mirror.publisher import MirrorPublisher
from hypergan.observation_io import ObservationIO
from hypergan.run_controller import run_resume, run_train
from hypergan.run_state import EventJournal, atomic_json, validate_event_boundary
from hypergan.single_execution import SingleProcessExecution


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _wait_until(predicate, *, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def _make_catalog(run_dir: Path, metric_name: str = "loss/g_total") -> tuple[str, Path]:
    doc = {
        "schema_version": 1,
        "metrics": {
            metric_name: {
                "source": "g_loss",
                "label": "Generator total",
                "unit": "loss",
                "direction": "minimize",
            }
        },
    }
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    rev = _sha256(raw)
    path = run_dir / "metrics" / f"catalog-{rev}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw + b"\n")
    return rev, path


def _make_checkpoint(
    run_dir: Path,
    *,
    name: str,
    step: int,
    run_id: str,
    attempt_id: str,
    event_boundary: dict[str, Any] | None = None,
    payload_bytes: bytes | None = None,
    update_latest: bool = True,
) -> Path:
    ckpt_dir = run_dir / "checkpoints" / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_bytes = payload_bytes if payload_bytes is not None else f"state-step-{step}".encode("utf-8")
    (ckpt_dir / "state.pt").write_bytes(state_bytes)
    manifest = {
        "schema_version": 1,
        "kind": "hypergan-training-checkpoint",
        "run_id": run_id,
        "attempt_id": attempt_id,
        "step": step,
        "state_sha256": _sha256(state_bytes),
    }
    if event_boundary is not None:
        manifest["event_boundary"] = event_boundary
    atomic_json(ckpt_dir / "manifest.json", manifest)
    if update_latest:
        atomic_json(
            run_dir / "checkpoints" / "latest.json",
            {"schema_version": 1, "checkpoint": name, "step": step},
        )
    return ckpt_dir


def _tiny_cpu_config(steps: int = 8) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "test/mirror-tiny",
        "defaults": "particlegan",
        "data": {"factory": "gaussian_grid", "args": {"side": 4, "noise": 0.02}},
        "components": {
            "generator": {
                "factory": "hndl",
                "inputs": {"x": "latent"},
                "args": {
                    "input_shape": ["B", 4],
                    "output_shape": ["B", 2],
                    "source": "linear(16)\nleaky_relu(0.2)\nlinear()",
                },
            },
            "discriminator": {
                "factory": "hndl",
                "inputs": {"x": "candidate"},
                "args": {
                    "input_shape": ["B", 2],
                    "output_shape": ["B", 1],
                    "source": "linear(16)\nleaky_relu(0.2)\nlinear()",
                },
            },
        },
        "prior": {"kind": "particles", "args": {"num_particles": 64, "z_dim": 4}},
        "training": {
            "steps": steps,
            "batch_size": 8,
            "seed": 42,
            "device": "cpu",
            "ema": 0.99,
            "lr_anneal_start": 0.6,
            "lr_floor": 1.0,
        },
        "sampling": {"count": 16, "seed": 7},
    }


class MockMirrorServer:
    """In-process stdlib ThreadingHTTPServer backed by a real RunRecorder."""

    def __init__(
        self,
        runs_root: Path,
        *,
        token: str | None = None,
        port: int = 0,
        lease_seconds: float = 30.0,
        heartbeat_interval_override: float | None = None,
    ) -> None:
        self.runs_root = Path(runs_root)
        self.token = token
        self.recorder = RunRecorder(self.runs_root, lease_seconds=lease_seconds)
        self.heartbeat_interval_override = heartbeat_interval_override

        # Fault injection & telemetry hooks.
        self.lock = threading.Lock()
        self.fail_status: int | None = None
        self.malformed_response: bool = False
        self.stall_seconds: float = 0.0
        self.chunk_delay_seconds: float = 0.0
        self.counts: dict[str, int] = {
            "register": 0,
            "events": 0,
            "state": 0,
            "artifact_init": 0,
            "artifact_chunk": 0,
            "artifact_commit": 0,
            "checkpoint_commit": 0,
            "heartbeat": 0,
            "finish": 0,
        }
        self.uploaded_paths: list[str] = []
        self.chunk_events: list[tuple[str, int, int]] = []
        self.event_arrival_times: list[tuple[float, int]] = []
        self.timeline: list[tuple[str, Any]] = []
        self.fail_after_n_chunks: int | None = None
        self._chunk_counter: int = 0
        self._server_stop = threading.Event()
        self._active_sockets: set[socket.socket] = set()

        outer = self

        class _Server(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True
            block_on_close = False

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                super().setup()
                with outer.lock:
                    outer._active_sockets.add(self.connection)

            def finish(self) -> None:
                with outer.lock:
                    outer._active_sockets.discard(self.connection)
                super().finish()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    self.close_connection = True

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or "0")
                return self.rfile.read(length) if length > 0 else b""

            def _check_common(self) -> bool:
                if outer.stall_seconds > 0.0:
                    outer._server_stop.wait(timeout=outer.stall_seconds)
                if outer.malformed_response:
                    body = b"<<<not-valid-json>>>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return False
                if outer.fail_status is not None:
                    self._send_json(outer.fail_status, {"error": "injected failure", "code": "injected"})
                    return False
                if self.headers.get("Origin"):
                    self._send_json(403, {"error": "Origin header rejected", "code": "origin_forbidden"})
                    return False
                if outer.token is not None:
                    if not verify_bearer_token(self.headers.get("Authorization"), outer.token):
                        self._send_json(401, {"error": "Unauthorized", "code": "auth_error"})
                        return False
                assert self.headers.get(HEADER_PROTOCOL_VERSION) == "1"
                return True

            def _dispatch(self, method: str) -> None:
                raw_body = self._read_body()
                if not self._check_common():
                    return
                parsed = urlsplit(self.path)
                path = parsed.path
                prefix = f"{MIRROR_API_PREFIX}/runs/"
                if not path.startswith(prefix):
                    self._send_json(404, {"error": "Not found", "code": "not_found"})
                    return
                rest = path[len(prefix) :]
                parts = [unquote(p) for p in rest.split("/")]
                if len(parts) < 2:
                    self._send_json(404, {"error": "Not found", "code": "not_found"})
                    return
                run_id = parts[0]
                tail = parts[1:]
                session_id = self.headers.get(HEADER_SESSION)

                try:
                    if method == "POST" and tail == ["register"]:
                        body = json.loads(raw_body.decode("utf-8"))
                        resp = outer.recorder.register_run(
                            run_id,
                            remote_host=body.get("remote_host"),
                            remote_pid=body.get("remote_pid"),
                            remote_run_dir=body.get("remote_run_dir"),
                            lease_seconds=body.get("lease_seconds"),
                            checkpoints_policy=body.get("checkpoints_policy", "latest"),
                        )
                        if outer.heartbeat_interval_override is not None:
                            resp["heartbeat_interval_seconds"] = outer.heartbeat_interval_override
                        with outer.lock:
                            outer.counts["register"] += 1
                        self._send_json(200, resp)
                        return

                    if method == "POST" and tail == ["events"]:
                        data = raw_body
                        if self.headers.get("Content-Encoding", "").lower() == "gzip":
                            data = gzip.decompress(raw_body)
                        offset = int(self.headers.get(HEADER_OFFSET, "0"))
                        sha = self.headers.get(HEADER_SHA256)
                        resp = outer.recorder.append_events(
                            run_id,
                            data,
                            offset=offset,
                            sha256=sha,
                            session_id=session_id,
                        )
                        with outer.lock:
                            outer.counts["events"] += 1
                            outer.event_arrival_times.append((time.monotonic(), resp["accepted_offset"]))
                        self._send_json(200, resp)
                        return

                    if method == "PUT" and tail == ["state"]:
                        body = json.loads(raw_body.decode("utf-8"))
                        resp = outer.recorder.put_state_files(
                            run_id,
                            body.get("files", []),
                            session_id=session_id,
                        )
                        with outer.lock:
                            outer.counts["state"] += 1
                            outer.timeline.append(("state", list(resp.get("written", []))))
                        self._send_json(200, resp)
                        return

                    if method == "POST" and tail == ["artifacts", "init"]:
                        body = json.loads(raw_body.decode("utf-8"))
                        resp = outer.recorder.init_artifact(
                            run_id,
                            path=body["path"],
                            size=body["size"],
                            sha256=body["sha256"],
                            checkpoint_name=body.get("checkpoint_name"),
                            checkpoint_root=body.get("checkpoint_root"),
                            session_id=session_id,
                        )
                        with outer.lock:
                            outer.counts["artifact_init"] += 1
                            if not resp.get("already_exists"):
                                outer.uploaded_paths.append(body["path"])
                        self._send_json(200, resp)
                        return

                    if method == "PUT" and len(tail) == 3 and tail[0] == "artifacts" and tail[2] == "chunk":
                        upload_id = tail[1]
                        if outer.chunk_delay_seconds > 0.0:
                            outer._server_stop.wait(timeout=outer.chunk_delay_seconds)
                        with outer.lock:
                            outer._chunk_counter += 1
                            if outer.fail_after_n_chunks is not None and outer._chunk_counter == outer.fail_after_n_chunks:
                                self.close_connection = True
                                self._send_json(503, {"error": "transient chunk drop", "code": "transient"})
                                return
                        offset = int(self.headers.get(HEADER_OFFSET, "0"))
                        chunk_sha = self.headers.get(HEADER_CHUNK_SHA256)
                        resp = outer.recorder.append_artifact_chunk(
                            run_id,
                            upload_id,
                            raw_body,
                            offset=offset,
                            chunk_sha256=chunk_sha,
                            session_id=session_id,
                        )
                        with outer.lock:
                            outer.counts["artifact_chunk"] += 1
                            outer.chunk_events.append((upload_id, offset, len(raw_body)))
                        self._send_json(200, resp)
                        return

                    if method == "POST" and len(tail) == 3 and tail[0] == "artifacts" and tail[2] == "commit":
                        upload_id = tail[1]
                        body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                        resp = outer.recorder.commit_artifact(
                            run_id,
                            upload_id,
                            sha256=body.get("sha256"),
                            session_id=session_id,
                        )
                        with outer.lock:
                            outer.counts["artifact_commit"] += 1
                            outer.timeline.append(("artifact_commit", resp.get("path")))
                        self._send_json(200, resp)
                        return

                    if method == "POST" and len(tail) == 3 and tail[0] == "checkpoints" and tail[2] == "commit":
                        ckpt_name = tail[1]
                        body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                        resp = outer.recorder.commit_checkpoint(
                            run_id,
                            ckpt_name,
                            checkpoint_root=body.get("checkpoint_root", "checkpoints"),
                            update_latest=body.get("update_latest", True),
                            latest=body.get("latest"),
                            session_id=session_id,
                        )
                        with outer.lock:
                            outer.counts["checkpoint_commit"] += 1
                        self._send_json(200, resp)
                        return

                    if method == "POST" and tail == ["heartbeat"]:
                        body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                        resp = outer.recorder.heartbeat(
                            run_id,
                            session_id=session_id or "",
                            lease_seconds=body.get("lease_seconds"),
                        )
                        with outer.lock:
                            outer.counts["heartbeat"] += 1
                        self._send_json(200, resp)
                        return

                    if method == "POST" and tail == ["finish"]:
                        body = json.loads(raw_body.decode("utf-8")) if raw_body else {}
                        resp = outer.recorder.finish_run(
                            run_id,
                            session_id=session_id,
                            status=body.get("status", "complete"),
                            reason=body.get("reason"),
                        )
                        with outer.lock:
                            outer.counts["finish"] += 1
                            outer.timeline.append(("finish", body.get("status", "complete")))
                        self._send_json(200, resp)
                        return

                    self._send_json(404, {"error": f"Unknown route: {path}", "code": "not_found"})
                except MirrorProtocolError as exc:
                    self._send_json(exc.status_code, exc.to_payload())
                except Exception as exc:
                    self._send_json(500, {"error": f"{type(exc).__name__}: {exc}", "code": "internal_error"})

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_PUT(self) -> None:
                self._dispatch("PUT")

        self.httpd = _Server(("127.0.0.1", port), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server_stop.set()
        with self.lock:
            sockets = list(self._active_sockets)
            self._active_sockets.clear()
        for conn in sockets:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=2.0)
        self.recorder.close()

    def __enter__(self) -> MockMirrorServer:
        return self

    def __exit__(self, *unused: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 1. Byte-exact events.jsonl + validate_event_boundary + auth hygiene
# ---------------------------------------------------------------------------


def test_live_events_byte_exact_and_checkpoint_boundary_validation(tmp_path):
    master_dir = tmp_path / "master_run"
    attempt_dir = master_dir / "attempts" / "0001-att"
    attempt_dir.mkdir(parents=True)
    mirror_root = tmp_path / "mirror_runs"

    run_id = "run-live-exact"
    attempt_id = "0001-att"
    token = "super-secret-mirror-token-123"
    cat_rev, _ = _make_catalog(master_dir)

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "run_dir": str(master_dir),
        "metrics_catalog": cat_rev,
        "status": "running",
        "steps": 0,
    }
    atomic_json(master_dir / "manifest.json", manifest)
    atomic_json(attempt_dir / "manifest.json", manifest)

    with MockMirrorServer(mirror_root, token=token) as server:
        cfg = MirrorConfig(url=server.url, checkpoints="latest", token=token, drain_timeout=5.0)
        publisher = MirrorPublisher(
            master_dir,
            cfg,
            run_id=run_id,
            telemetry_min_interval=0.05,
        )
        journal = ObservationIO(master_dir, attempt_dir, on_write=publisher.notify)
        try:
            publisher.start()
            for step in range(1, 16):
                assert journal.append(
                    {
                        "schema_version": 2,
                        "event": "train",
                        "run_id": run_id,
                        "stream_id": "training",
                        "stream_generation": run_id,
                        "catalog": cat_rev,
                        "attempt_id": attempt_id,
                        "sequence": step,
                        "step": step,
                        "seconds": step * 0.1,
                        "metrics": {"loss/g_total": 1.0 / step},
                    },
                    wait=True,
                )
            boundary = journal.commit_boundary()
            ckpt_name = f"{attempt_id}-step-00000015-aabbccddeeff"
            _make_checkpoint(
                master_dir,
                name=ckpt_name,
                step=15,
                run_id=run_id,
                attempt_id=attempt_id,
                event_boundary=boundary,
                payload_bytes=b"checkpoint-tensor-payload" * 2048,
            )
            manifest["steps"] = 15
            manifest["status"] = "complete"
            manifest["checkpoint_path"] = str(master_dir / "checkpoints" / ckpt_name)
            journal.publish(manifest, wait=True)
            atomic_json(master_dir / "summary.json", {"run_id": run_id, "step": 15, "status": "complete"})
            publisher.notify()
        finally:
            journal.close()
            final_status = publisher.close(final_status="complete", reason="done")

        # Secret hygiene: bearer token never appears in status or mirror.json
        assert token not in json.dumps(final_status)
        mirrored_dir = mirror_root / run_id
        mirror_doc = json.loads((mirrored_dir / MIRROR_STATE_FILE).read_text(encoding="utf-8"))
        assert token not in json.dumps(mirror_doc)
        assert mirror_doc["state"] == "finished"
        assert mirror_doc["connected"] is False

        # Byte-exact events.jsonl replication
        assert (mirrored_dir / "events.jsonl").read_bytes() == (master_dir / "events.jsonl").read_bytes()

        # validate_event_boundary passes cleanly on mirrored checkpoint
        mirrored_ckpt_manifest = json.loads(
            (mirrored_dir / "checkpoints" / ckpt_name / "manifest.json").read_text(encoding="utf-8")
        )
        validate_event_boundary(mirrored_dir, mirrored_ckpt_manifest)

        # Latest pointer and path rewriting verified
        latest_doc = json.loads((mirrored_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        assert latest_doc["checkpoint"] == ckpt_name
        mirrored_manifest = json.loads((mirrored_dir / "manifest.json").read_text(encoding="utf-8"))
        assert mirrored_manifest["run_dir"] == str(mirrored_dir.resolve())
        assert mirrored_manifest["checkpoint_path"] == str((mirrored_dir / "checkpoints" / ckpt_name).resolve())


# ---------------------------------------------------------------------------
# 2. Reconnect & resume: zero duplicate events, zero re-uploads, chunk resume
# ---------------------------------------------------------------------------


def test_reconnect_and_resume_no_duplicates_or_reuploads(tmp_path):
    master_dir = tmp_path / "master_reconnect"
    master_dir.mkdir()
    mirror_root = tmp_path / "mirror_reconnect"
    run_id = "run-reconnect-1"
    attempt_id = "0001-att"
    cat_rev, _ = _make_catalog(master_dir)

    journal = EventJournal(master_dir)
    for step in range(1, 6):
        journal.append(
            {
                "schema_version": 2,
                "event": "train",
                "run_id": run_id,
                "catalog": cat_rev,
                "attempt_id": attempt_id,
                "sequence": step,
                "step": step,
                "seconds": float(step),
            }
        )
    boundary = journal.commit_boundary()
    ckpt_name = f"{attempt_id}-step-00000005-112233445566"
    _make_checkpoint(
        master_dir,
        name=ckpt_name,
        step=5,
        run_id=run_id,
        attempt_id=attempt_id,
        event_boundary=boundary,
        payload_bytes=b"A" * 16384,
    )
    gen_dir = master_dir / "previews" / "000000000001-att-step00000005-abc"
    gen_dir.mkdir(parents=True)
    (gen_dir / "grid.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"P" * 4096)

    # Start Mirror #1 on an ephemeral port, mirror initial run state, then shut it down.
    server1 = MockMirrorServer(mirror_root)
    port = server1.port
    cfg = MirrorConfig(url=server1.url, checkpoints="all", drain_timeout=5.0)
    publisher = MirrorPublisher(master_dir, cfg, run_id=run_id, telemetry_min_interval=0.05, chunk_size=4096)
    publisher.start()
    try:
        assert _wait_until(
            lambda: (mirror_root / run_id / "checkpoints" / ckpt_name / "state.pt").is_file()
            and (mirror_root / run_id / "previews" / gen_dir.name / "grid.png").is_file()
            and (mirror_root / run_id / "events.jsonl").exists()
            and (mirror_root / run_id / "events.jsonl").stat().st_size == (master_dir / "events.jsonl").stat().st_size,
            timeout=5.0,
        )
        server1.close()

        # Append more events while server is offline.
        for step in range(6, 11):
            journal.append(
                {
                    "schema_version": 2,
                    "event": "train",
                    "run_id": run_id,
                    "catalog": cat_rev,
                    "attempt_id": attempt_id,
                    "sequence": step,
                    "step": step,
                    "seconds": float(step),
                }
            )
        publisher.notify()
        time.sleep(0.2)

        # Restart Mirror #2 on the SAME runs_root and SAME port.
        with MockMirrorServer(mirror_root, port=port) as server2:
            publisher.notify()
            assert _wait_until(
                lambda: (mirror_root / run_id / "events.jsonl").stat().st_size == (master_dir / "events.jsonl").stat().st_size,
                timeout=8.0,
            )
            publisher.close(final_status="complete")
            # Zero duplicate events!
            assert (mirror_root / run_id / "events.jsonl").read_bytes() == (master_dir / "events.jsonl").read_bytes()
            # Zero re-uploads of already-committed checkpoint or preview PNG on server2!
            assert server2.counts["artifact_chunk"] == 0
            assert server2.counts["checkpoint_commit"] == 0
    finally:
        publisher.close(drain_timeout=0.5)


def test_chunked_artifact_resumes_from_partial_staging(tmp_path):
    master_dir = tmp_path / "master_chunk_resume"
    master_dir.mkdir()
    mirror_root = tmp_path / "mirror_chunk_resume"
    run_id = "run-chunk-resume"
    bundle_bytes = os.urandom(32 * 1024)
    (master_dir / "model.pt").write_bytes(bundle_bytes)
    (master_dir / "model.sha256").write_text(_sha256(bundle_bytes) + "\n", encoding="utf-8")

    with MockMirrorServer(mirror_root) as server:
        # Drop the 3rd chunk (offset 8192) once; publisher must resume from offset 8192 without re-uploading chunks 0..1!
        server.fail_after_n_chunks = 3
        cfg = MirrorConfig(url=server.url, checkpoints="bundle", drain_timeout=5.0)
        pub = MirrorPublisher(master_dir, cfg, run_id=run_id, chunk_size=4096, telemetry_min_interval=0.05)
        pub.start()
        try:
            assert _wait_until(lambda: (mirror_root / run_id / "model.pt").is_file(), timeout=8.0)
            pub.close(final_status="complete")
        finally:
            pub.close(drain_timeout=0.5)

        assert (mirror_root / run_id / "model.pt").read_bytes() == bundle_bytes
        # 32 KiB / 4 KiB = 8 chunks for model.pt; chunk 0 and chunk 1 were NOT re-sent after chunk 2 failed once.
        model_pt_uid = hashlib.sha256(
            f"model.pt\0{len(bundle_bytes)}\0{_sha256(bundle_bytes)}".encode("utf-8")
        ).hexdigest()[:32]
        model_offsets = [off for uid, off, _ in server.chunk_events if uid == model_pt_uid]
        assert model_offsets == [0, 4096, 8192, 12288, 16384, 20480, 24576, 28672]


# ---------------------------------------------------------------------------
# 3. Strict ordering fidelity (catalogs, previews, evaluations)
# ---------------------------------------------------------------------------


def test_ordering_fidelity_catalog_previews_and_evaluations(tmp_path):
    master_dir = tmp_path / "master_order"
    master_dir.mkdir()
    mirror_root = tmp_path / "mirror_order"
    run_id = "run-ordering-1"
    attempt_id = "0001-att"

    train_cat, _ = _make_catalog(master_dir, "loss/g_total")
    eval_cat, _ = _make_catalog(master_dir, "eval/fid")

    # Write events referencing train_cat + manifest referencing train_cat.
    journal = EventJournal(master_dir)
    journal.append(
        {
            "schema_version": 2,
            "event": "train",
            "run_id": run_id,
            "catalog": train_cat,
            "attempt_id": attempt_id,
            "sequence": 1,
            "step": 1,
            "seconds": 0.1,
        }
    )
    atomic_json(
        master_dir / "manifest.json",
        {"schema_version": 1, "run_id": run_id, "attempt_id": attempt_id, "metrics_catalog": train_cat, "steps": 1},
    )

    # Write preview files + previews/index.json referencing absolute local paths.
    gen_name = "000000000001-att-step00000001-deadbeef"
    gen_dir = master_dir / "previews" / gen_name
    gen_dir.mkdir(parents=True)
    png_path = gen_dir / "grid.png"
    meta_path = gen_dir / "preview.json"
    png_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"X" * 2048)
    atomic_json(meta_path, {"step": 1, "name": "g"})
    atomic_json(
        master_dir / "previews" / "index.json",
        {
            "schema_version": 1,
            "previews": [
                {
                    "step": 1,
                    "path": str(meta_path),
                    "image_grid": {"path": str(png_path)},
                }
            ],
        },
    )

    # Write evaluation files (progress.json, events.jsonl, receipt.json, stream.json).
    eval_id = "step-00000001-eval1"
    eval_dir = master_dir / "metrics" / "evaluations" / eval_id
    eval_dir.mkdir(parents=True)
    atomic_json(eval_dir / "progress.json", {"status": "complete", "progress": 1.0})
    (eval_dir / "events.jsonl").write_text(
        json.dumps({"event": "eval", "step": 1, "catalog": eval_cat, "metrics": {"eval/fid": 12.3}}) + "\n",
        encoding="utf-8",
    )
    atomic_json(eval_dir / "receipt.json", {"schema_version": 1, "status": "complete", "step": 1, "catalog": eval_cat})
    atomic_json(eval_dir / "stream.json", {"schema_version": 1, "evaluation_id": eval_id, "status": "complete"})

    with MockMirrorServer(mirror_root) as server:
        cfg = MirrorConfig(url=server.url, checkpoints="none", drain_timeout=5.0)
        pub = MirrorPublisher(master_dir, cfg, run_id=run_id, telemetry_min_interval=0.05)
        pub.start()
        try:
            mirrored = mirror_root / run_id
            assert _wait_until(
                lambda: (mirrored / "previews" / "index.json").is_file()
                and (mirrored / "metrics" / "evaluations" / eval_id / "stream.json").is_file()
                and (mirrored / "events.jsonl").is_file(),
                timeout=5.0,
            )
            pub.close(final_status="complete")
        finally:
            pub.close(drain_timeout=0.5)

        mirrored = mirror_root / run_id
        assert (mirrored / "metrics" / f"catalog-{train_cat}.json").is_file()
        assert (mirrored / "metrics" / f"catalog-{eval_cat}.json").is_file()
        assert (mirrored / "previews" / gen_name / "grid.png").read_bytes() == png_path.read_bytes()
        assert (mirrored / "previews" / gen_name / "preview.json").is_file()
        mirrored_idx = json.loads((mirrored / "previews" / "index.json").read_text(encoding="utf-8"))
        assert mirrored_idx["previews"][0]["path"] == str((mirrored / "previews" / gen_name / "preview.json").resolve())
        assert mirrored_idx["previews"][0]["image_grid"]["path"] == str(
            (mirrored / "previews" / gen_name / "grid.png").resolve()
        )
        assert (mirrored / "metrics" / "evaluations" / eval_id / "events.jsonl").is_file()
        assert (mirrored / "metrics" / "evaluations" / eval_id / "receipt.json").is_file()
        assert (mirrored / "metrics" / "evaluations" / eval_id / "stream.json").is_file()


# ---------------------------------------------------------------------------
# 4. Checkpoint policies (`latest` supersede, `all` pin + timeout, `bundle`, `none`)
# ---------------------------------------------------------------------------


def test_checkpoint_policy_latest_supersedes_older_inflight(tmp_path):
    master_dir = tmp_path / "master_latest_supersede"
    master_dir.mkdir()
    mirror_root = tmp_path / "mirror_latest_supersede"
    run_id = "run-latest-sup"
    attempt_id = "0001-att"

    ckpt1 = f"{attempt_id}-step-00000010-111111111111"
    ckpt2 = f"{attempt_id}-step-00000020-222222222222"
    _make_checkpoint(
        master_dir,
        name=ckpt1,
        step=10,
        run_id=run_id,
        attempt_id=attempt_id,
        payload_bytes=b"1" * (64 * 1024),
    )

    with MockMirrorServer(mirror_root) as server:
        # Slow chunk uploads so ckpt1 is definitely mid-upload when ckpt2 arrives.
        server.chunk_delay_seconds = 0.08
        cfg = MirrorConfig(url=server.url, checkpoints="latest", drain_timeout=5.0)
        pub = MirrorPublisher(master_dir, cfg, run_id=run_id, chunk_size=4096, telemetry_min_interval=0.05)
        pub.start()
        try:
            assert _wait_until(lambda: server.counts["artifact_chunk"] >= 1, timeout=5.0)
            # Latest mode must never pin checkpoints.
            assert pub.pinned_checkpoints() == frozenset()

            # Commit newer ckpt2 locally and remove throttle so ckpt2 finishes quickly.
            _make_checkpoint(
                master_dir,
                name=ckpt2,
                step=20,
                run_id=run_id,
                attempt_id=attempt_id,
                payload_bytes=b"2" * (16 * 1024),
            )
            server.chunk_delay_seconds = 0.0
            pub.notify()

            assert _wait_until(
                lambda: (mirror_root / run_id / "checkpoints" / ckpt2 / "state.pt").is_file(),
                timeout=5.0,
            )
            pub.close(final_status="complete")
        finally:
            pub.close(drain_timeout=0.5)

        # ckpt1 was superseded before commit; ckpt2 is committed and latest.json points to ckpt2!
        assert not (mirror_root / run_id / "checkpoints" / ckpt1).exists()
        assert (mirror_root / run_id / "checkpoints" / ckpt2 / "state.pt").is_file()
        latest = json.loads((mirror_root / run_id / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        assert latest["checkpoint"] == ckpt2


def test_checkpoint_policy_all_pinning_and_pin_timeout_expiry(tmp_path):
    master_dir = tmp_path / "master_all_pin"
    master_dir.mkdir()
    mirror_root = tmp_path / "mirror_all_pin"
    run_id = "run-all-pin"
    attempt_id = "0001-att"

    atomic_json(master_dir / "manifest.json", {"schema_version": 1, "run_id": run_id, "attempt_id": attempt_id})
    ckpt1 = f"{attempt_id}-step-00000010-aaaaaaaaaaaa"
    ckpt2 = f"{attempt_id}-step-00000020-bbbbbbbbbbbb"
    ckpt3 = f"{attempt_id}-step-00000030-cccccccccccc"
    _make_checkpoint(master_dir, name=ckpt1, step=10, run_id=run_id, attempt_id=attempt_id)
    _make_checkpoint(master_dir, name=ckpt2, step=20, run_id=run_id, attempt_id=attempt_id)
    _make_checkpoint(master_dir, name=ckpt3, step=30, run_id=run_id, attempt_id=attempt_id)

    # Dead port so network cannot upload; verify at most 1 pin + pin_timeout expiry prevents disk fill!
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    dead_port = sock.getsockname()[1]
    sock.close()

    cfg = MirrorConfig(url=f"http://127.0.0.1:{dead_port}", checkpoints="all", drain_timeout=0.3)
    pub = MirrorPublisher(master_dir, cfg, run_id=run_id, pin_timeout=0.45, telemetry_min_interval=0.05)
    pub.start()
    try:
        assert _wait_until(lambda: len(pub.pinned_checkpoints()) == 1, timeout=3.0)
        pinned = pub.pinned_checkpoints()
        assert pinned == frozenset({ckpt1})

        # Under latest_only pruning, ckpt1 is protected by pinned_upload, ckpt3 by latest, ckpt2 is pruned!
        report1 = _prune_run_checkpoints(
            master_dir,
            policy={"latest_only": True},
            dry_run=False,
            extra_pinned=pub.pinned_checkpoints,
        )
        assert (master_dir / "checkpoints" / ckpt1).is_dir()
        assert not (master_dir / "checkpoints" / ckpt2).exists()
        assert (master_dir / "checkpoints" / ckpt3).is_dir()
        ckpt1_retained = next(item for item in report1["retained"] if item["name"] == ckpt1)
        assert "pinned_upload" in ckpt1_retained["reasons"]

        # Wait past pin_timeout: pin expires cleanly so dead network can NEVER fill disk!
        time.sleep(0.55)
        assert pub.pinned_checkpoints() == frozenset()
        report2 = prune_checkpoints(master_dir, policy={"latest_only": True}, dry_run=False, extra_pinned=pub.pinned_checkpoints)
        assert not (master_dir / "checkpoints" / ckpt1).exists()
        assert (master_dir / "checkpoints" / ckpt3).is_dir()
        assert any(d["name"] == ckpt1 for d in report2["deleted"])
    finally:
        pub.close(drain_timeout=0.2)

    # Now verify healthy `all` mode uploads multiple checkpoints and unpins after completion!
    master_dir2 = tmp_path / "master_all_healthy"
    master_dir2.mkdir()
    _make_checkpoint(master_dir2, name=ckpt1, step=10, run_id=run_id, attempt_id=attempt_id)
    _make_checkpoint(master_dir2, name=ckpt2, step=20, run_id=run_id, attempt_id=attempt_id)
    with MockMirrorServer(mirror_root) as server:
        pub2 = MirrorPublisher(
            master_dir2,
            MirrorConfig(url=server.url, checkpoints="all", drain_timeout=5.0),
            run_id=run_id,
            telemetry_min_interval=0.05,
        )
        pub2.start()
        try:
            assert _wait_until(
                lambda: (mirror_root / run_id / "checkpoints" / ckpt1 / "state.pt").is_file()
                and (mirror_root / run_id / "checkpoints" / ckpt2 / "state.pt").is_file(),
                timeout=5.0,
            )
            assert _wait_until(lambda: pub2.pinned_checkpoints() == frozenset(), timeout=2.0)
            pub2.close(final_status="complete")
        finally:
            pub2.close(drain_timeout=0.5)


def test_checkpoint_policy_bundle_and_none(tmp_path):
    for policy in ("bundle", "none"):
        master_dir = tmp_path / f"master_{policy}"
        master_dir.mkdir()
        mirror_root = tmp_path / f"mirror_{policy}"
        run_id = f"run-policy-{policy}"
        attempt_id = "0001-att"
        cat_rev, _ = _make_catalog(master_dir)
        journal = EventJournal(master_dir)
        journal.append({"schema_version": 2, "event": "train", "run_id": run_id, "catalog": cat_rev, "attempt_id": attempt_id, "sequence": 1, "step": 1, "seconds": 0.1})

        bundle_data = b"ema-bundle-weights" * 256
        (master_dir / "model.pt").write_bytes(bundle_data)
        (master_dir / "model.sha256").write_text(_sha256(bundle_data) + "\n", encoding="utf-8")
        ckpt_name = f"{attempt_id}-step-00000001-123456789abc"
        _make_checkpoint(master_dir, name=ckpt_name, step=1, run_id=run_id, attempt_id=attempt_id)

        with MockMirrorServer(mirror_root) as server:
            pub = MirrorPublisher(
                master_dir,
                MirrorConfig(url=server.url, checkpoints=policy, drain_timeout=5.0),
                run_id=run_id,
                telemetry_min_interval=0.05,
            )
            pub.start()
            try:
                assert _wait_until(lambda: (mirror_root / run_id / "events.jsonl").is_file(), timeout=5.0)
                if policy == "bundle":
                    assert _wait_until(lambda: (mirror_root / run_id / "model.pt").is_file(), timeout=5.0)
                pub.close(final_status="complete")
            finally:
                pub.close(drain_timeout=0.5)

            mirrored = mirror_root / run_id
            assert not (mirrored / "checkpoints" / ckpt_name).exists()
            if policy == "bundle":
                assert (mirrored / "model.pt").read_bytes() == bundle_data
                assert (mirrored / "model.sha256").is_file()
            else:
                assert not (mirrored / "model.pt").exists()
                assert not (mirrored / "model.sha256").exists()


# ---------------------------------------------------------------------------
# 5. Bidirectional control command roundtrip + idempotent deduplication
# ---------------------------------------------------------------------------


def test_bidirectional_control_commands_and_deduplication(tmp_path):
    master_dir = tmp_path / "master_ctrl"
    master_dir.mkdir()
    mirror_root = tmp_path / "mirror_ctrl"
    run_id = "run-control-1"
    attempt_id = "0001-att"
    atomic_json(master_dir / "manifest.json", {"schema_version": 1, "run_id": run_id, "attempt_id": attempt_id, "steps": 5})

    with MockMirrorServer(mirror_root, heartbeat_interval_override=0.08) as server:
        pub = MirrorPublisher(
            master_dir,
            MirrorConfig(url=server.url, checkpoints="none", drain_timeout=5.0),
            run_id=run_id,
            telemetry_min_interval=0.05,
        )
        pub.start()
        try:
            assert _wait_until(lambda: (mirror_root / run_id / "manifest.json").is_file(), timeout=5.0)

            # Enqueue checkpoint, sample, and stop commands on Mirror.
            server.recorder.enqueue_command(run_id, {"action": "checkpoint", "request_id": "req-ckpt-1"})
            server.recorder.enqueue_command(run_id, {"action": "sample", "request_id": "req-sample-1"})
            server.recorder.enqueue_command(run_id, {"action": "stop", "request_id": "req-stop-1"})

            # Master publisher receives all 3 via heartbeat and writes them into local pending/.
            assert _wait_until(
                lambda: len(run_requests.pending_requests(master_dir)) == 3,
                timeout=5.0,
            )
            # Let several more heartbeats run while requests are still pending: deduplication prevents re-submission.
            hb_before = server.counts["heartbeat"]
            assert _wait_until(lambda: server.counts["heartbeat"] >= hb_before + 3, timeout=3.0)
            assert pub.status()["commands_received"] == 3

            # Master executes and acknowledges all 3 requests locally.
            run_requests.acknowledge_request(
                master_dir, "req-ckpt-1", status="succeeded", attempt_id=attempt_id,
                checkpoint_path=str(master_dir / "checkpoints" / "c1"), step=5,
            )
            run_requests.acknowledge_request(
                master_dir, "req-sample-1", status="succeeded", attempt_id=attempt_id,
                preview_path=str(master_dir / "previews" / "p1.png"), step=5,
            )
            run_requests.acknowledge_request(
                master_dir, "req-stop-1", status="succeeded", attempt_id=attempt_id,
                checkpoint_path=str(master_dir / "checkpoints" / "c1"), step=5,
            )
            pub.notify()

            # Receipts propagate back to Mirror and clear Mirror's pending queue!
            assert _wait_until(lambda: server.recorder.pending_commands(run_id) == [], timeout=5.0)
            for req_id in ("req-ckpt-1", "req-sample-1", "req-stop-1"):
                st = run_requests.request_status(mirror_root / run_id, req_id)
                assert st["status"] == "succeeded"
                assert st["step"] == 5

            pub.close(final_status="stopped", reason="stop_request")
        finally:
            pub.close(drain_timeout=0.5)


# ---------------------------------------------------------------------------
# 6. Total fault isolation: refused, 500, malformed, hung timeout
# ---------------------------------------------------------------------------


def test_fault_isolation_refused_500_malformed_and_timeout(tmp_path):
    # 6a. Connection refused never raises and closes immediately.
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    dead_port = sock.getsockname()[1]
    sock.close()

    run_dir = tmp_path / "run_refused"
    run_dir.mkdir()
    pub = MirrorPublisher(
        run_dir,
        MirrorConfig(url=f"http://127.0.0.1:{dead_port}", drain_timeout=0.4),
        run_id="run-refused",
    )
    pub.start()
    pub.notify()
    time.sleep(0.15)
    t0 = time.monotonic()
    st = pub.close(drain_timeout=0.4)
    assert (time.monotonic() - t0) < 1.2
    assert st["closed"] is True
    assert st["connected"] is False

    # 6b. HTTP 500 + malformed response never crash daemon and recover once healthy!
    run_dir2 = tmp_path / "run_faults"
    run_dir2.mkdir()
    mirror_root = tmp_path / "mirror_faults"
    atomic_json(run_dir2 / "summary.json", {"status": "running", "step": 1})

    with MockMirrorServer(mirror_root) as server:
        server.fail_status = 500
        pub2 = MirrorPublisher(
            run_dir2,
            MirrorConfig(url=server.url, drain_timeout=2.0),
            run_id="run-faults",
            telemetry_min_interval=0.05,
        )
        pub2.start()
        try:
            assert _wait_until(lambda: pub2.status()["consecutive_errors"] >= 1, timeout=3.0)
            server.fail_status = None
            server.malformed_response = True
            time.sleep(0.7)
            assert pub2.status()["running"] is True

            # Recover to healthy 200 -> data lands cleanly!
            server.malformed_response = False
            assert _wait_until(lambda: (mirror_root / "run-faults" / "summary.json").is_file(), timeout=6.0)
            pub2.close(final_status="complete")
        finally:
            pub2.close(drain_timeout=0.5)

    # 6c. Hung / 5s-stalled server: close(drain_timeout=0.4) exits cleanly within < 1.2s!
    run_dir3 = tmp_path / "run_hung"
    run_dir3.mkdir()
    mirror_root3 = tmp_path / "mirror_hung"
    with MockMirrorServer(mirror_root3) as hung_server:
        hung_server.stall_seconds = 5.0
        pub3 = MirrorPublisher(
            run_dir3,
            MirrorConfig(url=hung_server.url, drain_timeout=0.4),
            run_id="run-hung",
            telemetry_timeout=10.0,
        )
        pub3.start()
        time.sleep(0.15)
        t0 = time.monotonic()
        st3 = pub3.close(drain_timeout=0.4)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.2, f"close() hung for {elapsed:.2f}s on stalled server"
        assert st3["closed"] is True


# ---------------------------------------------------------------------------
# 7. ObservationIO.on_write background-thread & error isolation test
# ---------------------------------------------------------------------------


def test_observation_io_on_write_background_thread_and_error_isolation(tmp_path):
    attempt_dir = tmp_path / "attempt"
    attempt_dir.mkdir()
    main_tid = threading.get_ident()
    callback_tids: list[int] = []
    call_count = 0

    def flaky_callback() -> None:
        nonlocal call_count
        call_count += 1
        callback_tids.append(threading.get_ident())
        if call_count == 1:
            raise RuntimeError("simulated callback error")

    io = ObservationIO(tmp_path, attempt_dir, on_write=flaky_callback)
    try:
        assert io.append({"schema_version": 2, "run_id": "r", "attempt_id": "a", "sequence": 1, "event": "train", "step": 1})
        io.publish({"steps": 1}, wait=True)
        boundary = io.commit_boundary()
        assert boundary["step"] == 1
        assert not io.failed
    finally:
        io.close()

    assert call_count >= 1
    assert all(tid != main_tid for tid in callback_tids)


# ---------------------------------------------------------------------------
# 8. run_controller.run_train + run_resume mirror integration
# ---------------------------------------------------------------------------


def test_run_controller_train_and_resume_with_mirror(tmp_path):
    run_dir = tmp_path / "train_run"
    mirror_root = tmp_path / "mirror_runs"
    cfg = _tiny_cpu_config(steps=6)

    with MockMirrorServer(mirror_root, token="ctrl-tok") as server:
        mirror_cfg = MirrorConfig(url=server.url, checkpoints="latest", token="ctrl-tok", drain_timeout=5.0)
        manifest1 = run_train(
            cfg,
            run_dir,
            steps=4,
            checkpoint_every=2,
            preview_every=0,
            execution_factory=SingleProcessExecution,
            mirror=mirror_cfg,
        )
        run_id = manifest1["run_id"]
        mirrored = mirror_root / run_id

        assert manifest1["status"] == "complete"
        assert (mirrored / "events.jsonl").read_bytes() == (run_dir / "events.jsonl").read_bytes()
        assert (mirrored / "manifest.json").is_file()
        assert (mirrored / "summary.json").is_file()
        latest_doc = json.loads((mirrored / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        ckpt_manifest = json.loads(
            (mirrored / "checkpoints" / latest_doc["checkpoint"] / "manifest.json").read_text(encoding="utf-8")
        )
        validate_event_boundary(mirrored, ckpt_manifest)
        mirror_state1 = json.loads((mirrored / MIRROR_STATE_FILE).read_text(encoding="utf-8"))
        assert mirror_state1["state"] == "finished"

        # Now resume to step 6 passing URL string + HYPERGAN_MIRROR_TOKEN env var!
        old_env = os.environ.get("HYPERGAN_MIRROR_TOKEN")
        os.environ["HYPERGAN_MIRROR_TOKEN"] = "ctrl-tok"
        try:
            manifest2 = run_resume(
                run_dir,
                config_path=cfg,
                steps=6,
                checkpoint_every=2,
                preview_every=0,
                execution_factory=SingleProcessExecution,
                mirror=server.url,
            )
        finally:
            if old_env is None:
                os.environ.pop("HYPERGAN_MIRROR_TOKEN", None)
            else:
                os.environ["HYPERGAN_MIRROR_TOKEN"] = old_env

        assert manifest2["status"] == "complete"
        assert manifest2["steps"] == 6
        assert (mirrored / "events.jsonl").read_bytes() == (run_dir / "events.jsonl").read_bytes()
        latest_doc2 = json.loads((mirrored / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        assert latest_doc2["step"] == 6
        ckpt_manifest2 = json.loads(
            (mirrored / "checkpoints" / latest_doc2["checkpoint"] / "manifest.json").read_text(encoding="utf-8")
        )
        validate_event_boundary(mirrored, ckpt_manifest2)


def test_run_controller_skips_mirror_for_follower_and_federated_worker():
    from types import SimpleNamespace
    from hypergan.run_controller import _resolve_mirror_config

    cfg = MirrorConfig(url="http://127.0.0.1:8766")
    # Node 0 resolves normally
    resolved = _resolve_mirror_config(cfg, node_rank=0)
    assert resolved is not None
    assert resolved.url == "http://127.0.0.1:8766"
    # Replicated follower (node_rank > 0) never activates mirror
    assert _resolve_mirror_config(cfg, node_rank=1) is None
    # Federated worker never activates mirror
    assert _resolve_mirror_config(cfg, execution=SimpleNamespace(role="worker"), node_rank=0) is None
    assert _resolve_mirror_config(
        cfg,
        execution=SimpleNamespace(_federated_config=SimpleNamespace(role="worker")),
        node_rank=0,
    ) is None
    # Federated master activates mirror normally
    assert _resolve_mirror_config(
        cfg,
        execution=SimpleNamespace(_federated_config=SimpleNamespace(role="master")),
        node_rank=0,
    ) is not None


# ---------------------------------------------------------------------------
# 9. End-of-run rapid preview PNG + artifacts/index.json burst drain regressions
# ---------------------------------------------------------------------------


def _write_preview_card(
    run_dir: Path,
    *,
    seq: int,
    step: int,
    name: str,
    png_payload: bytes,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    gen_name = f"{seq:012d}-0001-att-step{step:08d}-{name}"
    gen_dir = run_dir / "previews" / gen_name
    gen_dir.mkdir(parents=True, exist_ok=True)
    png_path = gen_dir / "grid.png"
    png_path.write_bytes(png_payload)
    png_sha = _sha256(png_payload)
    preview_doc = {
        "schema_version": 1,
        "step": step,
        "name": name,
        "image_grid": {
            "path": f"previews/{gen_name}/grid.png",
            "bytes": len(png_payload),
            "sha256": png_sha,
            "media_type": "image/png",
        },
    }
    preview_json_bytes = (json.dumps(preview_doc, separators=(",", ":")) + "\n").encode("utf-8")
    (gen_dir / "preview.json").write_bytes(preview_json_bytes)
    record = {
        "schema_version": 1,
        "step": step,
        "name": name,
        "path": f"previews/{gen_name}/preview.json",
        "bytes": len(preview_json_bytes),
        "sha256": _sha256(preview_json_bytes),
        "image_grid": preview_doc["image_grid"],
    }
    atomic_json(gen_dir / "manifest.json", record)
    records.append(record)
    atomic_json(
        run_dir / "previews" / "index.json",
        {
            "schema_version": 1,
            "kind": "ema-preview-index",
            "run_id": "run-burst",
            "previews": list(records),
        },
    )
    return record


def test_rapid_end_of_run_preview_and_artifact_burst_flushes_before_finish(tmp_path):
    """Regression: rapid end-of-run preview PNG + artifacts/index.json burst followed
    immediately by close() must flush 100% of PNGs, artifacts, and updated indexes
    strictly before /finish (using default 30s drain timeout)."""
    master_dir = tmp_path / "master_burst"
    master_dir.mkdir()
    mirror_root = tmp_path / "mirror_burst"
    run_id = "run-end-burst"
    attempt_id = "0001-att"
    cat_rev, _ = _make_catalog(master_dir)

    journal = EventJournal(master_dir)
    journal.append(
        {
            "schema_version": 2,
            "event": "start",
            "run_id": run_id,
            "catalog": cat_rev,
            "attempt_id": attempt_id,
            "sequence": 1,
            "step": 0,
            "seconds": 0.0,
        }
    )
    atomic_json(
        master_dir / "manifest.json",
        {"schema_version": 1, "run_id": run_id, "attempt_id": attempt_id, "metrics_catalog": cat_rev, "steps": 1, "status": "running"},
    )

    # Step 1: initial 2 preview PNGs + initial artifact (later overwritten at step 10).
    preview_records: list[dict[str, Any]] = []
    expected_pngs: dict[str, bytes] = {}
    for idx, name in enumerate(("minimap", "scorecard"), start=1):
        png_bytes = b"\x89PNG\r\n\x1a\n" + f"step1-{name}-".encode("ascii") * 512
        rec = _write_preview_card(master_dir, seq=idx, step=1, name=name, png_payload=png_bytes, records=preview_records)
        expected_pngs[rec["image_grid"]["path"]] = png_bytes

    artifacts_dir = master_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    lb_v1 = json.dumps({"version": 1, "step": 1, "entries": ["baseline"]}).encode("utf-8")
    (artifacts_dir / "leaderboard.json").write_bytes(lb_v1)
    artifact_records: dict[str, dict[str, Any]] = {
        "leaderboard_json": {
            "path": "artifacts/leaderboard.json",
            "bytes": len(lb_v1),
            "sha256": _sha256(lb_v1),
            "role": "measurement",
            "modality": "document",
            "media_type": "application/json",
        }
    }
    atomic_json(artifacts_dir / "index.json", {"schema_version": 1, "artifacts": dict(artifact_records)})

    with MockMirrorServer(mirror_root, token="burst-tok") as server:
        # Use default MirrorConfig drain_timeout (must be 30.0s).
        cfg = MirrorConfig(url=server.url, checkpoints="none", token="burst-tok")
        assert cfg.drain_timeout == DEFAULT_DRAIN_TIMEOUT == 30.0

        pub = MirrorPublisher(master_dir, cfg, run_id=run_id, telemetry_min_interval=0.05)
        pub.start()
        try:
            mirrored = mirror_root / run_id
            assert _wait_until(
                lambda: (mirrored / "previews" / "index.json").is_file()
                and (mirrored / "artifacts" / "index.json").is_file()
                and (mirrored / "artifacts" / "leaderboard.json").is_file(),
                timeout=5.0,
            )

            # Simulate slow WAN/SSH tunnel RTT on chunk uploads during the final burst!
            server.chunk_delay_seconds = 0.05

            # Final step-10 rapid burst: 4 new PNG previews + overwritten leaderboard.json
            # + new best_rules.json + new leaderboard.md + updated previews/index.json &
            # artifacts/index.json + terminal event/manifest -> IMMEDIATE close()!
            for idx, name in enumerate(("minimap", "chess", "scorecard", "leaderboard"), start=3):
                png_bytes = b"\x89PNG\r\n\x1a\n" + f"step10-{name}-".encode("ascii") * 640
                rec = _write_preview_card(master_dir, seq=idx, step=10, name=name, png_payload=png_bytes, records=preview_records)
                expected_pngs[rec["image_grid"]["path"]] = png_bytes

            lb_v2 = json.dumps({"version": 2, "step": 10, "entries": ["baseline", "cma-es", "particlegan"]}).encode("utf-8")
            rules_final = json.dumps({"step": 10, "rules": {"ore_rate": 1.25}}).encode("utf-8")
            lb_md = b"# Final Leaderboard\n\n- step 10 complete\n"
            (artifacts_dir / "leaderboard.json").write_bytes(lb_v2)
            (artifacts_dir / "best_rules_final.json").write_bytes(rules_final)
            (artifacts_dir / "leaderboard.md").write_bytes(lb_md)
            artifact_records["leaderboard_json"] = {
                "path": "artifacts/leaderboard.json",
                "bytes": len(lb_v2),
                "sha256": _sha256(lb_v2),
                "role": "measurement",
                "modality": "document",
                "media_type": "application/json",
            }
            artifact_records["best_rules_final"] = {
                "path": "artifacts/best_rules_final.json",
                "bytes": len(rules_final),
                "sha256": _sha256(rules_final),
                "role": "sample",
                "modality": "document",
                "media_type": "application/json",
            }
            artifact_records["leaderboard_md"] = {
                "path": "artifacts/leaderboard.md",
                "bytes": len(lb_md),
                "sha256": _sha256(lb_md),
                "role": "measurement",
                "modality": "document",
                "media_type": "text/markdown",
            }
            atomic_json(artifacts_dir / "index.json", {"schema_version": 1, "artifacts": dict(artifact_records)})

            journal.append(
                {
                    "schema_version": 2,
                    "event": "complete",
                    "run_id": run_id,
                    "catalog": cat_rev,
                    "attempt_id": attempt_id,
                    "sequence": 2,
                    "step": 10,
                    "seconds": 10.0,
                }
            )
            atomic_json(
                master_dir / "manifest.json",
                {
                    "schema_version": 1,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "metrics_catalog": cat_rev,
                    "steps": 10,
                    "preview_count": len(preview_records),
                    "status": "complete",
                },
            )
            atomic_json(master_dir / "summary.json", {"run_id": run_id, "step": 10, "status": "complete"})

            # Call close() IMMEDIATELY with zero sleep and no extra notify()!
            final_status = pub.close(final_status="complete", reason="done")
        finally:
            pub.close(drain_timeout=0.5)

        assert final_status["closed"] is True
        mirrored = mirror_root / run_id

        # 1. 100% of preview PNGs (6/6) arrived byte-exact on Mirror.
        assert len(expected_pngs) == 6
        for rel_png, raw_png in expected_pngs.items():
            target = mirrored / rel_png
            assert target.is_file(), f"Missing mirrored preview PNG: {rel_png}"
            assert target.read_bytes() == raw_png

        # 2. Updated previews/index.json has all 6 entries and every referenced file exists.
        mirrored_prev_idx = json.loads((mirrored / "previews" / "index.json").read_text(encoding="utf-8"))
        assert len(mirrored_prev_idx["previews"]) == 6
        for entry in mirrored_prev_idx["previews"]:
            assert (mirrored / entry["path"]).is_file()
            assert (mirrored / entry["image_grid"]["path"]).is_file()

        # 3. 100% of artifacts (including overwritten leaderboard.json & new .md) + updated artifacts/index.json arrived!
        assert (mirrored / "artifacts" / "leaderboard.json").read_bytes() == lb_v2
        assert (mirrored / "artifacts" / "best_rules_final.json").read_bytes() == rules_final
        assert (mirrored / "artifacts" / "leaderboard.md").read_bytes() == lb_md
        mirrored_art_idx = json.loads((mirrored / "artifacts" / "index.json").read_text(encoding="utf-8"))
        assert set(mirrored_art_idx["artifacts"].keys()) == {"leaderboard_json", "best_rules_final", "leaderboard_md"}
        assert mirrored_art_idx["artifacts"]["leaderboard_json"]["sha256"] == _sha256(lb_v2)

        # 4. Byte-exact events.jsonl & finished mirror.json.
        assert (mirrored / "events.jsonl").read_bytes() == (master_dir / "events.jsonl").read_bytes()
        mirror_doc = json.loads((mirrored / MIRROR_STATE_FILE).read_text(encoding="utf-8"))
        assert mirror_doc["state"] == "finished"
        assert mirror_doc["connected"] is False

        # 5. Strict ordering proof: every PNG/artifact commit AND updated index.json landed BEFORE /finish!
        finish_indices = [i for i, (kind, _) in enumerate(server.timeline) if kind == "finish"]
        assert len(finish_indices) == 1
        finish_pos = finish_indices[0]

        last_preview_idx_pos = max(
            i for i, (kind, val) in enumerate(server.timeline)
            if kind == "state" and "previews/index.json" in val
        )
        last_artifact_idx_pos = max(
            i for i, (kind, val) in enumerate(server.timeline)
            if kind == "state" and "artifacts/index.json" in val
        )
        last_png_commit_pos = max(
            i for i, (kind, val) in enumerate(server.timeline)
            if kind == "artifact_commit" and isinstance(val, str) and val.endswith(".png")
        )
        last_art_commit_pos = max(
            i for i, (kind, val) in enumerate(server.timeline)
            if kind == "artifact_commit" and isinstance(val, str) and val.startswith("artifacts/")
        )
        assert last_png_commit_pos < last_preview_idx_pos < finish_pos
        assert last_art_commit_pos < last_artifact_idx_pos < finish_pos


def test_end_of_run_drain_recovers_from_transient_chunk_failure(tmp_path):
    """Transient HTTP 503 during close() drain must retry and still flush 100% of PNGs + indexes before /finish."""
    master_dir = tmp_path / "master_drain_retry"
    master_dir.mkdir()
    mirror_root = tmp_path / "mirror_drain_retry"
    run_id = "run-drain-retry"

    preview_records: list[dict[str, Any]] = []
    expected_pngs: dict[str, bytes] = {}
    for idx, name in enumerate(("card_a", "card_b"), start=1):
        # 12 KiB PNG split across 3 x 4 KiB chunks so transient failure hits mid-upload during drain.
        png_bytes = b"\x89PNG\r\n\x1a\n" + os.urandom(12 * 1024)
        rec = _write_preview_card(master_dir, seq=idx, step=10, name=name, png_payload=png_bytes, records=preview_records)
        expected_pngs[rec["image_grid"]["path"]] = png_bytes

    artifacts_dir = master_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    report_bytes = b'{"ok": true, "step": 10}\n'
    (artifacts_dir / "report.json").write_bytes(report_bytes)
    atomic_json(
        artifacts_dir / "index.json",
        {
            "schema_version": 1,
            "artifacts": {
                "report": {
                    "path": "artifacts/report.json",
                    "bytes": len(report_bytes),
                    "sha256": _sha256(report_bytes),
                    "role": "measurement",
                    "modality": "document",
                    "media_type": "application/json",
                }
            },
        },
    )

    with MockMirrorServer(mirror_root) as server:
        # Inject one transient 503 on the 2nd chunk during close() drain.
        server.fail_after_n_chunks = 2
        cfg = MirrorConfig(url=server.url, checkpoints="none")
        pub = MirrorPublisher(master_dir, cfg, run_id=run_id, chunk_size=4096, telemetry_min_interval=0.05)
        pub.start()
        try:
            # Immediately close right after start(): exercises register -> drain -> 503 retry -> index -> finish!
            pub.close(final_status="complete")
        finally:
            pub.close(drain_timeout=0.5)

        mirrored = mirror_root / run_id
        for rel_png, raw_png in expected_pngs.items():
            assert (mirrored / rel_png).read_bytes() == raw_png
        mirrored_prev_idx = json.loads((mirrored / "previews" / "index.json").read_text(encoding="utf-8"))
        assert len(mirrored_prev_idx["previews"]) == 2
        assert (mirrored / "artifacts" / "report.json").read_bytes() == report_bytes
        assert (mirrored / "artifacts" / "index.json").is_file()
        assert json.loads((mirrored / MIRROR_STATE_FILE).read_text(encoding="utf-8"))["state"] == "finished"
