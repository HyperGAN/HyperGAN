"""Foundation tests for HyperGAN Mirror protocol, RunRecorder, and MirrorFollower.

Strictly Torch-free and Starlette-free: verifies wire protocol security,
byte-exact events.jsonl & event_boundary fidelity, atomic ordering invariants,
resumable chunked uploads, checkpoint commit, lease/.run.lock management,
bidirectional control requests, and 3-tier MirrorFollower sync.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from hypergan import inspection, ports, run_requests
from hypergan.mirror import (
    CHECKPOINT_POLICIES,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DRAIN_TIMEOUT,
    DEFAULT_HEARTBEAT_INTERVAL,
    DEFAULT_LEASE_SECONDS,
    DEFAULT_MIRROR_PORT,
    HEADER_NEXT_OFFSET,
    HEADER_OFFSET,
    HEADER_SHA256,
    HEADER_TOTAL_BYTES,
    MAX_EVENT_BATCH_BYTES,
    MIRROR_API_PREFIX,
    MIRROR_CERT_PIN_ENV,
    MIRROR_PROTOCOL_VERSION,
    MIRROR_ROOT_MARKER,
    MIRROR_STATE_FILE,
    MIRROR_TOKEN_ENV,
    MIRROR_URL_ENV,
    MirrorAuthError,
    MirrorConfig,
    MirrorConflictError,
    MirrorFollower,
    MirrorNotFoundError,
    MirrorPayloadTooLargeError,
    MirrorProtocolError,
    MirrorServerConfig,
    RunRecorder,
    build_ssl_context,
    is_loopback_host,
    normalize_cert_pin,
    resolve_mirror_token,
    rewrite_remote_paths,
    safe_resolve_under,
    validate_mirror_url,
    validate_relative_path,
    validate_run_id,
    verify_bearer_token,
    verify_cert_pin,
)
from hypergan.run_state import EventJournal, validate_event_boundary


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _catalog_doc(metric_name: str = "loss/g_total") -> tuple[dict, str, bytes]:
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
    raw = (json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)).encode("utf-8")
    rev = _sha256(raw)
    return doc, rev, raw + b"\n"


# ---------------------------------------------------------------------------
# 1. Zero Torch / Starlette / Uvicorn import isolation & constants
# ---------------------------------------------------------------------------


def test_mirror_import_is_torch_and_starlette_free():
    """Importing hypergan.mirror and hypergan.ports never imports torch, starlette, or uvicorn."""
    code = (
        "import sys; "
        "import hypergan.ports as p; "
        "import hypergan.mirror as m; "
        "assert p.DEFAULT_MIRROR_PORT == 8766; "
        "assert m.DEFAULT_MIRROR_PORT == 8766; "
        "assert m.MIRROR_PROTOCOL_VERSION == 1; "
        "forbidden = [name for name in ('torch', 'starlette', 'uvicorn', 'particlegan', 'httpx', 'aiohttp') "
        "if name in sys.modules]; "
        "assert not forbidden, f'Forbidden imports loaded: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.returncode == 0, proc.stderr


def test_ports_and_protocol_constants():
    assert ports.DEFAULT_VIEWER_PORT == 8765
    assert ports.DEFAULT_MIRROR_PORT == 8766
    assert DEFAULT_MIRROR_PORT == 8766
    assert MIRROR_PROTOCOL_VERSION == 1
    assert MIRROR_TOKEN_ENV == "HYPERGAN_MIRROR_TOKEN"
    assert MIRROR_URL_ENV == "HYPERGAN_MIRROR_URL"
    assert MIRROR_CERT_PIN_ENV == "HYPERGAN_MIRROR_CERT_PIN"
    assert MIRROR_STATE_FILE == "mirror.json"
    assert MIRROR_ROOT_MARKER == ".hypergan-mirror-root"
    assert CHECKPOINT_POLICIES == ("latest", "all", "bundle", "none")
    assert DEFAULT_LEASE_SECONDS == 30.0
    assert DEFAULT_HEARTBEAT_INTERVAL == 5.0
    assert DEFAULT_CHUNK_SIZE == 2 * 1024 * 1024
    assert MAX_EVENT_BATCH_BYTES == 256 * 1024
    assert DEFAULT_DRAIN_TIMEOUT == 30.0


def test_frozen_config_validation_and_secret_redaction():
    cfg = MirrorConfig(
        url="HTTPS://Mirror.Example.com:8766/prefix/",
        checkpoints="latest",
        token="super-secret-token",
        drain_timeout=3.5,
    )
    norm = cfg.validate(require_url=True)
    assert norm.url == "https://mirror.example.com:8766/prefix"
    assert norm.drain_timeout == 3.5
    safe = norm.to_safe_dict()
    assert "super-secret-token" not in json.dumps(safe)
    assert safe["has_token"] is True

    with pytest.raises(MirrorProtocolError):
        MirrorConfig(checkpoints="invalid").validate()
    with pytest.raises(MirrorProtocolError):
        MirrorConfig(drain_timeout=-1.0).validate()
    with pytest.raises(MirrorProtocolError):
        MirrorConfig(url=None).validate(require_url=True)

    # Server config refuses --auth none on non-loopback bind
    with pytest.raises(MirrorAuthError):
        MirrorServerConfig(host="0.0.0.0", auth="none").validate()
    with pytest.raises(MirrorAuthError):
        MirrorServerConfig(host="192.168.1.50", auth="none").validate()

    # Loopback --auth none is permitted; non-loopback --auth token is permitted
    assert MirrorServerConfig(host="127.0.0.1", auth="none").validate().host == "127.0.0.1"
    assert MirrorServerConfig(host="::1", auth="none").validate().host == "::1"
    assert MirrorServerConfig(host="0.0.0.0", auth="token").validate().auth == "token"
    assert is_loopback_host("localhost")
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("[::1]")
    assert not is_loopback_host("0.0.0.0")


# ---------------------------------------------------------------------------
# 2. URL, path traversal, symlink, token, and TLS cert-pin validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("http://127.0.0.1:8766/", "http://127.0.0.1:8766"),
        ("https://mirror.example.com///", "https://mirror.example.com"),
        ("HTTPS://Mirror.Example.com/api-sub/", "https://mirror.example.com/api-sub"),
        ("http://[::1]:8766/", "http://[::1]:8766"),
    ],
)
def test_validate_mirror_url_valid(raw, expected):
    assert validate_mirror_url(raw) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "ftp://example.com",
        "ws://example.com:8766",
        "http://user:pass@example.com:8766",
        "https://token@example.com",
        "https://example.com:8766?token=abc",
        "https://example.com:8766#frag",
        "http://example.com/bad path",
        "http://example.com:99999",
        "http:///nohost",
    ],
)
def test_validate_mirror_url_rejects_unsafe(bad_url):
    with pytest.raises(MirrorProtocolError):
        validate_mirror_url(bad_url)


@pytest.mark.parametrize("good_id", ["run-01", "a1b2c3d4", "cifar10_v2.1", "2026-12-24_test"])
def test_validate_run_id_valid(good_id):
    assert validate_run_id(good_id) == good_id


@pytest.mark.parametrize("bad_id", ["", ".", "..", ".hidden", "a/b", "a\\b", "run..1", "run\x00id", "run id", "a:b"])
def test_validate_run_id_rejects_unsafe(bad_id):
    with pytest.raises(MirrorProtocolError):
        validate_run_id(bad_id)


@pytest.mark.parametrize(
    "good_path",
    [
        "manifest.json",
        "summary.json",
        "federated.json",
        "model.json",
        "hypergan.toml",
        "model.pt",
        "model.sha256",
        "init_transfer.json",
        "console.json",
        "samples.json",
        "samples.png",
        "train.log",
        "launch/0001.json",
        "attempts/att01/manifest.json",
        f"metrics/catalog-{'a' * 64}.json",
        "metrics/evaluations/step-00000100-abcdef1234/events.jsonl",
        "metrics/evaluations/step-00000100-abcdef1234/receipt.json",
        "metrics/evaluations/step-00000100-abcdef1234/stream.json",
        "metrics/evaluations/step-00000100-abcdef1234/progress.json",
        "previews/index.json",
        "previews/000000000001-att1-step00000010-abc/grid.png",
        "previews/000000000001-att1-step00000010-abc/preview.json",
        "previews/000000000001-att1-step00000010-abc/real.png",
        "artifacts/index.json",
        "artifacts/sample-1.png",
        "artifacts/report.md",
        "samples/grid.png",
        "checkpoints/latest.json",
        "checkpoints/att1-step-00000100-abcdef123456/manifest.json",
        "checkpoints/att1-step-00000100-abcdef123456/state.pt",
        "checkpoints/att1-step-00000100-abcdef123456/federated_state.json",
        "checkpoints/att1-step-00000100-abcdef123456/federated_outer.pt",
        "checkpoints/att1-step-00000100-abcdef123456/ranks/rank-00000.pt",
        "distributed-checkpoints/latest.json",
        "distributed-checkpoints/att1-step-00000100-abcdef123456/ranks/rank-00001.pt",
        "checkpoint_requests/receipts/request-req01.json",
    ],
)
def test_validate_relative_path_allows_valid_run_files(good_path):
    assert validate_relative_path(good_path) == good_path


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "/manifest.json",
        "../manifest.json",
        "previews/../tag.json",
        "previews/gen1/../../etc/passwd",
        "previews\\index.json",
        "manifest.json\x00.txt",
        "C:manifest.json",
        ".run.lock",
        ".prune.lock",
        ".hypergan-mirror-root",
        "tag.json",
        "mirror.json",
        "events.jsonl",
        "views/abc/contributions.jsonl",
        ".mirror_staging/abcd.part",
        "checkpoint_requests/pending/request-req1.json",
        "checkpoint_requests/queue.lock",
        "checkpoints/.pending-foo/state.pt",
        "metrics/catalog-nothex.json",
        "metrics/evaluations/eval1/snapshot.pt",
        "metrics/evaluations/eval1/.owner.lock",
        "evil.py",
        "previews/gen1/script.sh",
    ],
)
def test_validate_relative_path_rejects_unsafe_and_local_only(bad_path):
    with pytest.raises(MirrorProtocolError):
        validate_relative_path(bad_path)


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink creation test")
def test_safe_resolve_under_rejects_symlinks(tmp_path):
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    # Symlinked file
    (run_dir / "manifest.json").symlink_to(outside)
    with pytest.raises(MirrorProtocolError, match="Symlink"):
        safe_resolve_under(run_dir, "manifest.json")

    # Symlinked intermediate directory
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (run_dir / "previews").symlink_to(outside_dir)
    with pytest.raises(MirrorProtocolError, match="Symlink"):
        safe_resolve_under(run_dir, "previews/index.json")


def test_token_resolution_and_constant_time_bearer_verification(tmp_path):
    token_file = tmp_path / "mirror.token"
    token_file.write_text("  file-secret-123  \n", encoding="utf-8")
    env = {MIRROR_TOKEN_ENV: "  env-secret-456 \n"}

    assert resolve_mirror_token(token=" explicit-789 ", token_file=token_file, env=env) == "explicit-789"
    assert resolve_mirror_token(token_file=token_file, env=env) == "file-secret-123"
    assert resolve_mirror_token(env=env) == "env-secret-456"
    assert resolve_mirror_token(env={}) is None

    empty_file = tmp_path / "empty.token"
    empty_file.write_text("   \n", encoding="utf-8")
    with pytest.raises(MirrorAuthError):
        resolve_mirror_token(token_file=empty_file)
    with pytest.raises(MirrorAuthError):
        resolve_mirror_token(token_file=tmp_path / "missing.token")
    with pytest.raises(MirrorAuthError):
        resolve_mirror_token(token="bad\ntoken")

    assert verify_bearer_token("Bearer secret-xyz", "secret-xyz") is True
    assert verify_bearer_token("bearer secret-xyz", "secret-xyz") is True
    assert verify_bearer_token("Bearer wrong", "secret-xyz") is False
    assert verify_bearer_token("Basic secret-xyz", "secret-xyz") is False
    assert verify_bearer_token(None, "secret-xyz") is False
    assert verify_bearer_token("Bearer secret-xyz", None) is False


def test_ssl_context_and_cert_pin_verification(tmp_path):
    fake_der = b"synthetic-der-certificate-bytes-v1"
    digest = _sha256(fake_der)

    class _FakeSSLSock:
        def __init__(self, der: bytes | None):
            self._der = der

        def getpeercert(self, binary_form: bool = False):
            return self._der if binary_form else {}

    assert normalize_cert_pin(digest.upper()) == f"sha256:{digest}"
    assert normalize_cert_pin(f"SHA256:{digest}") == f"sha256:{digest}"
    assert verify_cert_pin(_FakeSSLSock(fake_der), digest) == f"sha256:{digest}"
    assert verify_cert_pin(_FakeSSLSock(fake_der), f"sha256:{digest}") == f"sha256:{digest}"

    with pytest.raises(MirrorAuthError, match="mismatch"):
        verify_cert_pin(_FakeSSLSock(fake_der), "0" * 64)
    with pytest.raises(MirrorAuthError, match="did not present"):
        verify_cert_pin(_FakeSSLSock(None), digest)
    with pytest.raises(MirrorProtocolError):
        normalize_cert_pin("not-a-pin")

    ctx_pin = build_ssl_context(cert_pin=f"sha256:{digest}")
    assert ctx_pin.check_hostname is False
    ctx_default = build_ssl_context()
    assert ctx_default.check_hostname is True
    with pytest.raises(MirrorProtocolError):
        build_ssl_context(ca_cert=tmp_path / "missing-ca.pem")


def test_rewrite_remote_paths_preserves_config_and_unrelated_fields():
    remote_dir = "/content/runs/run-abc"
    local_dir = "/home/user/runs/run-abc"
    original = {
        "run_id": "run-abc",
        "run_dir": "/content/runs/run-abc",
        "checkpoint_path": "/content/runs/run-abc/checkpoints/att1-step-00000100-deadbeef",
        "bundle_path": "/content/runs/run-abc/model.pt",
        "sample_path": "/content/runs/run-abc/samples.json",
        "exported_bundle_path": "/content/runs/run-abc/model.pt",
        "resumed_from": "/content/runs/run-abc/checkpoints/att0-step-00000050-cafebabe",
        "remote_run_dir": "/content/runs/run-abc",
        "notes": "/content/runs/run-abc/should-not-change",
        "config": {
            "data": {"path": "/content/runs/run-abc/dataset-inside-config"},
        },
        "previews": [
            {
                "path": "/content/runs/run-abc/previews/gen1/preview.json",
                "image_grid": {"path": "/content/runs/run-abc/previews/gen1/grid.png"},
            }
        ],
    }
    rewritten = rewrite_remote_paths(original, remote_dir, local_dir)
    # Input dict is never mutated
    assert original["checkpoint_path"].startswith("/content/")

    assert rewritten["run_dir"] == str(Path(local_dir))
    assert rewritten["checkpoint_path"] == str(Path(local_dir) / "checkpoints" / "att1-step-00000100-deadbeef")
    assert rewritten["bundle_path"] == str(Path(local_dir) / "model.pt")
    assert rewritten["sample_path"] == str(Path(local_dir) / "samples.json")
    assert rewritten["exported_bundle_path"] == str(Path(local_dir) / "model.pt")
    assert rewritten["resumed_from"] == str(Path(local_dir) / "checkpoints" / "att0-step-00000050-cafebabe")
    assert rewritten["previews"][0]["path"] == str(Path(local_dir) / "previews" / "gen1" / "preview.json")
    assert rewritten["previews"][0]["image_grid"]["path"] == str(Path(local_dir) / "previews" / "gen1" / "grid.png")
    # Unrelated keys and config subtree are strictly preserved
    assert rewritten["remote_run_dir"] == "/content/runs/run-abc"
    assert rewritten["notes"] == "/content/runs/run-abc/should-not-change"
    assert rewritten["config"]["data"]["path"] == "/content/runs/run-abc/dataset-inside-config"


# ---------------------------------------------------------------------------
# 3. RunRecorder: byte-exact events.jsonl & validate_event_boundary
# ---------------------------------------------------------------------------


def test_recorder_byte_exact_events_retry_overlap_conflict_and_event_boundary(tmp_path):
    master_dir = tmp_path / "master_run"
    master_dir.mkdir()
    _, cat_rev, cat_bytes = _catalog_doc()

    journal = EventJournal(master_dir)
    journal.append(
        {
            "schema_version": 2,
            "event": "start",
            "run_id": "run-exact",
            "attempt_id": "att1",
            "step": 0,
            "sequence": 1,
            "catalog": cat_rev,
        }
    )
    journal.append(
        {
            "schema_version": 2,
            "event": "train",
            "run_id": "run-exact",
            "attempt_id": "att1",
            "step": 1,
            "sequence": 2,
            "catalog": cat_rev,
            "metrics": {"loss/g_total": 0.42},
        }
    )
    boundary = journal.commit_boundary()
    raw_events = (master_dir / "events.jsonl").read_bytes()
    first_nl = raw_events.index(b"\n") + 1
    part1, part2 = raw_events[:first_nl], raw_events[first_nl:]

    updates: list[str] = []
    with RunRecorder(tmp_path / "mirror_root", on_update=updates.append) as recorder:
        assert (tmp_path / "mirror_root" / MIRROR_ROOT_MARKER).is_file()
        reg = recorder.register_run("run-exact", remote_host="colab-node", remote_pid=4242)
        sid = reg["session_id"]

        # Catalog-before-events enforced!
        with pytest.raises(MirrorConflictError) as exc_info:
            recorder.append_events("run-exact", part1, offset=0, sha256=_sha256(part1), session_id=sid)
        assert exc_info.value.code == "missing_artifacts"
        assert f"metrics/catalog-{cat_rev}.json" in exc_info.value.details["missing_artifacts"]

        # Commit catalog first, then stream part1
        recorder.put_state_files(
            "run-exact",
            [{"path": f"metrics/catalog-{cat_rev}.json", "data": cat_bytes, "sha256": _sha256(cat_bytes)}],
            session_id=sid,
        )
        r1 = recorder.append_events("run-exact", part1, offset=0, sha256=_sha256(part1), session_id=sid)
        assert r1["accepted_offset"] == len(part1)

        # Idempotent retry of part1 succeeds as no-op
        r1_retry = recorder.append_events("run-exact", part1, offset=0, sha256=_sha256(part1), session_id=sid)
        assert r1_retry["accepted_offset"] == len(part1)

        # Gap ahead returns 409 conflict with expected_offset + events_sha256
        with pytest.raises(MirrorConflictError) as gap_exc:
            recorder.append_events("run-exact", part2, offset=len(part1) + 10, session_id=sid)
        assert gap_exc.value.details["expected_offset"] == len(part1)
        assert gap_exc.value.details["events_sha256"] == _sha256(part1)

        # Diverged bytes at offset 0 return 409 conflict
        bad_part = part1.replace(b'"start"', b'"stops"')
        with pytest.raises(MirrorConflictError):
            recorder.append_events("run-exact", bad_part, offset=0, session_id=sid)

        # Bad SHA-256 rejected
        with pytest.raises(MirrorProtocolError):
            recorder.append_events("run-exact", part2, offset=len(part1), sha256="0" * 64, session_id=sid)

        # Non-newline-aligned batch rejected
        with pytest.raises(MirrorProtocolError):
            recorder.append_events("run-exact", part2[:-1], offset=len(part1), session_id=sid)

        # Overlapping slice (part1 + part2 starting from offset 0) verifies prefix and appends tail cleanly
        r2 = recorder.append_events("run-exact", raw_events, offset=0, sha256=_sha256(raw_events), session_id=sid)
        assert r2["accepted_offset"] == len(raw_events)
        assert r2["events_sha256"] == _sha256(raw_events)

        mirrored_dir = tmp_path / "mirror_root" / "run-exact"
        assert (mirrored_dir / "events.jsonl").read_bytes() == raw_events

        # Real HyperGAN validate_event_boundary() passes on mirrored directory!
        ckpt_info = {"run_id": "run-exact", "attempt_id": "att1", "step": 1, "event_boundary": boundary}
        validate_event_boundary(mirrored_dir, ckpt_info)
        assert "run-exact" in updates


# ---------------------------------------------------------------------------
# 4. RunRecorder: ordering invariants & tag.json preservation
# ---------------------------------------------------------------------------


def test_recorder_ordering_invariants_and_tag_preservation(tmp_path):
    with RunRecorder(tmp_path / "mirror_root") as recorder:
        reg = recorder.register_run(
            "run-order",
            remote_host="remote-gpu",
            remote_run_dir="/remote/runs/run-order",
        )
        sid = reg["session_id"]
        run_dir = tmp_path / "mirror_root" / "run-order"

        # Local user tag.json must be preserved and never overwritten
        tag_path = run_dir / "tag.json"
        tag_path.write_text('{"name": "my-local-tag"}\n', encoding="utf-8")
        with pytest.raises(MirrorProtocolError):
            recorder.put_state_files("run-order", {"tag.json": '{"name": "hijacked"}\n'}, session_id=sid)

        # Previews-before-index: fails until preview files exist
        preview_index = {
            "schema_version": 1,
            "kind": "ema-preview-index",
            "run_id": "run-order",
            "previews": [
                {
                    "step": 10,
                    "path": "previews/gen1/preview.json",
                    "image_grid": {"path": "previews/gen1/grid.png", "bytes": 8, "sha256": _sha256(b"\x89PNGgrid")},
                }
            ],
        }
        with pytest.raises(MirrorConflictError) as prev_exc:
            recorder.put_state_files("run-order", {"previews/index.json": preview_index}, session_id=sid)
        assert prev_exc.value.code == "missing_artifacts"
        assert set(prev_exc.value.details["missing_artifacts"]) == {
            "previews/gen1/preview.json",
            "previews/gen1/grid.png",
        }

        # Commit preview PNG via chunked artifact and preview.json via state, then index succeeds
        png_bytes = b"\x89PNGgrid"
        init = recorder.init_artifact(
            "run-order", path="previews/gen1/grid.png", size=len(png_bytes), sha256=_sha256(png_bytes), session_id=sid
        )
        recorder.append_artifact_chunk(
            "run-order", init["upload_id"], png_bytes, offset=0, chunk_sha256=_sha256(png_bytes), session_id=sid
        )
        recorder.commit_artifact("run-order", init["upload_id"], session_id=sid)
        recorder.put_state_files(
            "run-order",
            {
                "previews/gen1/preview.json": {"schema_version": 1, "step": 10},
                "previews/index.json": preview_index,
            },
            session_id=sid,
        )
        assert (run_dir / "previews" / "index.json").is_file()

        # Eval-files-before-stream: fails before events.jsonl, receipt.json, and catalog exist
        _, eval_cat_rev, eval_cat_bytes = _catalog_doc("fid/value")
        eval_id = "step-00000010-abcdef123456"
        eval_stream = {
            "schema_version": 1,
            "stream_id": f"evaluation:{eval_id}",
            "stream_generation": eval_id,
            "run_id": "run-order",
            "path": f"metrics/evaluations/{eval_id}/events.jsonl",
            "role": "measurement",
            "modality": "scalar",
        }
        eval_event = json.dumps({"schema_version": 2, "step": 10, "catalog": eval_cat_rev}) + "\n"
        eval_receipt = {
            "schema_version": 1,
            "status": "complete",
            "catalog": eval_cat_rev,
            "event_sha256": _sha256(eval_event.encode("utf-8")),
            "result": {"step": 10, "value": 12.3},
        }
        with pytest.raises(MirrorConflictError) as eval_exc:
            recorder.put_state_files(
                "run-order",
                {f"metrics/evaluations/{eval_id}/stream.json": eval_stream},
                session_id=sid,
            )
        assert eval_exc.value.code == "missing_artifacts"
        assert f"metrics/evaluations/{eval_id}/events.jsonl" in eval_exc.value.details["missing_artifacts"]
        assert f"metrics/evaluations/{eval_id}/receipt.json" in eval_exc.value.details["missing_artifacts"]

        # Combined batch in arbitrary order succeeds because recorder orders dependencies
        recorder.put_state_files(
            "run-order",
            [
                {"path": f"metrics/evaluations/{eval_id}/stream.json", "json": eval_stream},
                {"path": f"metrics/evaluations/{eval_id}/receipt.json", "json": eval_receipt},
                {"path": f"metrics/evaluations/{eval_id}/events.jsonl", "content": eval_event},
                {"path": f"metrics/catalog-{eval_cat_rev}.json", "data": eval_cat_bytes},
            ],
            session_id=sid,
        )
        assert (run_dir / "metrics" / "evaluations" / eval_id / "stream.json").is_file()

        # Manifest with remote paths rewritten; tag.json untouched
        recorder.put_state_files(
            "run-order",
            {
                "manifest.json": {
                    "run_id": "run-order",
                    "attempt_id": "att1",
                    "metrics_catalog": eval_cat_rev,
                    "bundle_path": "/remote/runs/run-order/model.pt",
                    "config": {"data": {"path": "/remote/runs/run-order/keep-untouched"}},
                }
            },
            session_id=sid,
        )
        saved_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        assert saved_manifest["bundle_path"] == str(run_dir / "model.pt")
        assert saved_manifest["config"]["data"]["path"] == "/remote/runs/run-order/keep-untouched"
        assert json.loads(tag_path.read_text(encoding="utf-8")) == {"name": "my-local-tag"}


# ---------------------------------------------------------------------------
# 5. Chunked artifact resume, SHA-256 verification & atomic checkpoint commit
# ---------------------------------------------------------------------------


def test_chunked_artifact_resume_and_atomic_checkpoint_commit(tmp_path):
    # Create byte-exact events.jsonl on simulated master first
    master_dir = tmp_path / "master"
    master_dir.mkdir()
    journal = EventJournal(master_dir)
    journal.append({"schema_version": 2, "event": "start", "run_id": "run-ckpt", "attempt_id": "att1", "step": 0, "sequence": 1})
    journal.append({"schema_version": 2, "event": "train", "run_id": "run-ckpt", "attempt_id": "att1", "step": 5, "sequence": 2})
    boundary = journal.commit_boundary()
    events_raw = (master_dir / "events.jsonl").read_bytes()

    with RunRecorder(tmp_path / "mirror_root", max_upload_bytes=1024 * 1024) as recorder:
        reg = recorder.register_run("run-ckpt", remote_host="colab-t4")
        sid = reg["session_id"]
        run_dir = tmp_path / "mirror_root" / "run-ckpt"
        recorder.append_events("run-ckpt", events_raw, offset=0, session_id=sid)

        # Exceeding max_upload_bytes fails with 413
        with pytest.raises(MirrorPayloadTooLargeError):
            recorder.init_artifact("run-ckpt", path="model.pt", size=2 * 1024 * 1024, sha256="a" * 64, session_id=sid)

        # Multi-chunk upload + mid-upload resume + idempotent chunk retry
        model_bytes = os.urandom(64 * 1024)
        model_sha = _sha256(model_bytes)
        init1 = recorder.init_artifact("run-ckpt", path="model.pt", size=len(model_bytes), sha256=model_sha, session_id=sid)
        assert init1["already_exists"] is False
        assert init1["received_bytes"] == 0
        uid = init1["upload_id"]

        half = len(model_bytes) // 2
        c1, c2 = model_bytes[:half], model_bytes[half:]
        r_c1 = recorder.append_artifact_chunk("run-ckpt", uid, c1, offset=0, chunk_sha256=_sha256(c1), session_id=sid)
        assert r_c1["received_bytes"] == half

        # Simulated reconnect: init_artifact resumes from exact received_bytes
        init_resume = recorder.init_artifact("run-ckpt", path="model.pt", size=len(model_bytes), sha256=model_sha, session_id=sid)
        assert init_resume["upload_id"] == uid
        assert init_resume["received_bytes"] == half

        # Bad chunk sha256 rejected
        with pytest.raises(MirrorProtocolError):
            recorder.append_artifact_chunk("run-ckpt", uid, c2, offset=half, chunk_sha256="f" * 64, session_id=sid)

        # Retrying c1 is idempotent; then upload c2 and commit
        assert recorder.append_artifact_chunk("run-ckpt", uid, c1, offset=0, session_id=sid)["received_bytes"] == half
        assert recorder.append_artifact_chunk("run-ckpt", uid, c2, offset=half, chunk_sha256=_sha256(c2), session_id=sid)["received_bytes"] == len(model_bytes)
        committed_model = recorder.commit_artifact("run-ckpt", uid, sha256=model_sha, session_id=sid)
        assert committed_model["ok"] is True
        assert (run_dir / "model.pt").read_bytes() == model_bytes

        # Re-init of already-committed artifact returns already_exists=True
        assert recorder.init_artifact("run-ckpt", path="model.pt", size=len(model_bytes), sha256=model_sha, session_id=sid)["already_exists"] is True

        # Full-file SHA-256 mismatch rejects and discards corrupt staging file
        bad_payload = b"corrupt-data"
        bad_init = recorder.init_artifact("run-ckpt", path="samples.png", size=len(bad_payload), sha256="b" * 64, session_id=sid)
        recorder.append_artifact_chunk("run-ckpt", bad_init["upload_id"], bad_payload, offset=0, session_id=sid)
        with pytest.raises(MirrorProtocolError, match="SHA-256 mismatch"):
            recorder.commit_artifact("run-ckpt", bad_init["upload_id"], session_id=sid)
        assert not (run_dir / "samples.png").exists()

        # Single-process checkpoint: staged until commit_checkpoint
        ckpt_name = "att1-step-00000005-abcdef123456"
        state_bytes = b"fake-torch-state-bytes-step5"
        state_sha = _sha256(state_bytes)
        ckpt_manifest = {
            "schema_version": 1,
            "kind": "hypergan-training-checkpoint",
            "run_id": "run-ckpt",
            "attempt_id": "att1",
            "step": 5,
            "state_sha256": state_sha,
            "event_boundary": boundary,
        }
        ckpt_manifest_bytes = json.dumps(ckpt_manifest).encode("utf-8")

        # latest.json before checkpoint commit is rejected with 409
        with pytest.raises(MirrorConflictError):
            recorder.put_state_files(
                "run-ckpt",
                {"checkpoints/latest.json": {"schema_version": 1, "checkpoint": ckpt_name, "step": 5}},
                session_id=sid,
            )

        # Upload state.pt + manifest.json into checkpoint staging
        for rel, data in (
            (f"checkpoints/{ckpt_name}/state.pt", state_bytes),
            (f"checkpoints/{ckpt_name}/manifest.json", ckpt_manifest_bytes),
        ):
            init_r = recorder.init_artifact("run-ckpt", path=rel, size=len(data), sha256=_sha256(data), session_id=sid)
            recorder.append_artifact_chunk("run-ckpt", init_r["upload_id"], data, offset=0, session_id=sid)
            res = recorder.commit_artifact("run-ckpt", init_r["upload_id"], session_id=sid)
            assert res["staged"] is True

        # Not visible in checkpoints/ yet!
        assert not (run_dir / "checkpoints" / ckpt_name).exists()

        # Commit atomically moves dir + updates latest.json
        commit_res = recorder.commit_checkpoint("run-ckpt", ckpt_name, session_id=sid)
        assert commit_res["ok"] is True
        assert (run_dir / "checkpoints" / ckpt_name / "state.pt").read_bytes() == state_bytes
        latest_doc = json.loads((run_dir / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        assert latest_doc == {"schema_version": 1, "checkpoint": ckpt_name, "step": 5}

        # Distributed v2 checkpoint commit with ranks/rank-00000.pt & rank-00001.pt
        dckpt_name = "att1-step-00000005-fedcba654321"
        rank0 = b"rank0-shard"
        rank1 = b"rank1-shard"
        dmanifest = {
            "schema_version": 2,
            "kind": "hypergan-distributed-training-checkpoint",
            "run_id": "run-ckpt",
            "attempt_id": "att1",
            "step": 5,
            "state_file": "state.pt",
            "state_bytes": len(state_bytes),
            "state_sha256": state_sha,
            "event_boundary": boundary,
            "ranks": [
                {"rank": 0, "file": "ranks/rank-00000.pt", "bytes": len(rank0), "sha256": _sha256(rank0)},
                {"rank": 1, "file": "ranks/rank-00001.pt", "bytes": len(rank1), "sha256": _sha256(rank1)},
            ],
        }
        dmanifest_bytes = json.dumps(dmanifest).encode("utf-8")
        for rel, data in (
            (f"distributed-checkpoints/{dckpt_name}/state.pt", state_bytes),
            (f"distributed-checkpoints/{dckpt_name}/ranks/rank-00000.pt", rank0),
            (f"distributed-checkpoints/{dckpt_name}/ranks/rank-00001.pt", rank1),
            (f"distributed-checkpoints/{dckpt_name}/manifest.json", dmanifest_bytes),
        ):
            init_r = recorder.init_artifact("run-ckpt", path=rel, size=len(data), sha256=_sha256(data), session_id=sid)
            recorder.append_artifact_chunk("run-ckpt", init_r["upload_id"], data, offset=0, session_id=sid)
            recorder.commit_artifact("run-ckpt", init_r["upload_id"], session_id=sid)
        dcommit = recorder.commit_checkpoint(
            "run-ckpt", dckpt_name, checkpoint_root="distributed-checkpoints", session_id=sid
        )
        assert dcommit["ok"] is True
        dlatest = json.loads((run_dir / "distributed-checkpoints" / "latest.json").read_text(encoding="utf-8"))
        assert dlatest == {
            "schema_version": 2,
            "kind": "hypergan-distributed-training-checkpoint",
            "checkpoint": dckpt_name,
            "step": 5,
        }


# ---------------------------------------------------------------------------
# 6. Lease acquire / heartbeat / expire / finish & .run.lock management
# ---------------------------------------------------------------------------


def test_lease_lifecycle_and_run_lock_behavior(tmp_path):
    root = tmp_path / "mirror_root"
    recorder = RunRecorder(root, lease_seconds=10.0)
    try:
        reg = recorder.register_run("run-lease", remote_host="colab-a100", remote_pid=9876)
        sid = reg["session_id"]
        run_dir = root / "run-lease"

        # Active OS lock held on .run.lock with mirrored metadata
        lock_doc = json.loads(inspection._read_lock_bytes(run_dir / ".run.lock").decode("utf-8").strip())
        assert lock_doc["mirrored"] is True
        assert lock_doc["hostname"] == "colab-a100"
        assert lock_doc["pid"] == 9876
        active, _ = inspection.check_run_active(run_dir)
        assert active is True

        mirror_doc = json.loads((run_dir / MIRROR_STATE_FILE).read_text(encoding="utf-8"))
        assert mirror_doc["state"] == "live"
        assert mirror_doc["connected"] is True
        assert "token" not in json.dumps(mirror_doc).lower()

        # Competing RunRecorder sees lock conflict
        with RunRecorder(root) as other:
            with pytest.raises(MirrorConflictError) as lock_exc:
                other.register_run("run-lease")
            assert lock_exc.value.code == "run_locked"

        # Heartbeat succeeds with valid session_id and fails with wrong session_id
        hb = recorder.heartbeat("run-lease", session_id=sid)
        assert hb["ok"] is True
        with pytest.raises(MirrorConflictError):
            recorder.heartbeat("run-lease", session_id="wrong-session")

        # Lease expiry releases .run.lock and marks mirror.json disconnected
        assert recorder.reap_expired_leases(now_monotonic=time.monotonic() + 2.0) == []
        reaped = recorder.reap_expired_leases(now_monotonic=time.monotonic() + 20.0)
        assert reaped == ["run-lease"]

        mirror_after = json.loads((run_dir / MIRROR_STATE_FILE).read_text(encoding="utf-8"))
        assert mirror_after["state"] == "disconnected"
        assert mirror_after["connected"] is False

        # Re-registering after expiry succeeds, then finish_run releases .run.lock
        reg2 = recorder.register_run("run-lease", remote_host="colab-a100", remote_pid=9876)
        assert inspection.check_run_active(run_dir)[0] is True
        recorder.finish_run("run-lease", session_id=reg2["session_id"], status="complete")
        mirror_done = json.loads((run_dir / MIRROR_STATE_FILE).read_text(encoding="utf-8"))
        assert mirror_done["state"] == "finished"
        assert mirror_done["connected"] is False

        # Another RunRecorder can now acquire .run.lock cleanly (proving OS flock was released)
        with RunRecorder(root) as other2:
            reg3 = other2.register_run("run-lease", remote_host="colab-h100")
            assert reg3["session_id"]
    finally:
        recorder.close()


# ---------------------------------------------------------------------------
# 7. Bidirectional control request pending -> receipt roundtrip
# ---------------------------------------------------------------------------


def test_bidirectional_control_request_roundtrip(tmp_path):
    with RunRecorder(tmp_path / "mirror_root") as recorder:
        reg = recorder.register_run(
            "run-ctrl",
            remote_host="colab-gpu",
            remote_run_dir="/colab/runs/run-ctrl",
        )
        sid = reg["session_id"]
        run_dir = tmp_path / "mirror_root" / "run-ctrl"
        recorder.put_state_files(
            "run-ctrl",
            {"manifest.json": {"run_id": "run-ctrl", "attempt_id": "att01", "status": "running"}},
            session_id=sid,
        )

        # Enqueue checkpoint request via RunRecorder (uses native run_requests.py)
        pending_receipt = recorder.enqueue_command(
            "run-ctrl", {"action": "checkpoint", "request_id": "req-001"}
        )
        assert pending_receipt["status"] == "pending"

        # Heartbeat surfaces pending command to Master
        hb = recorder.heartbeat("run-ctrl", session_id=sid)
        assert len(hb["commands"]) == 1
        cmd = hb["commands"][0]
        assert cmd["request_id"] == "req-001"
        assert cmd["action"] == "checkpoint"

        # Master executes request and pushes receipt back with remote path
        receipt_doc = {
            "schema_version": 1,
            "request": cmd,
            "status": "succeeded",
            "attempt_id": "att01",
            "checkpoint_path": "/colab/runs/run-ctrl/checkpoints/att01-step-00000010-abc",
            "step": 10,
            "error": None,
        }
        recorder.put_state_files(
            "run-ctrl",
            {"checkpoint_requests/receipts/request-req-001.json": receipt_doc},
            session_id=sid,
        )

        # Pending queue is now empty and run_requests.request_status sees rewritten local path!
        assert recorder.pending_commands("run-ctrl") == []
        final_status = run_requests.request_status(run_dir, "req-001")
        assert final_status["status"] == "succeeded"
        assert final_status["checkpoint_path"] == str(run_dir / "checkpoints" / "att01-step-00000010-abc")

        # Conflicting immutable receipt rejected
        bad_receipt = dict(receipt_doc, step=99)
        with pytest.raises(MirrorConflictError):
            recorder.put_state_files(
                "run-ctrl",
                {"checkpoint_requests/receipts/request-req-001.json": bad_receipt},
                session_id=sid,
            )


# ---------------------------------------------------------------------------
# 8. MirrorFollower 3-tier fan-out + HTTP Range resume + command forwarding
# ---------------------------------------------------------------------------


def _start_mock_upstream_mirror(
    upstream_recorder: RunRecorder,
    *,
    expected_token: str,
    fail_once_range_path: str | None = None,
) -> tuple[ThreadingHTTPServer, str, dict]:
    """Start a lightweight stdlib HTTP Mirror Feed server backed by an upstream RunRecorder."""
    state = {"range_requests": 0, "failed_once": False, "commands_received": []}

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not verify_bearer_token(self.headers.get("Authorization"), expected_token):
                self._send_json(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self):
            if not self._check_auth():
                return
            parsed = urlsplit(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == f"{MIRROR_API_PREFIX}/runs":
                self._send_json(200, {"runs": upstream_recorder.list_runs()})
                return

            prefix = f"{MIRROR_API_PREFIX}/runs/"
            if not path.startswith(prefix):
                self._send_json(404, {"error": "not found"})
                return
            rest = path[len(prefix) :]
            parts = rest.split("/", 1)
            run_id = unquote(parts[0])
            sub = parts[1] if len(parts) > 1 else ""

            try:
                if sub == "manifest":
                    self._send_json(200, upstream_recorder.run_inventory(run_id))
                    return
                if sub == "events":
                    offset = int(query.get("offset", ["0"])[0])
                    max_bytes = int(query.get("max_bytes", [str(MAX_EVENT_BATCH_BYTES)])[0])
                    sliced = upstream_recorder.read_events_slice(run_id, offset=offset, max_bytes=max_bytes)
                    raw = sliced["data"]
                    use_gzip = "gzip" in (self.headers.get("Accept-Encoding") or "").lower() and bool(raw)
                    wire = gzip.compress(raw) if use_gzip else raw
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    if use_gzip:
                        self.send_header("Content-Encoding", "gzip")
                    self.send_header(HEADER_OFFSET, str(sliced["offset"]))
                    self.send_header(HEADER_NEXT_OFFSET, str(sliced["next_offset"]))
                    self.send_header(HEADER_TOTAL_BYTES, str(sliced["total_bytes"]))
                    self.send_header(HEADER_SHA256, sliced["sha256"])
                    self.send_header("Content-Length", str(len(wire)))
                    self.end_headers()
                    self.wfile.write(wire)
                    return
                if sub.startswith("files/"):
                    relpath = unquote(sub[len("files/") :])
                    fpath = upstream_recorder.resolve_run_file(run_id, relpath)
                    data = fpath.read_bytes()
                    range_hdr = self.headers.get("Range")
                    if range_hdr and range_hdr.startswith("bytes="):
                        state["range_requests"] += 1
                        start_s, end_s = range_hdr[len("bytes=") :].split("-", 1)
                        start = int(start_s)
                        end = int(end_s) if end_s else len(data) - 1
                        end = min(end, len(data) - 1)
                        # Simulate transient failure mid-transfer on second chunk to exercise resume
                        if fail_once_range_path == relpath and start > 0 and not state["failed_once"]:
                            state["failed_once"] = True
                            self._send_json(503, {"error": "simulated transient drop"})
                            return
                        chunk = data[start : end + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            except MirrorNotFoundError as exc:
                self._send_json(404, exc.to_payload())
                return
            except MirrorProtocolError as exc:
                self._send_json(exc.status_code, exc.to_payload())
                return
            self._send_json(404, {"error": "unknown route"})

        def do_POST(self):
            if not self._check_auth():
                return
            parsed = urlsplit(self.path)
            prefix = f"{MIRROR_API_PREFIX}/runs/"
            if parsed.path.startswith(prefix) and parsed.path.endswith("/commands"):
                run_id = unquote(parsed.path[len(prefix) : -len("/commands")])
                length = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                receipt = upstream_recorder.enqueue_command(run_id, payload)
                state["commands_received"].append((run_id, payload))
                self._send_json(202, receipt)
                return
            self._send_json(404, {"error": "unknown route"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", state


def test_mirror_follower_3tier_sync_range_resume_and_command_forwarding(tmp_path):
    token = "mirror-secret-tier-token"
    upstream_root = tmp_path / "tier2_upstream"
    downstream_root = tmp_path / "tier3_downstream"
    master_tmp = tmp_path / "master_src"
    master_tmp.mkdir()

    _, cat_rev, cat_bytes = _catalog_doc()
    journal = EventJournal(master_tmp)
    journal.append({"schema_version": 2, "event": "start", "run_id": "run-3tier", "attempt_id": "att1", "step": 0, "sequence": 1, "catalog": cat_rev})
    journal.append({"schema_version": 2, "event": "train", "run_id": "run-3tier", "attempt_id": "att1", "step": 1, "sequence": 2, "catalog": cat_rev, "metrics": {"loss/g_total": 0.5}})
    boundary1 = journal.commit_boundary()
    journal.append({"schema_version": 2, "event": "train", "run_id": "run-3tier", "attempt_id": "att1", "step": 2, "sequence": 3, "catalog": cat_rev, "metrics": {"loss/g_total": 0.25}})
    boundary2 = journal.commit_boundary()
    raw_events = (master_tmp / "events.jsonl").read_bytes()

    with RunRecorder(upstream_root) as upstream:
        reg = upstream.register_run("run-3tier", remote_host="colab-t4", remote_run_dir="/colab/runs/run-3tier")
        sid = reg["session_id"]

        # Populate upstream Tier-2 Mirror with catalog, events, preview, model.pt, and 2 checkpoints
        upstream.put_state_files(
            "run-3tier",
            [
                {"path": f"metrics/catalog-{cat_rev}.json", "data": cat_bytes},
                {"path": "manifest.json", "json": {"run_id": "run-3tier", "attempt_id": "att1", "status": "running", "steps": 2, "metrics_catalog": cat_rev}},
            ],
            session_id=sid,
        )
        upstream.append_events("run-3tier", raw_events, offset=0, session_id=sid)

        # Preview PNG + index
        png_bytes = b"\x89PNGpreviewdata"
        init_png = upstream.init_artifact("run-3tier", path="previews/gen1/grid.png", size=len(png_bytes), sha256=_sha256(png_bytes), session_id=sid)
        upstream.append_artifact_chunk("run-3tier", init_png["upload_id"], png_bytes, offset=0, session_id=sid)
        upstream.commit_artifact("run-3tier", init_png["upload_id"], session_id=sid)
        upstream.put_state_files(
            "run-3tier",
            {
                "previews/gen1/preview.json": {"schema_version": 1, "step": 2},
                "previews/index.json": {
                    "schema_version": 1,
                    "kind": "ema-preview-index",
                    "run_id": "run-3tier",
                    "previews": [{"step": 2, "path": "previews/gen1/preview.json", "image_grid": {"path": "previews/gen1/grid.png"}}],
                },
            },
            session_id=sid,
        )

        # Large model.pt (12 KiB) so chunk_size=4096 exercises multi-range + interrupted resume
        model_bytes = os.urandom(12 * 1024)
        init_m = upstream.init_artifact("run-3tier", path="model.pt", size=len(model_bytes), sha256=_sha256(model_bytes), session_id=sid)
        upstream.append_artifact_chunk("run-3tier", init_m["upload_id"], model_bytes, offset=0, session_id=sid)
        upstream.commit_artifact("run-3tier", init_m["upload_id"], session_id=sid)

        # Two committed checkpoints: step 1 and step 2
        for step_num, boundary, name in (
            (1, boundary1, "att1-step-00000001-111111111111"),
            (2, boundary2, "att1-step-00000002-222222222222"),
        ):
            s_bytes = f"checkpoint-state-step-{step_num}".encode("utf-8") * 256
            m_doc = {
                "schema_version": 1,
                "kind": "hypergan-training-checkpoint",
                "run_id": "run-3tier",
                "attempt_id": "att1",
                "step": step_num,
                "state_sha256": _sha256(s_bytes),
                "event_boundary": boundary,
            }
            m_bytes = json.dumps(m_doc).encode("utf-8")
            for rel, data in ((f"checkpoints/{name}/state.pt", s_bytes), (f"checkpoints/{name}/manifest.json", m_bytes)):
                ir = upstream.init_artifact("run-3tier", path=rel, size=len(data), sha256=_sha256(data), session_id=sid)
                upstream.append_artifact_chunk("run-3tier", ir["upload_id"], data, offset=0, session_id=sid)
                upstream.commit_artifact("run-3tier", ir["upload_id"], session_id=sid)
            upstream.commit_checkpoint("run-3tier", name, session_id=sid)

        # Also add a second run to verify `runs` filtering
        reg_other = upstream.register_run("run-ignored", remote_host="colab-t4")
        upstream.put_state_files("run-ignored", {"manifest.json": {"run_id": "run-ignored", "attempt_id": "att1", "status": "running"}}, session_id=reg_other["session_id"])

        server, base_url, mock_state = _start_mock_upstream_mirror(
            upstream, expected_token=token, fail_once_range_path="model.pt"
        )
        try:
            with RunRecorder(downstream_root) as downstream:
                # Wrong token fails auth cleanly
                bad_follower = MirrorFollower(base_url, downstream, token="wrong-token")
                with pytest.raises(MirrorAuthError):
                    bad_follower.sync_once()

                follower = MirrorFollower(
                    base_url,
                    downstream,
                    token=token,
                    runs=("run-3tier",),
                    checkpoints="latest",
                    chunk_size=4096,
                    poll_interval=0.05,
                )

                # First sync hits simulated 503 mid-Range on model.pt (after chunk 0 committed to .mirror_staging!)
                with pytest.raises(MirrorProtocolError):
                    follower.sync_once()
                assert mock_state["failed_once"] is True

                # Second sync resumes model.pt via HTTP 206 Range and finishes everything!
                follower.sync_once()
                assert mock_state["range_requests"] >= 3

                local_run = downstream_root / "run-3tier"
                assert not (downstream_root / "run-ignored").exists()
                assert (local_run / "events.jsonl").read_bytes() == raw_events
                assert (local_run / "model.pt").read_bytes() == model_bytes
                assert (local_run / "previews" / "gen1" / "grid.png").read_bytes() == png_bytes
                assert (local_run / "previews" / "index.json").is_file()

                # `checkpoints="latest"` mirrored ONLY step-2 checkpoint and it passes validate_event_boundary!
                assert not (local_run / "checkpoints" / "att1-step-00000001-111111111111").exists()
                latest_ckpt_dir = local_run / "checkpoints" / "att1-step-00000002-222222222222"
                assert (latest_ckpt_dir / "state.pt").is_file()
                ckpt_manifest = json.loads((latest_ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
                validate_event_boundary(local_run, ckpt_manifest)

                # Enqueue local control command on Tier 3 -> forwarded to Tier 2 -> receipt pulled back!
                downstream.enqueue_command("run-3tier", {"action": "sample", "request_id": "req-tier3"})
                follower.sync_once()
                assert len(mock_state["commands_received"]) == 1
                assert upstream.pending_commands("run-3tier")[0]["request_id"] == "req-tier3"

                # Upstream completes command receipt (simulated Master ack)
                cmd_req = upstream.pending_commands("run-3tier")[0]
                upstream.put_state_files(
                    "run-3tier",
                    {
                        "checkpoint_requests/receipts/request-req-tier3.json": {
                            "schema_version": 1,
                            "request": cmd_req,
                            "status": "succeeded",
                            "attempt_id": "att1",
                            "checkpoint_path": None,
                            "artifact_path": "previews/gen1/grid.png",
                            "preview_path": "previews/gen1/grid.png",
                            "step": 2,
                            "error": None,
                        }
                    },
                    session_id=sid,
                )

                # Background start()/stop() picks up receipt and upstream finish automatically
                upstream.finish_run("run-3tier", session_id=sid, status="complete")
                follower.start()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    try:
                        st = run_requests.request_status(local_run, "req-tier3")
                        m_doc = json.loads((local_run / MIRROR_STATE_FILE).read_text(encoding="utf-8"))
                        if st["status"] == "succeeded" and m_doc["state"] == "finished":
                            break
                    except Exception:
                        pass
                    time.sleep(0.05)
                status_snap = follower.status()
                follower.stop()

                assert run_requests.request_status(local_run, "req-tier3")["status"] == "succeeded"
                assert json.loads((local_run / MIRROR_STATE_FILE).read_text(encoding="utf-8"))["state"] == "finished"
                assert "run-3tier" in status_snap["runs_synced"]
                assert status_snap["commands_forwarded"] >= 1
                assert token not in json.dumps(status_snap)
        finally:
            server.shutdown()
            server.server_close()


def test_checkpoint_commit_rejects_corrupt_state_and_bad_event_boundary(tmp_path):
    master_dir = tmp_path / "master"
    master_dir.mkdir()
    journal = EventJournal(master_dir)
    journal.append({"schema_version": 2, "event": "start", "run_id": "run-badckpt", "attempt_id": "att1", "step": 0, "sequence": 1})
    boundary = journal.commit_boundary()
    raw_events = (master_dir / "events.jsonl").read_bytes()

    with RunRecorder(tmp_path / "mirror_root") as recorder:
        sid = recorder.register_run("run-badckpt")["session_id"]
        recorder.append_events("run-badckpt", raw_events, offset=0, session_id=sid)
        run_dir = tmp_path / "mirror_root" / "run-badckpt"

        # 1. Missing state.pt rejected with 409 missing_artifacts
        ckpt_missing = "att1-step-00000001-aaaa11112222"
        m_missing = json.dumps({
            "schema_version": 1,
            "kind": "hypergan-training-checkpoint",
            "run_id": "run-badckpt",
            "attempt_id": "att1",
            "step": 0,
            "state_sha256": "a" * 64,
            "event_boundary": boundary,
        }).encode("utf-8")
        recorder.put_state_files("run-badckpt", {f"checkpoints/{ckpt_missing}/manifest.json": m_missing}, session_id=sid)
        with pytest.raises(MirrorConflictError) as exc1:
            recorder.commit_checkpoint("run-badckpt", ckpt_missing, session_id=sid)
        assert exc1.value.code == "missing_artifacts"
        assert not (run_dir / "checkpoints" / ckpt_missing).exists()

        # 2. Corrupt state.pt SHA-256 mismatch rejected before publishing
        ckpt_corrupt = "att1-step-00000002-bbbb11112222"
        state_bytes = b"real-state-bytes"
        m_corrupt = json.dumps({
            "schema_version": 1,
            "kind": "hypergan-training-checkpoint",
            "run_id": "run-badckpt",
            "attempt_id": "att1",
            "step": 0,
            "state_sha256": "0" * 64,
            "event_boundary": boundary,
        }).encode("utf-8")
        ir = recorder.init_artifact("run-badckpt", path=f"checkpoints/{ckpt_corrupt}/state.pt", size=len(state_bytes), sha256=_sha256(state_bytes), session_id=sid)
        recorder.append_artifact_chunk("run-badckpt", ir["upload_id"], state_bytes, offset=0, session_id=sid)
        recorder.commit_artifact("run-badckpt", ir["upload_id"], session_id=sid)
        recorder.put_state_files("run-badckpt", {f"checkpoints/{ckpt_corrupt}/manifest.json": m_corrupt}, session_id=sid)
        with pytest.raises(MirrorProtocolError, match="SHA-256 mismatch"):
            recorder.commit_checkpoint("run-badckpt", ckpt_corrupt, session_id=sid)
        assert not (run_dir / "checkpoints" / ckpt_corrupt).exists()

        # 3. Invalid event_boundary rejected with 409 event_boundary_mismatch
        ckpt_bad_eb = "att1-step-00000003-cccc11112222"
        bad_boundary = dict(boundary, sha256="f" * 64)
        m_bad_eb = json.dumps({
            "schema_version": 1,
            "kind": "hypergan-training-checkpoint",
            "run_id": "run-badckpt",
            "attempt_id": "att1",
            "step": 0,
            "state_sha256": _sha256(state_bytes),
            "event_boundary": bad_boundary,
        }).encode("utf-8")
        ir2 = recorder.init_artifact("run-badckpt", path=f"checkpoints/{ckpt_bad_eb}/state.pt", size=len(state_bytes), sha256=_sha256(state_bytes), session_id=sid)
        recorder.append_artifact_chunk("run-badckpt", ir2["upload_id"], state_bytes, offset=0, session_id=sid)
        recorder.commit_artifact("run-badckpt", ir2["upload_id"], session_id=sid)
        recorder.put_state_files("run-badckpt", {f"checkpoints/{ckpt_bad_eb}/manifest.json": m_bad_eb}, session_id=sid)
        with pytest.raises(MirrorConflictError) as exc3:
            recorder.commit_checkpoint("run-badckpt", ckpt_bad_eb, session_id=sid)
        assert exc3.value.code == "event_boundary_mismatch"
        assert not (run_dir / "checkpoints" / ckpt_bad_eb).exists()


def test_state_files_content_b64_reconnect_inventory_and_events_slice(tmp_path):
    root = tmp_path / "mirror_root"
    payload = b'{"hello": "world"}\n'
    with RunRecorder(root) as rec:
        sid = rec.register_run("run-b64")["session_id"]
        rec.put_state_files(
            "run-b64",
            [{"path": "console.json", "content_b64": base64.b64encode(payload).decode("ascii"), "sha256": _sha256(payload)}],
            session_id=sid,
        )
        with pytest.raises(MirrorProtocolError):
            rec.put_state_files(
                "run-b64",
                [{"path": "console.json", "content_b64": "!!!not-base64!!!"}],
                session_id=sid,
            )

        # Oversized single event row beyond max_bytes is still sliced cleanly on newline boundary
        big_line = (json.dumps({"event": "train", "step": 1, "pad": "x" * 2048}) + "\n").encode("utf-8")
        rec.append_events("run-b64", big_line, offset=0, session_id=sid)
        sliced = rec.read_events_slice("run-b64", offset=0, max_bytes=128)
        assert sliced["data"] == big_line
        assert sliced["next_offset"] == len(big_line)
        assert sliced["eof"] is True

        with pytest.raises(MirrorConflictError):
            rec.read_events_slice("run-b64", offset=len(big_line) + 5)

    # New RunRecorder instance reconnecting sees exact events_offset, events_sha256, and known_files
    with RunRecorder(root) as rec2:
        reg2 = rec2.register_run("run-b64")
        assert reg2["events_offset"] == len(big_line)
        assert reg2["events_sha256"] == _sha256(big_line)
        assert reg2["known_files"]["console.json"]["sha256"] == _sha256(payload)


def test_mirror_follower_checkpoint_policies_all_bundle_none(tmp_path):
    token = "policy-token"
    upstream_root = tmp_path / "up"
    with RunRecorder(upstream_root) as upstream:
        sid = upstream.register_run("run-pol")["session_id"]
        upstream.put_state_files("run-pol", {"manifest.json": {"run_id": "run-pol", "attempt_id": "att1", "status": "complete"}}, session_id=sid)

        model_bytes = b"ema-bundle-bytes" * 64
        sha_bytes = (_sha256(model_bytes) + "\n").encode("utf-8")
        im = upstream.init_artifact("run-pol", path="model.pt", size=len(model_bytes), sha256=_sha256(model_bytes), session_id=sid)
        upstream.append_artifact_chunk("run-pol", im["upload_id"], model_bytes, offset=0, session_id=sid)
        upstream.commit_artifact("run-pol", im["upload_id"], session_id=sid)
        upstream.put_state_files("run-pol", {"model.sha256": sha_bytes}, session_id=sid)

        for step_num, name in ((1, "att1-step-00000001-111111111111"), (2, "att1-step-00000002-222222222222")):
            sb = f"state-{step_num}".encode("utf-8")
            mb = json.dumps({"schema_version": 1, "kind": "hypergan-training-checkpoint", "run_id": "run-pol", "attempt_id": "att1", "step": step_num, "state_sha256": _sha256(sb)}).encode("utf-8")
            for rel, d in ((f"checkpoints/{name}/state.pt", sb), (f"checkpoints/{name}/manifest.json", mb)):
                ir = upstream.init_artifact("run-pol", path=rel, size=len(d), sha256=_sha256(d), session_id=sid)
                upstream.append_artifact_chunk("run-pol", ir["upload_id"], d, offset=0, session_id=sid)
                upstream.commit_artifact("run-pol", ir["upload_id"], session_id=sid)
            upstream.commit_checkpoint("run-pol", name, session_id=sid)
        upstream.finish_run("run-pol", session_id=sid, status="complete")

        server, base_url, _ = _start_mock_upstream_mirror(upstream, expected_token=token)
        try:
            for policy, expect_model, expect_ckpts in (
                ("none", False, set()),
                ("bundle", True, set()),
                ("all", True, {"att1-step-00000001-111111111111", "att1-step-00000002-222222222222"}),
            ):
                dst = tmp_path / f"dst_{policy}"
                with RunRecorder(dst) as downstream:
                    follower = MirrorFollower(base_url, downstream, token=token, checkpoints=policy)
                    follower.sync_once()
                    # Second sync_once on settled finished run is a clean idempotent no-op
                    follower.sync_once()
                    run_dir = dst / "run-pol"
                    assert (run_dir / "model.pt").is_file() is expect_model
                    ckpt_dir = run_dir / "checkpoints"
                    found = {p.name for p in ckpt_dir.iterdir() if p.is_dir()} if ckpt_dir.is_dir() else set()
                    assert found == expect_ckpts
        finally:
            server.shutdown()
            server.server_close()


def test_recorder_concurrent_multi_run_thread_safety(tmp_path):
    errors: list[Exception] = []
    with RunRecorder(tmp_path / "mirror_root") as recorder:
        def worker(idx: int) -> None:
            try:
                run_id = f"run-thread-{idx}"
                sid = recorder.register_run(run_id, remote_host=f"host-{idx}")["session_id"]
                offset = 0
                for step in range(10):
                    row = (json.dumps({"event": "train", "run_id": run_id, "step": step, "sequence": step + 1}) + "\n").encode("utf-8")
                    res = recorder.append_events(run_id, row, offset=offset, sha256=_sha256(row), session_id=sid)
                    offset = res["accepted_offset"]
                recorder.put_state_files(run_id, {"manifest.json": {"run_id": run_id, "attempt_id": "att1", "steps": 9}}, session_id=sid)
                recorder.finish_run(run_id, session_id=sid, status="complete")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()

        assert not errors, errors
        listed = {r["run_id"] for r in recorder.list_runs()}
        assert listed == {f"run-thread-{i}" for i in range(6)}
