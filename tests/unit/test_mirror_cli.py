"""Unit tests for HyperGAN Mirror CLI, Python API, execution plumbing, and import hygiene."""
from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

import hypergan as hg
from hypergan import api, cli, execution
from hypergan.config import config_values, fingerprint, load_config
from hypergan.mirror.protocol import (
    DEFAULT_DRAIN_TIMEOUT,
    DEFAULT_LEASE_SECONDS,
    DEFAULT_MIRROR_PORT,
    DEFAULT_VIEWER_PORT,
    MIRROR_CERT_PIN_ENV,
    MIRROR_TOKEN_ENV,
    MIRROR_URL_ENV,
    MirrorAuthError,
    MirrorConfig,
    MirrorProtocolError,
    MirrorServerConfig,
)
from hypergan.run_state import EventJournal
from tests.config_fixtures import write_default

SRC_DIR = str(Path(__file__).resolve().parents[2] / "src")
VALID_PIN = "sha256:" + ("a" * 64)


def _make_project(tmp_path: Path, *, device: str = "cpu", name: str = "project") -> Path:
    return write_default(tmp_path / name, device=device, defaults="hypergan")


def _make_stopped_run(tmp_path: Path, *, device: str = "cpu") -> tuple[Path, Path, Path, dict]:
    cfg_path = _make_project(tmp_path, device=device)
    cfg = load_config(cfg_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = {
        "schema_version": 1,
        "run_id": "mirror-cli-fixture",
        "config": config_values(cfg),
        "config_sha256": fingerprint(cfg),
        "next_sample_sequence": 2,
        "checkpoint_every": 10,
        "preview_every": 0,
        "preview_keep": 4,
    }
    ckpt_root = run_dir / "checkpoints"
    ckpt = ckpt_root / "snapshot"
    ckpt.mkdir(parents=True)
    journal = EventJournal(run_dir)
    journal.append({"run_id": "mirror-cli-fixture", "attempt_id": "a1", "step": 0, "sequence": 1, "event": "start"})
    info = {
        "schema_version": 1,
        "run_id": "mirror-cli-fixture",
        "attempt_id": "a1",
        "step": 0,
        "event_boundary": journal.commit_boundary(),
        "kind": "hypergan-training-checkpoint",
        "config_sha256": fingerprint(cfg),
        "hypergan_checkpoint_version": 2,
    }
    (ckpt / "manifest.json").write_text(json.dumps(info), encoding="utf-8")
    (ckpt_root / "latest.json").write_text(
        json.dumps({"schema_version": 1, "checkpoint": "snapshot", "step": 0, "kind": info["kind"]}),
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return cfg_path, run_dir, ckpt, manifest


# ==============================================================================
# 1. `hypergan mirror` CLI parsing, validation, and delegation
# ==============================================================================


def test_mirror_cli_defaults_and_full_flags():
    parser = cli._parser()

    defaults = parser.parse_args(["mirror"])
    assert defaults.command == "mirror"
    assert defaults.root == "runs"
    assert defaults.host == "127.0.0.1"
    assert defaults.port == DEFAULT_MIRROR_PORT == 8766
    assert defaults.auth == "token"
    assert defaults.token_file is None
    assert defaults.view is False
    assert defaults.view_host == "127.0.0.1"
    assert defaults.view_port == DEFAULT_VIEWER_PORT == 8765
    assert defaults.view_auth is None
    assert defaults.public_origin is None
    assert defaults.open_browser is False
    assert defaults.source_url is None
    assert defaults.runs == []
    assert defaults.checkpoints == "latest"
    assert defaults.lease_seconds == DEFAULT_LEASE_SECONDS == 30.0
    assert defaults.max_upload_gb is None
    assert defaults.ca_cert is None
    assert defaults.no_project is False
    assert defaults.json is False

    full = parser.parse_args(
        [
            "mirror",
            "/srv/runs",
            "-b",
            "0.0.0.0",
            "-p",
            "9766",
            "--auth",
            "token",
            "--token-file",
            "/etc/hypergan/token",
            "--view",
            "--view-host",
            "127.0.0.1",
            "--view-port",
            "8777",
            "--view-auth",
            "token",
            "--public-origin",
            "https://box.tailnet.ts.net",
            "--open",
            "--from",
            "https://vps.example.com/",
            "--runs",
            "run-a, run-b",
            "--runs",
            "run-c,run-a",
            "--checkpoints",
            "all",
            "--lease-seconds",
            "45",
            "--max-upload-gb",
            "2.5",
            "--ca-cert",
            "/etc/ssl/custom-ca.pem",
            "--no-project",
            "--json",
        ]
    )
    assert full.root == "/srv/runs"
    assert full.host == "0.0.0.0"
    assert full.port == 9766
    assert full.auth == "token"
    assert full.token_file == "/etc/hypergan/token"
    assert full.view is True
    assert full.view_host == "127.0.0.1"
    assert full.view_port == 8777
    assert full.view_auth == "token"
    assert full.public_origin == "https://box.tailnet.ts.net"
    assert full.open_browser is True
    assert full.source_url == "https://vps.example.com/"
    assert cli._parse_mirror_runs(full.runs) == ("run-a", "run-b", "run-c")
    assert full.checkpoints == "all"
    assert full.lease_seconds == 45.0
    assert full.max_upload_gb == 2.5
    assert full.ca_cert == "/etc/ssl/custom-ca.pem"
    assert full.no_project is True
    assert full.json is True


def _install_serve_mirror_stub(monkeypatch, fn):
    stub_mod = types.ModuleType("hypergan.mirror.server")
    stub_mod.serve_mirror = fn
    monkeypatch.setitem(sys.modules, "hypergan.mirror.server", stub_mod)


def test_mirror_cli_refuses_raw_token_flag(capsys):
    parser = cli._parser()
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["mirror", "--token", "secret-in-argv"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "HYPERGAN_MIRROR_TOKEN" in err
    assert "--token-file" in err


@pytest.mark.parametrize("bind_host", ["0.0.0.0", "::", "192.168.1.50"])
def test_mirror_cli_refuses_auth_none_on_non_loopback(bind_host, capsys):
    rc = cli.main(["mirror", "runs", "--host", bind_host, "--auth", "none"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "--auth none" in err
    assert "--auth token" in err


def test_mirror_cli_refuses_auth_none_on_non_loopback_json(capsys):
    rc = cli.main(["mirror", "runs", "-b", "0.0.0.0", "--auth", "none", "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["error"]["type"] == "MirrorAuthError"
    assert "--auth token" in payload["error"]["message"]


def test_mirror_cli_delegates_validated_config_to_serve_mirror(monkeypatch):
    seen: list[MirrorServerConfig] = []

    def fake_serve_mirror(cfg: MirrorServerConfig) -> int:
        seen.append(cfg)
        return 0

    _install_serve_mirror_stub(monkeypatch, fake_serve_mirror)
    monkeypatch.setenv(MIRROR_CERT_PIN_ENV, VALID_PIN)

    rc = cli.main(
        [
            "mirror",
            "my-runs",
            "--host",
            "127.0.0.1",
            "--port",
            "8766",
            "--auth",
            "none",
            "--view",
            "--view-port",
            "8770",
            "--from",
            "https://vps.example.com:8443/",
            "--runs",
            "alpha,beta",
            "--runs",
            "gamma",
            "--checkpoints",
            "bundle",
            "--lease-seconds",
            "60",
            "--max-upload-gb",
            "1.5",
            "--ca-cert",
            "/tmp/ca.pem",
            "--no-project",
            "--json",
        ]
    )
    assert rc == 0
    assert len(seen) == 1
    cfg = seen[0]
    assert isinstance(cfg, MirrorServerConfig)
    assert cfg.root == "my-runs"
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 8766
    assert cfg.auth == "none"
    assert cfg.view is True
    assert cfg.view_port == 8770
    assert cfg.source_url == "https://vps.example.com:8443"
    assert cfg.runs == ("alpha", "beta", "gamma")
    assert cfg.checkpoints == "bundle"
    assert cfg.lease_seconds == 60.0
    assert cfg.max_upload_gb == 1.5
    assert cfg.ca_cert == "/tmp/ca.pem"
    assert cfg.cert_pin == VALID_PIN
    assert cfg.project is False
    assert cfg.json_output is True


def test_mirror_cli_actionable_error_when_web_extras_missing(monkeypatch, capsys):
    def missing_starlette(_cfg: MirrorServerConfig) -> int:
        raise ModuleNotFoundError("No module named 'starlette'", name="starlette")

    _install_serve_mirror_stub(monkeypatch, missing_starlette)

    rc = cli.main(["mirror", "runs"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "hypergan[web]" in err
    assert "starlette" in err


# ==============================================================================
# 2. `hypergan train` & `hypergan resume` --mirror* flags & viewer suppression
# ==============================================================================


@pytest.mark.parametrize("subcmd", ["train", "resume"])
def test_train_and_resume_mirror_flags_and_no_raw_token(subcmd):
    parser = cli._parser()

    defaults = parser.parse_args([subcmd, "target"])
    assert defaults.mirror is None
    assert defaults.mirror_checkpoints == "latest"
    assert defaults.mirror_token_file is None
    assert defaults.mirror_ca_cert is None
    assert defaults.mirror_drain_timeout == DEFAULT_DRAIN_TIMEOUT == 30.0

    parsed = parser.parse_args(
        [
            subcmd,
            "target",
            "--mirror",
            "https://mirror.example.com:8766/",
            "--mirror-checkpoints",
            "all",
            "--mirror-token-file",
            "/tmp/mirror.tok",
            "--mirror-ca-cert",
            "/tmp/ca.pem",
            "--mirror-drain-timeout",
            "12.5",
        ]
    )
    assert parsed.mirror == "https://mirror.example.com:8766/"
    assert parsed.mirror_checkpoints == "all"
    assert parsed.mirror_token_file == "/tmp/mirror.tok"
    assert parsed.mirror_ca_cert == "/tmp/ca.pem"
    assert parsed.mirror_drain_timeout == 12.5

    # Raw --mirror-token CLI flag must NEVER exist.
    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args([subcmd, "target", "--mirror", "https://mirror.example.com", "--mirror-token", "secret"])
    assert excinfo.value.code == 2


def test_train_cli_rejects_embedded_credentials_in_mirror_url(tmp_path, capsys):
    cfg_path = _make_project(tmp_path)
    rc = cli.main(["train", str(cfg_path), "--mirror", "https://user:pass@mirror.example.com"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "embedded credentials" in err


def test_train_cli_rejects_mirror_token_file_without_url(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(MIRROR_URL_ENV, raising=False)
    cfg_path = _make_project(tmp_path)
    rc = cli.main(["train", str(cfg_path), "--mirror-token-file", "/tmp/tok"])
    assert rc == 1
    assert "--mirror URL" in capsys.readouterr().err


def test_train_cli_refuses_mirror_with_federated_worker(tmp_path, capsys):
    cfg_path = _make_project(tmp_path)
    rc = cli.main(
        [
            "train",
            str(cfg_path),
            "--federated",
            "worker",
            "--fed-master",
            "tcp://127.0.0.1:29600",
            "--mirror",
            "https://mirror.example.com",
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "--federated worker" in err
    assert "Master" in err


def test_train_and_resume_cli_mirror_fallback_and_viewer_suppression(tmp_path, monkeypatch):
    cfg_path, run_dir, _, _ = _make_stopped_run(tmp_path)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("HYPERGAN_NO_SERVER", raising=False)
    monkeypatch.setenv(MIRROR_URL_ENV, "https://env-mirror.example.com/")
    monkeypatch.setenv(MIRROR_CERT_PIN_ENV, VALID_PIN)

    # Pretend stdin/stdout are interactive TTYs so local viewer WOULD autostart without suppression.
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    viewer_calls: list[dict] = []
    monkeypatch.setattr(
        "hypergan.web_autostart.ensure_dashboard_running",
        lambda *a, **kw: viewer_calls.append({"args": a, "kwargs": kw}) or "http://127.0.0.1:8765",
    )
    monkeypatch.setattr(
        "hypergan.web_autostart.training_viewer",
        lambda *a, **kw: nullcontext(),
    )

    prepared_mirrors: list[MirrorConfig | None] = []

    def fake_prepare(model, target_dir=None, steps=None, **kwargs):
        prepared_mirrors.append(kwargs.get("mirror"))
        cfg = hg.resolve(model)
        return types.SimpleNamespace(
            config=cfg,
            federated=None,
            profile=None,
            run_dir=Path(target_dir),
            run=lambda on_event=None: {"status": "complete", "steps": 1, "run_id": "r1"},
        )

    def fake_prepare_resume(target_dir, ckpt=None, model=None, **kwargs):
        prepared_mirrors.append(kwargs.get("mirror"))
        cfg = load_config(cfg_path)
        return types.SimpleNamespace(
            config=cfg,
            federated=None,
            profile=None,
            run_dir=Path(target_dir),
            run=lambda on_event=None: {"status": "complete", "steps": 2, "run_id": "r1"},
        )

    monkeypatch.setattr(api, "prepare", fake_prepare)
    monkeypatch.setattr(api, "prepare_resume", fake_prepare_resume)

    # 1. `train` with HYPERGAN_MIRROR_URL suppresses local viewer autostart by default.
    rc = cli.main(["train", str(cfg_path), "--run-dir", str(tmp_path / "new-run"), "--mirror-checkpoints", "bundle"])
    assert rc == 0
    assert viewer_calls == []
    assert len(prepared_mirrors) == 1
    assert prepared_mirrors[0] == MirrorConfig(
        url="https://env-mirror.example.com",
        checkpoints="bundle",
        cert_pin=VALID_PIN,
        drain_timeout=30.0,
    )

    # 2. `resume` with explicit `--mirror` also suppresses local viewer autostart by default.
    rc = cli.main(
        [
            "resume",
            str(run_dir),
            "--mirror",
            "http://127.0.0.1:8766",
            "--mirror-checkpoints",
            "none",
            "--mirror-drain-timeout",
            "2.0",
        ]
    )
    assert rc == 0
    assert viewer_calls == []
    assert prepared_mirrors[1] == MirrorConfig(
        url="http://127.0.0.1:8766",
        checkpoints="none",
        cert_pin=VALID_PIN,
        drain_timeout=2.0,
    )

    # 3. Passing `--server` explicitly overrides suppression and starts the local viewer!
    rc = cli.main(
        [
            "train",
            str(cfg_path),
            "--run-dir",
            str(tmp_path / "with-viewer"),
            "--mirror",
            "http://127.0.0.1:8766",
            "--server",
        ]
    )
    assert rc == 0
    assert len(viewer_calls) == 1


# ==============================================================================
# 3. Python API (`hg.mirror`, `hg.train`, `hg.resume`) & execution plumbing
# ==============================================================================


def test_api_train_and_resume_delegate_mirror_to_run_controller(tmp_path, monkeypatch):
    cfg_path, run_dir, _, _ = _make_stopped_run(tmp_path)
    monkeypatch.delenv(MIRROR_URL_ENV, raising=False)

    seen_calls: list[tuple[str, MirrorConfig | None]] = []

    def fake_run_train(*args, **kwargs):
        seen_calls.append(("run_train", kwargs.get("mirror")))
        out_dir = Path(args[1])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest.json").write_text(json.dumps({"run_id": "t1", "status": "complete", "steps": 1}))
        return {"run_id": "t1", "status": "complete", "steps": 1}

    def fake_run_resume(*args, **kwargs):
        seen_calls.append(("run_resume", kwargs.get("mirror")))
        return {"run_id": "mirror-cli-fixture", "status": "complete", "steps": 2}

    monkeypatch.setattr("hypergan.run_controller.run_train", fake_run_train)
    monkeypatch.setattr("hypergan.run_controller.run_resume", fake_run_resume)
    monkeypatch.setattr(execution, "require_main_guard", lambda _reason: None)

    model = hg.load(cfg_path)
    hg.train(
        model,
        tmp_path / "api-train-run",
        steps=1,
        mirror="https://mirror.example.com/",
        mirror_checkpoints="all",
        mirror_token="tok-secret",
        mirror_cert_pin=VALID_PIN,
        mirror_drain_timeout=3.5,
    )
    hg.resume(
        run_dir,
        mirror=MirrorConfig(url="http://127.0.0.1:8766", checkpoints="bundle", drain_timeout=1.5),
    )

    assert len(seen_calls) == 2
    assert seen_calls[0][0] == "run_train"
    assert seen_calls[0][1] == MirrorConfig(
        url="https://mirror.example.com",
        checkpoints="all",
        token="tok-secret",
        cert_pin=VALID_PIN,
        drain_timeout=3.5,
    )
    assert seen_calls[1][0] == "run_resume"
    assert seen_calls[1][1] == MirrorConfig(
        url="http://127.0.0.1:8766",
        checkpoints="bundle",
        drain_timeout=1.5,
    )


def test_execution_refuses_mirror_on_federated_worker_and_skips_replicated_followers(tmp_path, monkeypatch):
    cfg_path = _make_project(tmp_path)

    with pytest.raises(ValueError, match="federated worker"):
        execution.prepare_train(
            cfg_path,
            tmp_path / "worker-run",
            federated={"role": "worker", "master": "tcp://127.0.0.1:29600"},
            mirror="https://mirror.example.com",
        )

    # Replicated node_rank=0 forwards mirror; follower (node_rank=1) never forwards mirror.
    from hypergan import replicated_execution

    controller_mirrors: list[MirrorConfig | None] = []
    follower_calls: list[dict] = []
    monkeypatch.setattr(
        "hypergan.run_controller.run_train",
        lambda *a, **kw: controller_mirrors.append(kw.get("mirror")) or {"status": "complete"},
    )
    monkeypatch.setattr(
        replicated_execution,
        "run_follower",
        lambda *a, **kw: follower_calls.append(kw) or {"status": "completed", "node_rank": 1},
    )

    mirror_cfg = MirrorConfig(url="https://mirror.example.com").validate(require_url=True)
    prof_node0 = {
        "schema_version": 1,
        "execution": {
            "name": "cpu-replicated-gloo",
            "world_size": 4,
            "nodes": 2,
            "node_rank": 0,
            "ranks_per_node": 2,
            "rendezvous": "tcp://127.0.0.1:29500",
        },
    }
    prof_node1 = {
        "schema_version": 1,
        "execution": {
            "name": "cpu-replicated-gloo",
            "world_size": 4,
            "nodes": 2,
            "node_rank": 1,
            "ranks_per_node": 2,
            "rendezvous": "tcp://127.0.0.1:29500",
        },
    }

    replicated_execution.run_train(cfg_path, tmp_path / "rep0", profile=prof_node0, mirror=mirror_cfg)
    replicated_execution.run_train(cfg_path, tmp_path / "rep1", profile=prof_node1, mirror=mirror_cfg)

    assert controller_mirrors == [mirror_cfg]
    assert len(follower_calls) == 1
    assert "mirror" not in follower_calls[0]


def test_federated_local_forwards_mirror_without_token_on_disk_or_workers(tmp_path, monkeypatch):
    from hypergan.federated import local as fed_local

    cfg_path = _make_project(tmp_path)
    run_dir = tmp_path / "local-fed-run"
    spawned: list[tuple[list[str], dict[str, str]]] = []
    monkeypatch.setenv(MIRROR_URL_ENV, "https://env-mirror.example.com")
    monkeypatch.setenv(MIRROR_TOKEN_ENV, "env-secret")
    monkeypatch.setenv(MIRROR_CERT_PIN_ENV, VALID_PIN)

    class FakeProc:
        def __init__(self, pid: int, cmd: list[str], env: dict[str, str]):
            self.pid = pid
            self.cmd = cmd
            self.env = env
            self.returncode = 0
            self._polls = 0
            if "master.json" in cmd[-1]:
                # Publish active federated.json so launcher spawns the worker process too.
                (run_dir / "federated.json").write_text(
                    json.dumps({"pid": pid, "port": 29601, "phase": "active", "uri": "tcp://127.0.0.1:29601"})
                )

        def poll(self):
            self._polls += 1
            if "master.json" in self.cmd[-1] and self._polls <= 2:
                return None
            return 0

        def wait(self, timeout=None):
            return 0

    next_pid = [42000]

    def fake_popen(cmd, env=None, **kwargs):
        next_pid[0] += 1
        spawned.append((list(cmd), dict(env or {})))
        return FakeProc(next_pid[0], cmd, env or {})

    monkeypatch.setattr(fed_local.subprocess, "Popen", fake_popen)

    mirror_cfg = MirrorConfig(
        url="https://mirror.example.com",
        checkpoints="latest",
        token="super-secret-mirror-token",
        cert_pin=VALID_PIN,
        drain_timeout=4.0,
    ).validate(require_url=True)

    launcher = fed_local.LocalFederatedLauncher(
        cfg_path,
        run_dir,
        steps=2,
        federated_config={"role": "local", "islands": ["cpu", "cpu"]},
        mirror=mirror_cfg,
    )
    launcher.run()

    assert len(spawned) == 2
    master_cmd, master_env = spawned[0]
    worker_cmd, worker_env = spawned[1]
    # Secret token never in argv and never in master.json!
    assert "super-secret-mirror-token" not in " ".join(master_cmd)
    master_spec_path = run_dir / ".federated-launch" / "master.json"
    master_spec = json.loads(master_spec_path.read_text(encoding="utf-8"))
    assert "super-secret-mirror-token" not in json.dumps(master_spec)
    assert master_spec["mirror"]["url"] == "https://mirror.example.com"
    assert master_spec["mirror"]["checkpoints"] == "latest"
    assert master_spec["mirror"]["drain_timeout"] == 4.0
    assert master_env[MIRROR_TOKEN_ENV] == "super-secret-mirror-token"
    assert master_env[MIRROR_CERT_PIN_ENV] == VALID_PIN

    # Worker spec & env must NEVER contain mirror config or mirror secrets.
    worker_spec = json.loads((run_dir / ".federated-launch" / "worker-1.json").read_text(encoding="utf-8"))
    assert "mirror" not in worker_spec
    assert "super-secret-mirror-token" not in " ".join(worker_cmd)
    for forbidden_env in (MIRROR_URL_ENV, MIRROR_TOKEN_ENV, MIRROR_CERT_PIN_ENV):
        assert forbidden_env not in worker_env

    # Verify _run_subproc reconstructs MirrorConfig and forwards to run_federated_master.
    subproc_mirrors: list[MirrorConfig | None] = []
    monkeypatch.setattr(
        "hypergan.federated.master.run_federated_master",
        lambda *a, **kw: subproc_mirrors.append(kw.get("mirror")) or {"status": "complete"},
    )
    assert fed_local._run_subproc(str(master_spec_path)) == 0
    assert subproc_mirrors == [
        MirrorConfig(
            url="https://mirror.example.com",
            checkpoints="latest",
            token=None,
            cert_pin=VALID_PIN,
            drain_timeout=4.0,
        )
    ]


def test_federated_master_forwards_mirror_to_run_controller(tmp_path, monkeypatch):
    from hypergan.federated.master import run_federated_master

    cfg_path = _make_project(tmp_path)
    seen: list[MirrorConfig | None] = []
    monkeypatch.setattr(
        "hypergan.run_controller.run_train",
        lambda *a, **kw: seen.append(kw.get("mirror")) or {"status": "complete"},
    )

    mirror_cfg = MirrorConfig(url="https://mirror.example.com", checkpoints="bundle").validate(require_url=True)
    run_federated_master(
        cfg_path,
        tmp_path / "fed-master-run",
        steps=2,
        federated_config={"role": "master", "bind": "127.0.0.1:0"},
        mirror=mirror_cfg,
    )
    assert seen == [mirror_cfg]


def test_api_mirror_and_callable_package_delegation(monkeypatch):
    # Ensure importing hypergan.mirror symbols never breaks hg.mirror(...) callability.
    from hypergan.mirror import MirrorConfig as _MC  # noqa: F401

    seen: list[MirrorServerConfig] = []

    def fake_serve(cfg: MirrorServerConfig) -> int:
        seen.append(cfg)
        return 0

    _install_serve_mirror_stub(monkeypatch, fake_serve)

    assert hg.mirror("runs", port=8766, auth="token", view=True, runs=["r1", "r2"]) == 0
    assert api.mirror(MirrorServerConfig(root="runs2", host="127.0.0.1", port=8777, auth="none")) == 0
    assert len(seen) == 2
    assert seen[0].root == "runs"
    assert seen[0].view is True
    assert seen[0].runs == ("r1", "r2")
    assert seen[1].root == "runs2"
    assert seen[1].auth == "none"

    # Non-loopback --auth none refused via API too.
    with pytest.raises(MirrorAuthError, match="--auth token"):
        hg.mirror("runs", host="0.0.0.0", auth="none")

    # Missing [web] extras produces actionable RuntimeError.
    def missing_uvicorn(_cfg: MirrorServerConfig) -> int:
        raise ModuleNotFoundError("No module named 'uvicorn'", name="uvicorn")

    _install_serve_mirror_stub(monkeypatch, missing_uvicorn)
    with pytest.raises(RuntimeError, match=r"hypergan\[web\]"):
        hg.mirror("runs")


# ==============================================================================
# 4. Torch-free & Starlette-free import hygiene
# ==============================================================================


def test_import_hypergan_and_mirror_stays_torch_free_and_starlette_free():
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else SRC_DIR

    code = """
import contextlib
import importlib.abc
import io
import sys

FORBIDDEN = {'torch', 'particlegan', 'starlette', 'uvicorn'}

class BlockForbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in FORBIDDEN:
            raise AssertionError('Unexpected heavy/web import: ' + fullname)

sys.meta_path.insert(0, BlockForbidden())

import hypergan as hg
assert 'mirror' in hg.__all__
assert callable(hg.mirror)
from hypergan.mirror import MirrorConfig, MirrorServerConfig, DEFAULT_MIRROR_PORT
assert DEFAULT_MIRROR_PORT == 8766
assert callable(hg.mirror)

from hypergan import cli
for argv in (['mirror', '--help'], ['train', '--help'], ['resume', '--help']):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            cli.main(argv)
        except SystemExit as exc:
            assert exc.code == 0, (argv, exc.code)
    out = buf.getvalue()
    if argv[0] == 'mirror':
        assert '--from' in out and '--lease-seconds' in out
        assert '--token ' not in out
    else:
        assert '--mirror ' in out and '--mirror-checkpoints' in out
        assert '--mirror-token ' not in out

for mod in FORBIDDEN:
    assert mod not in sys.modules, f'{mod} was imported unexpectedly'
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
