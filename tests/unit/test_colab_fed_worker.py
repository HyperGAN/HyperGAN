"""Torch-free unit tests for `scripts/colab_fed_worker.py` (pure mocked subprocesses, zero live Colab calls)."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import shlex
import socket
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "colab_fed_worker.py"

_SPEC = importlib.util.spec_from_file_location("colab_fed_worker", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
cfw = importlib.util.module_from_spec(_SPEC)
sys.modules["colab_fed_worker"] = cfw
_SPEC.loader.exec_module(cfw)


@pytest.fixture(autouse=True)
def _clean_shutdown_state():
    cfw._reset_shutdown_state()
    yield
    cfw._reset_shutdown_state()


# ---------------------------------------------------------------------------
# Torch-free, validation, GPU fallback, PIN & URI helpers
# ---------------------------------------------------------------------------


def test_module_is_torch_free() -> None:
    code = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('colab_fed_worker', sys.argv[1]); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['colab_fed_worker'] = mod; "
        "spec.loader.exec_module(mod); "
        "assert 'torch' not in sys.modules, 'colab_fed_worker imported torch'"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code, str(SCRIPT_PATH)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


def test_validate_worker_count_enforces_hard_cap() -> None:
    assert cfw.validate_worker_count(1) == 1
    assert cfw.validate_worker_count(2) == 2
    assert cfw.validate_worker_count(3) == 3

    for bad in (0, -1, True, False):
        with pytest.raises(ValueError):
            cfw.validate_worker_count(bad)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="hard cap"):
        cfw.validate_worker_count(4)

    with pytest.raises(ValueError, match="hard safety cap"):
        cfw.validate_worker_count(2, max_workers=4)

    assert cfw.validate_worker_count(4, max_workers=4, allow_over_cap=True) == 4


def test_gpu_normalization_and_fallback_candidates() -> None:
    assert cfw.normalize_gpu("l4") == "L4"
    assert cfw.normalize_gpu("CPU") == "cpu"
    assert cfw.build_gpu_candidates("L4", "L4,G4,A100,T4") == ["L4", "G4", "A100", "T4"]
    assert cfw.build_gpu_candidates("A100", "L4,G4,A100,T4") == ["A100", "L4", "G4", "T4"]
    with pytest.raises(ValueError, match="Unsupported --gpu"):
        cfw.normalize_gpu("V100")


def test_tls_pin_and_master_uri_resolution() -> None:
    hex64 = "ABCDEF0123456789" * 4
    assert cfw.normalize_tls_pin(hex64) == f"sha256:{hex64.lower()}"
    assert cfw.normalize_tls_pin(f"SHA256:{hex64}") == f"sha256:{hex64.lower()}"
    assert cfw.normalize_tls_pin(None) is None
    with pytest.raises(ValueError, match="--pin"):
        cfw.normalize_tls_pin("sha256:tooshort")

    assert cfw.resolve_master_scheme("auto", f"sha256:{hex64.lower()}") == "tls"
    assert cfw.resolve_master_scheme("auto", None) == "tcp"
    assert cfw.resolve_master_scheme("tls", None) == "tls"
    with pytest.raises(ValueError, match="Cannot combine --scheme tcp with --pin"):
        cfw.resolve_master_scheme("tcp", f"sha256:{hex64.lower()}")

    assert cfw.build_master_uri(29600, scheme="tls") == "tls://127.0.0.1:29600"
    assert cfw.build_master_uri(29600, scheme="tcp") == "tcp://127.0.0.1:29600"
    with pytest.raises(ValueError):
        cfw.build_master_uri(0, scheme="tcp")


def test_control_socket_path_stays_short_under_unix_path_max() -> None:
    p = cfw.make_control_socket_path(
        "very-long-worker-name-for-federated-training-slot-1",
        salt="/some/very/deep/nested/directory/path/that/would/otherwise/exceed/108/bytes/runs/colab/fed-20261208",
    )
    assert len(str(p)) < 60
    assert p.name.startswith("hgfed-")
    assert p.suffix == ".ctl"


# ---------------------------------------------------------------------------
# Secret hygiene & hypergan join argv
# ---------------------------------------------------------------------------


def test_load_bearer_token_from_file_and_env(tmp_path: Path) -> None:
    secret = "tok_live_super_secret_9876543210"
    tok_file = tmp_path / "fed.token"
    tok_file.write_text(f"  {secret}\n", encoding="utf-8")

    val, src = cfw.load_bearer_token(token_file=tok_file)
    assert val == secret
    assert src == f"file:{tok_file}"

    val2, src2 = cfw.load_bearer_token(env={"HYPERGAN_FED_TOKEN": f" {secret} \n"})
    assert val2 == secret
    assert src2 == "env:HYPERGAN_FED_TOKEN"

    val3, src3 = cfw.load_bearer_token(env={})
    assert val3 is None
    assert src3 == "none"

    empty_file = tmp_path / "empty.token"
    empty_file.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        cfw.load_bearer_token(token_file=empty_file)

    with pytest.raises(FileNotFoundError):
        cfw.load_bearer_token(token_file=tmp_path / "does-not-exist.token")


def test_join_argv_never_contains_token_and_maps_all_flags() -> None:
    pin = "sha256:" + ("a" * 64)
    opts = cfw.JoinOptions(
        master_host="127.0.0.1",
        master_port=29600,
        remote_port=29700,
        scheme="tls",
        tls_pin=pin,
        batch_size=128,
        precision="bf16_channels_last",
        data_root="/content/data/cifar10",
        sync_every=200,
        max_round_seconds=45.0,
        heartbeat=10.0,
        reconnect_max=600.0,
        async_sync=True,
        reverse_merge_alpha=0.8,
        max_overlap_steps=50,
        wire_compression="zstd",
        max_seconds=3600.0,
        stop_after_steps=5000,
        trust_remote_config=True,
    )
    argv = cfw.build_hypergan_join_argv(opts, remote_run_dir="/content/runs/w1", label="colab-w1", gpu="L4")
    assert argv[:3] == ["hypergan", "join", "tls://127.0.0.1:29700"]
    assert "--device" in argv and argv[argv.index("--device") + 1] == "cuda:0"
    assert "--pin" in argv and argv[argv.index("--pin") + 1] == pin
    assert "--async-sync" in argv
    assert "--stop-after-steps" in argv and argv[argv.index("--stop-after-steps") + 1] == "5000"
    assert "--wire-compression" in argv and argv[argv.index("--wire-compression") + 1] == "zstd"
    assert "--trust-remote-config" in argv
    assert "--token" not in argv and "--fed-token" not in argv

    cpu_argv = cfw.build_hypergan_join_argv(
        cfw.JoinOptions(remote_port=29600, scheme="tcp", async_sync=False),
        remote_run_dir="/content/runs/cpu1",
        label="cpu-1",
        gpu="cpu",
    )
    assert cpu_argv[cpu_argv.index("--device") + 1] == "cpu"
    assert "--no-async-sync" in cpu_argv


def test_secret_never_leaks_in_launch_script_logs_or_dry_run(tmp_path: Path) -> None:
    secret = "hg_secret_token_DO_NOT_LOG_xyz123"
    tok_file = tmp_path / "secret.tok"
    tok_file.write_text(secret + "\n", encoding="utf-8")
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    (wheels_dir / "hypergan-2.3.0-py3-none-any.whl").write_bytes(b"wheel")
    priv_key = tmp_path / "id_ed25519"
    pub_key = tmp_path / "id_ed25519.pub"
    priv_key.write_text("dummy", encoding="utf-8")
    pub_key.write_text("ssh-ed25519 AAAA dummy\n", encoding="utf-8")

    # 1. Dry-run JSON must NEVER include secret
    plan = cfw.execute_federated_workers(
        workers=2,
        gpu="L4",
        token_file=tok_file,
        wheels_dir=wheels_dir,
        runs_dir=tmp_path / "runs",
        state_dir=tmp_path / "state",
        ssh_key=priv_key,
        dry_run=True,
    )
    assert plan["status"] == "dry_run"
    assert plan["auth_configured"] is True
    assert secret not in json.dumps(plan)

    # 2. Launch script reads & unlinks chmod-600 token file and never contains secret or `set -x`
    worker = cfw.ColabFederatedWorker(
        worker_name="hgfed-l4-w1",
        run_name="fed-w1",
        label="fed-w1",
        gpu="L4",
        fallback_gpus="L4,G4",
        batch_dir=tmp_path / "batch",
        state_dir=tmp_path / "state",
        runs_dir=tmp_path / "runs",
        wheels_dir=wheels_dir,
        ssh_priv_key=priv_key,
        ssh_pub_key=pub_key,
        join_opts=cfw.JoinOptions(),
        bearer_token=secret,
    )
    script = worker.build_launch_script()
    assert secret not in script
    assert "set -x" not in script
    assert cfw.REMOTE_TOKEN_FILE in script
    assert "export HYPERGAN_FED_TOKEN" in script
    assert f"rm -f {shlex.quote(cfw.REMOTE_TOKEN_FILE)}" in script

    # 3. Worker logger redacts any accidental secret occurrence
    worker._log(f"Error echoing {secret} accidentally")
    log_text = worker.log.read_text(encoding="utf-8")
    assert secret not in log_text
    assert "[REDACTED]" in log_text

    # 4. Token delivery streams via stdin_bytes with umask 077 + chmod 600 and log_output=False
    captured_calls: list[dict[str, Any]] = []

    class _FakeTunnel:
        def run_ssh(self, remote_cmd: str, **kwargs: Any) -> tuple[int, str]:
            captured_calls.append({"cmd": remote_cmd, **kwargs})
            return 0, ""

    worker.tunnel = _FakeTunnel()  # type: ignore[assignment]
    worker.deliver_token_safely()
    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert secret not in call["cmd"]
    assert "umask 077" in call["cmd"]
    assert "chmod 600" in call["cmd"]
    assert call["stdin_bytes"] == (secret + "\n").encode("utf-8")
    assert call["log_output"] is False
    assert secret in call["redact_values"]


# ---------------------------------------------------------------------------
# Watchdog, Session Registry, Hard Timeouts, Tarball Safety, Master Check
# ---------------------------------------------------------------------------


def test_watchdog_script_structure_and_validation() -> None:
    script = cfw.build_watchdog_arm_script(max_seconds=3600, idle_grace_seconds=300, stall_seconds=900)
    assert "TBE_RUNTIME_ADDR" in script
    assert "/unassign" in script
    assert "worker.log" in script
    assert "worker_receipt.json" in script
    assert "/content/watchdog.py" in script

    with pytest.raises(ValueError):
        cfw.build_watchdog_arm_script(max_seconds=0)


def test_active_session_registry_tracks_and_stops_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_dir = tmp_path / "state"
    reg = cfw.ActiveSessionRegistry(colab_bin="/fake/colab", state_dir=state_dir)
    cfg1 = tmp_path / "w1.colab.json"
    cfg2 = tmp_path / "w2.colab.json"
    reg.register("sess-1", cfg1, gpu="L4", batch_dir=tmp_path)
    reg.register("sess-2", cfg2, gpu="A100", batch_dir=tmp_path)

    rec1 = json.loads((state_dir / "sessions" / "sess-1.json").read_text(encoding="utf-8"))
    assert rec1["schema_version"] == 1
    assert rec1["status"] == "active"
    assert rec1["gpu"] == "L4"

    stop_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        stop_cmds.append(list(cmd))
        if "sess-2" in cmd:
            return 1, "transient stop error"
        return 0, "stopped"

    monkeypatch.setattr(cfw, "run_with_hard_timeout", _fake_run)
    outcomes = reg.stop_all()
    assert len(stop_cmds) == 2
    assert {o["session"]: o["rc"] for o in outcomes} == {"sess-1": 0, "sess-2": 1}

    rec1_after = json.loads((state_dir / "sessions" / "sess-1.json").read_text(encoding="utf-8"))
    rec2_after = json.loads((state_dir / "sessions" / "sess-2.json").read_text(encoding="utf-8"))
    assert rec1_after["status"] == "stopped"
    assert rec2_after["status"] == "stop_failed"
    assert "sess-1" not in reg.sessions
    assert "sess-2" in reg.sessions


def test_run_with_hard_timeout_kills_hung_subprocess_and_redacts(tmp_path: Path) -> None:
    log_file = tmp_path / "cmd.log"
    rc, out = cfw.run_with_hard_timeout(
        [sys.executable, "-c", "print('hello secret_val_42')"],
        timeout_seconds=10.0,
        log_file=log_file,
        capture=True,
        redact_values=("secret_val_42",),
    )
    assert rc == 0
    assert "secret_val_42" not in out
    assert "[REDACTED]" in out
    assert "secret_val_42" not in log_file.read_text(encoding="utf-8")

    t0 = time.monotonic()
    rc_to, out_to = cfw.run_with_hard_timeout(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout_seconds=0.25,
        kill_grace=0.5,
        capture=True,
    )
    assert rc_to == 124
    assert "Hard-killing hung command" in out_to
    assert (time.monotonic() - t0) < 5.0

    ev = threading.Event()
    ev.set()
    rc_cancel, _ = cfw.run_with_hard_timeout(
        [sys.executable, "-c", "print('never')"],
        timeout_seconds=5.0,
        cancel_event=ev,
        capture=True,
    )
    assert rc_cancel == 130


def test_unpack_run_tarball_safe_and_rejects_traversal(tmp_path: Path) -> None:
    good_tar = tmp_path / "good.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        data = json.dumps({"worker_id": 1, "local_steps": 100}).encode("utf-8")
        ti = tarfile.TarInfo("worker_receipt.json")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
        log_b = b"step 100\n"
        ti2 = tarfile.TarInfo("worker.log")
        ti2.size = len(log_b)
        tf.addfile(ti2, io.BytesIO(log_b))

    dest = tmp_path / "unpacked"
    info = cfw.unpack_run_tarball(good_tar, dest)
    assert info["has_worker_receipt"] is True
    assert info["has_worker_log"] is True
    assert json.loads((dest / "worker_receipt.json").read_text(encoding="utf-8"))["worker_id"] == 1

    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        ti = tarfile.TarInfo("../escape.txt")
        ti.size = 4
        tf.addfile(ti, io.BytesIO(b"evil"))
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        cfw.unpack_run_tarball(bad_tar, tmp_path / "dest2")

    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        ti = tarfile.TarInfo("evil_link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError, match="unsafe link"):
        cfw.unpack_run_tarball(sym_tar, tmp_path / "dest3")


def test_check_master_reachable_live_loopback_and_closed_port() -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    try:
        assert cfw.check_master_reachable("127.0.0.1", port, wait_seconds=1.0) is True
    finally:
        srv.close()

    assert cfw.check_master_reachable("127.0.0.1", port, wait_seconds=0.1, connect_timeout=0.2) is False


# ---------------------------------------------------------------------------
# ReverseTunnelSupervisor (ControlMaster + -R + auto-reconnect + fallback upload)
# ---------------------------------------------------------------------------


def test_reverse_tunnel_command_and_reconnect_with_force(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ctl = tmp_path / "t.ctl"
    cfg = tmp_path / "w1.colab.json"
    priv = tmp_path / "id_ed25519"
    pub = tmp_path / "id_ed25519.pub"
    logs: list[str] = []

    sup = cfw.ReverseTunnelSupervisor(
        colab_bin="/fake/colab",
        cfg_path=cfg,
        session_name="hgfed-w1",
        ssh_priv_key=priv,
        ssh_pub_key=pub,
        ctl_path=ctl,
        master_host="127.0.0.1",
        master_port=29600,
        remote_port=29600,
        log_fn=logs.append,
        check_interval=60.0,
    )

    cmd0 = sup.build_master_ssh_cmd(force=False)
    assert "-M" in cmd0 and "-fN" in cmd0
    assert f"-S" in cmd0 and cmd0[cmd0.index("-S") + 1] == str(ctl)
    assert "ExitOnForwardFailure=yes" in cmd0
    assert "127.0.0.1:29600:127.0.0.1:29600" in cmd0
    proxy_opt = [c for c in cmd0 if c.startswith("ProxyCommand=")][0]
    assert "--proxy-mode" in proxy_opt and "--force" not in proxy_opt

    cmd_force = sup.build_master_ssh_cmd(force=True)
    proxy_force = [c for c in cmd_force if c.startswith("ProxyCommand=")][0]
    assert "--force" in proxy_force

    # Simulate: first open fails (stale sshd), retry with --force succeeds; then drop -> reconnect_now uses --force.
    popen_cmds: list[list[str]] = []
    alive_state = {"alive": False, "pid": 4242}

    class _FakeProc:
        def __init__(self, rc: int) -> None:
            self._rc = rc
            self.pid = 9999

        def wait(self, timeout: float | None = None) -> int:
            return self._rc

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        popen_cmds.append(list(cmd))
        # Fail first non-force connect, succeed on --force connects
        has_force = any("--force" in c for c in cmd)
        if not has_force:
            return _FakeProc(255)
        ctl.write_text("sock", encoding="utf-8")
        alive_state["alive"] = True
        alive_state["pid"] += 1
        return _FakeProc(0)

    def _fake_run(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        if "-O" in cmd and "check" in cmd:
            if alive_state["alive"] and ctl.exists():
                return 0, f"Master running (pid={alive_state['pid']})\n"
            return 255, "Control socket connect: No such file\n"
        if "-O" in cmd and "exit" in cmd:
            alive_state["alive"] = False
            ctl.unlink(missing_ok=True)
            return 0, "Exit request sent.\n"
        return 0, "ok\n"

    monkeypatch.setattr(cfw.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(cfw, "run_with_hard_timeout", _fake_run)
    monkeypatch.setattr(cfw.time, "sleep", lambda _s: None)
    monkeypatch.setattr(cfw.os, "kill", lambda _pid, _sig: None)

    sup.start()
    try:
        assert sup.connected is True
        assert sup.connect_count == 1
        assert sup.master_pid == 4243
        assert len(popen_cmds) == 2  # initial failed -> retried with --force

        # Simulate Colab dropping WebSocket after ~50 minutes
        alive_state["alive"] = False
        assert sup.reconnect_now() is True
        assert sup.reconnect_count == 1
        assert sup.connect_count == 2
        assert any("--force" in c for c in popen_cmds[-1])
    finally:
        sup.stop()
        assert not ctl.exists()


def test_upload_files_falls_back_to_tar_over_ssh_when_scp_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    whl = tmp_path / "hypergan-2.3.0-py3-none-any.whl"
    whl.write_bytes(b"fake-wheel-bytes")
    sup = cfw.ReverseTunnelSupervisor(
        colab_bin="/fake/colab",
        cfg_path=tmp_path / "w1.colab.json",
        session_name="hgfed-w1",
        ssh_priv_key=tmp_path / "k",
        ssh_pub_key=tmp_path / "k.pub",
        ctl_path=tmp_path / "t.ctl",
        master_host="127.0.0.1",
        master_port=29600,
        remote_port=29600,
        log_fn=lambda _m: None,
    )

    seen_cmds: list[list[str]] = []
    tar_received: dict[str, bytes] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        seen_cmds.append(list(cmd))
        if cmd[0] == "scp":
            return 1, "scp subsystem unavailable"
        if kwargs.get("stdin_bytes") is not None:
            tar_received["data"] = kwargs["stdin_bytes"]
        return 0, ""

    monkeypatch.setattr(cfw, "run_with_hard_timeout", _fake_run)
    rc, _out, method = sup.upload_files([whl], "/content/wheels")
    assert rc == 0
    assert method == "tar_over_ssh_controlmaster"
    assert any(c[0] == "scp" and "-O" in c for c in seen_cmds)
    # Verify tar payload actually contains our wheel
    with tarfile.open(fileobj=io.BytesIO(tar_received["data"]), mode="r:") as tf:
        names = tf.getnames()
        assert names == ["hypergan-2.3.0-py3-none-any.whl"]


# ---------------------------------------------------------------------------
# Full mocked multi-worker lifecycle, fallback GPU, teardown & graceful Ctrl-C
# ---------------------------------------------------------------------------


def _make_receipt_tar_bytes(worker_id: int, steps: int = 200) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        rec = json.dumps(
            {
                "role": "worker",
                "worker_id": worker_id,
                "total_local_steps": steps,
                "sync_count": 2,
                "gpu_util_pct": 98.5,
                "exit_reason": "stop_after_steps",
            }
        ).encode("utf-8")
        ti = tarfile.TarInfo("worker_receipt.json")
        ti.size = len(rec)
        tf.addfile(ti, io.BytesIO(rec))
        lg = b"[federated-worker] sync ok\n"
        ti2 = tarfile.TarInfo("worker.log")
        ti2.size = len(lg)
        tf.addfile(ti2, io.BytesIO(lg))
    return buf.getvalue()


def test_execute_federated_workers_end_to_end_mocked_with_gpu_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    (wheels_dir / "hypergan-2.3.0-py3-none-any.whl").write_bytes(b"whl1")
    (wheels_dir / "particlegan-0.16.2-py3-none-any.whl").write_bytes(b"whl2")
    priv_key = tmp_path / "id_ed25519"
    pub_key = tmp_path / "id_ed25519.pub"
    priv_key.write_text("priv", encoding="utf-8")
    pub_key.write_text("ssh-ed25519 AAAA test\n", encoding="utf-8")
    tok_file = tmp_path / "fed.tok"
    secret = "tok_e2e_never_leak_999999"
    tok_file.write_text(secret + "\n", encoding="utf-8")

    runs_dir = tmp_path / "runs"
    state_dir = tmp_path / "state"
    pin = "sha256:" + ("c" * 64)

    new_attempts: list[tuple[str, str]] = []
    stopped_sessions: list[str] = []
    poll_counts: dict[str, int] = {}
    delivered_tokens: list[bytes] = []
    configs_used: set[str] = set()

    class _FakePopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            self.cmd = list(cmd)
            self.pid = 7777
            # Mark ControlMaster socket file present on `ssh -M -S <ctl> -fN`
            if self.cmd[0] == "ssh" and "-M" in self.cmd:
                ctl_p = Path(self.cmd[self.cmd.index("-S") + 1])
                ctl_p.write_text("ctl", encoding="utf-8")

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def communicate(self, timeout: float | None = None) -> tuple[bytes, bytes]:
            # download_dir_tarball streams tar.gz on stdout
            return _make_receipt_tar_bytes(worker_id=1, steps=200), b""

        @property
        def returncode(self) -> int:
            return 0

    def _fake_run(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        if cmd[0] == "/fake/colab":
            cfg_idx = cmd.index("--config") + 1
            configs_used.add(cmd[cfg_idx])
            sub = cmd[cfg_idx + 1]
            sess = cmd[cmd.index("-s") + 1]
            if sub == "new":
                gpu = cmd[cmd.index("--gpu") + 1] if "--gpu" in cmd else "cpu"
                new_attempts.append((sess, gpu))
                # Simulate L4 503 capacity failure -> fallback to A100 succeeds!
                if gpu == "L4":
                    return 1, "Backend returned HTTP 503 while allocating L4"
                return 0, "Session READY."
            if sub == "exec":
                return 0, "WATCHDOG_OK addr=172.28.0.1:8011"
            if sub == "stop":
                stopped_sessions.append(sess)
                return 0, "Session terminated."
            return 0, ""

        if cmd[0] == "scp":
            return 0, ""

        if cmd[0] == "ssh":
            if "-O" in cmd and "check" in cmd:
                ctl_p = Path(cmd[cmd.index("-S") + 1])
                return (0, "Master running (pid=5555)\n") if ctl_p.exists() else (255, "no ctl")
            if "-O" in cmd and "exit" in cmd:
                ctl_p = Path(cmd[cmd.index("-S") + 1])
                ctl_p.unlink(missing_ok=True)
                return 0, "Exit request sent."
            remote_cmd = cmd[-1]
            if cfw.REMOTE_TOKEN_FILE in remote_cmd and kwargs.get("stdin_bytes"):
                assert secret not in remote_cmd
                delivered_tokens.append(kwargs["stdin_bytes"])
                return 0, ""
            if "VM_READY_JSON" in remote_cmd:
                ready = json.dumps({"cuda_device": "NVIDIA A100-SXM4-40GB", "hypergan": "2.3.0", "particlegan": "0.16.2"})
                return 0, f"COLAB_GPU_INFO: NVIDIA A100-SXM4-40GB, 40960 MiB, 580.82\nVM_READY_JSON:{ready}\n"
            if "DETACHED_DONE" in remote_cmd:
                ctl_key = cmd[cmd.index("-S") + 1]
                n = poll_counts.get(ctl_key, 0) + 1
                poll_counts[ctl_key] = n
                if n == 1:
                    return 0, "DETACHED_RUNNING\nDETACHED_TAIL:step 100 sync ok\n"
                return 0, "DETACHED_DONE:0\nDETACHED_TAIL:Worker 1 finished\nRECEIPT_PRESENT:1\n"
            return 0, "ok\n"

        return 0, ""

    monkeypatch.setattr(cfw.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(cfw, "run_with_hard_timeout", _fake_run)
    monkeypatch.setattr(cfw, "check_master_reachable", lambda *_a, **_kw: True)
    monkeypatch.setattr(cfw.time, "sleep", lambda _s: None)
    monkeypatch.setattr(cfw.os, "kill", lambda _pid, _sig: None)

    summary = cfw.execute_federated_workers(
        workers=2,
        gpu="L4",
        fallback_gpus="L4,A100",
        stagger_seconds=0.0,
        boot_retries=1,
        poll_seconds=2.0,
        tunnel_check_seconds=60.0,
        master_host="127.0.0.1",
        master_port=29600,
        tls_pin=pin,
        token_file=tok_file,
        wheels_dir=wheels_dir,
        run_prefix="v19-test",
        runs_dir=runs_dir,
        state_dir=state_dir,
        colab_bin="/fake/colab",
        ssh_key=priv_key,
        async_sync=True,
        stop_after_steps=200,
    )

    assert summary["status"] == "complete"
    assert len(summary["results"]) == 2
    assert not summary["worker_errors"]
    assert summary["auth_configured"] is True
    assert secret not in json.dumps(summary)

    # Both workers fell back L4 -> A100 using isolated --config files and released cleanly!
    assert len(configs_used) == 2
    assert len(delivered_tokens) == 2
    assert all(tok == (secret + "\n").encode("utf-8") for tok in delivered_tokens)
    for res in summary["results"]:
        assert res["requested_gpu"] == "L4"
        assert res["gpu"] == "A100"
        assert res["worker_rc"] == 0
        assert res["receipt"]["total_local_steps"] == 200
        run_dir = Path(res["local_run_dir"])
        assert (run_dir / "worker_receipt.json").is_file()
        assert (run_dir / "worker.log").is_file()
        assert (run_dir / "bridge_summary.json").is_file()
        assert secret not in (run_dir / "bridge_summary.json").read_text(encoding="utf-8")

    # Every provisioned session was stopped and marked stopped in runs/colab/sessions/
    session_files = sorted((state_dir / "sessions").glob("*.json"))
    assert len(session_files) == 2
    assert len(stopped_sessions) >= 2
    for sf in session_files:
        doc = json.loads(sf.read_text(encoding="utf-8"))
        assert doc["status"] == "stopped"


def test_watchdog_arm_failure_stops_vm_immediately(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    (wheels_dir / "hypergan-2.3.0-py3-none-any.whl").write_bytes(b"whl")
    priv = tmp_path / "id_ed25519"
    pub = tmp_path / "id_ed25519.pub"
    priv.write_text("p", encoding="utf-8")
    pub.write_text("pub", encoding="utf-8")

    reg = cfw.ActiveSessionRegistry(colab_bin="/fake/colab", state_dir=tmp_path / "state")
    stopped: list[str] = []

    def _fake_run(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        if "new" in cmd:
            return 0, "READY"
        if "exec" in cmd:
            return 1, "kernel exec failed"
        if "stop" in cmd:
            stopped.append(cmd[cmd.index("-s") + 1])
            return 0, "terminated"
        return 0, ""

    monkeypatch.setattr(cfw, "run_with_hard_timeout", _fake_run)
    monkeypatch.setattr(cfw.time, "sleep", lambda _s: None)

    worker = cfw.ColabFederatedWorker(
        worker_name="hgfed-wd-fail",
        run_name="wd-fail",
        label="wd-fail",
        gpu="L4",
        fallback_gpus=None,
        batch_dir=tmp_path / "batch",
        state_dir=tmp_path / "state",
        runs_dir=tmp_path / "runs",
        wheels_dir=wheels_dir,
        ssh_priv_key=priv,
        ssh_pub_key=pub,
        join_opts=cfw.JoinOptions(),
        colab_bin="/fake/colab",
        registry=reg,
    )
    with pytest.raises(RuntimeError, match="Failed to arm VM watchdog"):
        worker.start()

    assert worker.alive is False
    assert stopped == ["hgfed-wd-fail"]
    assert "hgfed-wd-fail" not in reg.sessions


def test_graceful_shutdown_sends_sigterm_for_preemption_flush(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    (wheels_dir / "hypergan-2.3.0-py3-none-any.whl").write_bytes(b"whl")
    priv = tmp_path / "id_ed25519"
    pub = tmp_path / "id_ed25519.pub"
    priv.write_text("p", encoding="utf-8")
    pub.write_text("pub", encoding="utf-8")

    worker = cfw.ColabFederatedWorker(
        worker_name="hgfed-sig",
        run_name="sig-w1",
        label="sig-w1",
        gpu="L4",
        fallback_gpus=None,
        batch_dir=tmp_path / "batch",
        state_dir=tmp_path / "state",
        runs_dir=tmp_path / "runs",
        wheels_dir=wheels_dir,
        ssh_priv_key=priv,
        ssh_pub_key=pub,
        join_opts=cfw.JoinOptions(),
        poll_seconds=2.0,
        graceful_stop_seconds=5.0,
    )

    sigterm_sent = {"sent": False}

    class _FakeTunnel:
        permanently_failed = False

        def check_alive(self) -> bool:
            return True

        def run_ssh(self, remote_cmd: str, **kwargs: Any) -> tuple[int, str]:
            if "DETACHED_DONE" in remote_cmd:
                # Request shutdown after first poll sees worker running
                cfw._request_shutdown(2)
                return 0, "DETACHED_RUNNING\n"
            if "kill -TERM" in remote_cmd:
                sigterm_sent["sent"] = True
                return 0, ""
            if "echo DONE" in remote_cmd:
                return 0, "DONE\n"
            return 0, ""

        def download_dir_tarball(self, remote_dir: str, local_tar: Path, **kwargs: Any) -> tuple[int, str]:
            local_tar.parent.mkdir(parents=True, exist_ok=True)
            local_tar.write_bytes(_make_receipt_tar_bytes(worker_id=2, steps=55))
            return 0, ""

        def stats(self) -> dict[str, Any]:
            return {"connect_count": 1, "reconnect_count": 0, "consecutive_failures": 0, "permanently_failed": False}

    worker.tunnel = _FakeTunnel()  # type: ignore[assignment]
    monkeypatch.setattr(cfw.time, "sleep", lambda _s: None)

    summary = worker.launch_and_monitor()
    assert sigterm_sent["sent"] is True
    assert summary["status"] == "interrupted"
    assert summary["receipt"]["total_local_steps"] == 55
    assert (tmp_path / "runs" / "sig-w1" / "worker_receipt.json").is_file()


def test_bootstrap_failure_releases_tunnel_and_vm_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    (wheels_dir / "hypergan-2.3.0-py3-none-any.whl").write_bytes(b"whl")
    priv = tmp_path / "id_ed25519"
    pub = tmp_path / "id_ed25519.pub"
    priv.write_text("p", encoding="utf-8")
    pub.write_text("pub", encoding="utf-8")

    reg = cfw.ActiveSessionRegistry(colab_bin="/fake/colab", state_dir=tmp_path / "state")
    events: list[str] = []

    class _FakePopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            self.pid = 8888
            if cmd[0] == "ssh" and "-M" in cmd:
                Path(cmd[cmd.index("-S") + 1]).write_text("ctl", encoding="utf-8")

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_run(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        if cmd[0] == "/fake/colab":
            if "new" in cmd:
                events.append("colab_new")
                return 0, "READY"
            if "exec" in cmd:
                events.append("watchdog_armed")
                return 0, "WATCHDOG_OK"
            if "stop" in cmd:
                events.append("colab_stop")
                return 0, "terminated"
        if cmd[0] == "ssh":
            if "-O" in cmd and "check" in cmd:
                ctl_p = Path(cmd[cmd.index("-S") + 1])
                return (0, "Master running (pid=1234)\n") if ctl_p.exists() else (255, "gone")
            if "-O" in cmd and "exit" in cmd:
                events.append("tunnel_exit")
                Path(cmd[cmd.index("-S") + 1]).unlink(missing_ok=True)
                return 0, "Exit request sent."
            if "VM_READY_JSON" in cmd[-1]:
                return 2, "CUDA unavailable"
            return 0, ""
        if cmd[0] == "scp":
            return 0, ""
        return 0, ""

    monkeypatch.setattr(cfw.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(cfw, "run_with_hard_timeout", _fake_run)
    monkeypatch.setattr(cfw.time, "sleep", lambda _s: None)
    monkeypatch.setattr(cfw.os, "kill", lambda _pid, _sig: None)

    worker = cfw.ColabFederatedWorker(
        worker_name="hgfed-boot-fail",
        run_name="boot-fail",
        label="boot-fail",
        gpu="L4",
        fallback_gpus=None,
        batch_dir=tmp_path / "batch",
        state_dir=tmp_path / "state",
        runs_dir=tmp_path / "runs",
        wheels_dir=wheels_dir,
        ssh_priv_key=priv,
        ssh_pub_key=pub,
        join_opts=cfw.JoinOptions(),
        colab_bin="/fake/colab",
        tunnel_check_seconds=60.0,
        registry=reg,
    )
    with pytest.raises(RuntimeError, match="VM wheel/dependency bootstrap failed"):
        worker.start()

    assert worker.alive is False
    assert worker.tunnel is None
    assert "tunnel_exit" in events
    assert "colab_stop" in events
    assert "hgfed-boot-fail" not in reg.sessions


def test_cli_main_dry_run_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    (wheels_dir / "hypergan-2.3.0-py3-none-any.whl").write_bytes(b"w")
    tok_file = tmp_path / "tok.txt"
    secret = "cli_dry_run_secret_4242"
    tok_file.write_text(secret + "\n", encoding="utf-8")
    pin_hex = "d" * 64

    rc = cfw.main(
        [
            "--workers",
            "2",
            "--gpu",
            "L4",
            "--fallback-gpus",
            "L4,G4,A100,T4",
            "--master-host",
            "127.0.0.1",
            "--master-port",
            "29600",
            "--pin",
            pin_hex,
            "--token-file",
            str(tok_file),
            "--wheels-dir",
            str(wheels_dir),
            "--run-prefix",
            "v19-cli",
            "--runs-dir",
            str(tmp_path / "runs"),
            "--state-dir",
            str(tmp_path / "state"),
            "--max-minutes",
            "90",
            "--async-sync",
            "--stop-after-steps",
            "1000",
            "--dry-run",
        ]
    )
    assert rc == 0
    raw_out = capsys.readouterr().out
    assert secret not in raw_out
    doc = json.loads(raw_out)
    assert doc["status"] == "dry_run"
    assert doc["master_uri_remote"] == "tls://127.0.0.1:29600"
    assert doc["tls_pin_configured"] is True
    assert doc["auth_configured"] is True
    assert len(doc["workers"]) == 2
    assert "--async-sync" in doc["workers"][0]["join_argv"]
    assert "--stop-after-steps" in doc["workers"][0]["join_argv"]


def test_build_cache_bundle_tar_follows_symlinks_and_validates(tmp_path: Path) -> None:
    real_dir = tmp_path / "real-src"
    (real_dir / "pkg").mkdir(parents=True)
    (real_dir / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    real_weights = tmp_path / "real-weights.pth"
    real_weights.write_bytes(b"weights-payload")

    link_dir = tmp_path / "dinov3-source"
    link_dir.symlink_to(real_dir)
    link_weights = tmp_path / "dinov3.pth"
    link_weights.symlink_to(real_weights)

    tar_path = tmp_path / "bundle.tar"
    meta = cfw.build_cache_bundle_tar([link_dir, link_weights], tar_path)
    assert meta["entries"] == ["dinov3-source", "dinov3.pth"]
    assert meta["bytes"] > 0
    with tarfile.open(tar_path, "r") as tf:
        names = set(tf.getnames())
        assert "dinov3-source/pkg/mod.py" in names
        assert "dinov3.pth" in names
        for member in tf.getmembers():
            assert not member.issym()

    with pytest.raises(FileNotFoundError, match="--cache-upload"):
        cfw.normalize_cache_uploads([tmp_path / "does-not-exist"])

    dup_dir = tmp_path / "other"
    dup_dir.mkdir()
    (dup_dir / "dinov3.pth").write_bytes(b"dup")
    with pytest.raises(ValueError, match="Duplicate --cache-upload"):
        cfw.normalize_cache_uploads([link_weights, dup_dir / "dinov3.pth"])


def test_upload_and_extract_tar_uses_no_same_owner_and_cleans_remote_tar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cfw._remote_shell_path_expr("~/.hypergan/cache") == '"$HOME"/.hypergan/cache'
    assert cfw._remote_shell_path_expr("/opt/cache") == "/opt/cache"

    local_tar = tmp_path / "hgfed-cache-test.tar"
    local_tar.write_bytes(b"tar-bytes")

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        calls.append(list(cmd))
        return 0, ""

    monkeypatch.setattr(cfw, "run_with_hard_timeout", fake_run)
    sup = cfw.ReverseTunnelSupervisor(
        colab_bin="/fake/colab",
        cfg_path=tmp_path / "w.colab.json",
        session_name="hgfed-cache",
        ssh_priv_key=tmp_path / "id",
        ssh_pub_key=tmp_path / "id.pub",
        ctl_path=tmp_path / "ctl",
        master_host="127.0.0.1",
        master_port=29600,
        remote_port=29600,
        log_fn=lambda _msg: None,
        log_file=tmp_path / "w.log",
    )
    rc, out, method = sup.upload_and_extract_tar(local_tar, "~/.hypergan/cache")
    assert rc == 0
    assert out == ""
    assert method == "scp_controlmaster"
    assert any(c[0] == "scp" and str(local_tar) in c for c in calls)
    extract_cmds = [c[-1] for c in calls if c[0] == "ssh" and "tar --no-same-owner" in c[-1]]
    assert len(extract_cmds) == 1
    assert '"$HOME"/.hypergan/cache' in extract_cmds[0]
    assert "trap cleanup_tar EXIT" in extract_cmds[0]


def test_cli_dry_run_surfaces_repeatable_cache_uploads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    (wheels_dir / "hypergan-2.3.0-py3-none-any.whl").write_bytes(b"w")
    w_file = tmp_path / "weights.pth"
    w_file.write_bytes(b"pt")
    src_dir = tmp_path / "dinov3-source"
    src_dir.mkdir()

    rc = cfw.main(
        [
            "--workers",
            "2",
            "--wheels-dir",
            str(wheels_dir),
            "--cache-upload",
            str(w_file),
            "--cache-upload",
            str(src_dir),
            "--dry-run",
        ]
    )
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["cache_uploads"] == [str(w_file), str(src_dir)]


