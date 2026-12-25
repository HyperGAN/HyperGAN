"""Local multi-process federated launcher over real loopback TCP.

Spawns genuinely isolated OS subprocesses (one Master process + K-1 Worker
processes) communicating over real loopback TCP with an ephemeral bearer token
passed strictly through ``HYPERGAN_FED_TOKEN`` (never argv or disk), mirroring
multi-machine federated training 100% on a single multi-GPU or CPU host.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import dataclasses
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from ..config import load_config
from ..run_state import atomic_json
from .config import (
    DEFAULT_LOCAL_BIND,
    DEFAULT_TOKEN_ENV,
    FederatedConfig,
    parse_island_spec,
    resolve_federated_config,
)


def _normalize_local_federated_config(federated_config: FederatedConfig | Mapping[str, Any]) -> FederatedConfig:
    if isinstance(federated_config, Mapping):
        raw = dict(federated_config)
        raw.setdefault("role", "local")
        resolved = resolve_federated_config(raw)
        if resolved is None:
            raise ValueError("federated_config must specify a valid federated configuration")
        cfg = resolved
    elif isinstance(federated_config, FederatedConfig):
        cfg = federated_config
    else:
        raise ValueError(
            f"federated_config must be a FederatedConfig or mapping, got {type(federated_config).__name__}"
        )
    if cfg.bind is None:
        cfg = dataclasses.replace(cfg, bind=DEFAULT_LOCAL_BIND)
    return cfg


def _build_island_launch_config(
    base_config: Mapping[str, Any],
    island_spec: str,
    *,
    base_profile: Any = None,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, str]]:
    """Build per-island resolved config copy, optional replicated profile, and env overrides."""
    tokens = [tok.strip() for tok in island_spec.split(",") if tok.strip()]
    is_cpu = tokens[0] == "cpu"

    cfg = copy.deepcopy(dict(base_config))
    # Strip federated block from the model config copy (each child receives its explicit role config).
    cfg.pop("federated", None)

    device_str = "cpu" if is_cpu else "cuda"
    cfg["training"]["device"] = device_str
    prior_args = cfg.get("prior", {}).get("args")
    if isinstance(prior_args, dict) and "device" in prior_args:
        prior_args["device"] = device_str

    env_overrides: dict[str, str] = {}
    if is_cpu:
        env_overrides["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env_overrides["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env_overrides["CUDA_VISIBLE_DEVICES"] = ",".join(tokens)

    if len(tokens) == 1:
        inner_profile: dict[str, Any] | None = None
    else:
        exec_dict: dict[str, Any] = {
            "name": "cpu-replicated-gloo" if is_cpu else "cuda-replicated-nccl",
            "world_size": len(tokens),
            "nodes": 1,
            "node_rank": 0,
            "ranks_per_node": len(tokens),
            "accumulation_steps": 1,
        }
        profile_dict: dict[str, Any] = {"schema_version": 1, "execution": exec_dict}
        if isinstance(base_profile, Mapping):
            base_exec = base_profile.get("execution")
            if isinstance(base_exec, Mapping):
                if "accumulation_steps" in base_exec:
                    exec_dict["accumulation_steps"] = int(base_exec["accumulation_steps"])
                if "aggregation" in base_exec:
                    exec_dict["aggregation"] = copy.deepcopy(base_exec["aggregation"])
            if "aggregation" in base_profile:
                profile_dict["aggregation"] = copy.deepcopy(base_profile["aggregation"])
            if "preflight" in base_profile:
                profile_dict["preflight"] = copy.deepcopy(base_profile["preflight"])
        inner_profile = profile_dict

    return cfg, inner_profile, env_overrides


def _read_log_tail(path: Path, max_chars: int = 4000) -> str:
    try:
        if not path.is_file():
            return ""
        text = path.read_text(encoding="utf-8", errors="replace")
        return text[-max_chars:] if len(text) > max_chars else text
    except OSError:
        return ""


def _signal_process(proc: subprocess.Popen[Any], sig: int) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(sig)
    except OSError:
        pass


def _reap_process(proc: subprocess.Popen[Any], *, terminate_timeout: float = 5.0) -> int:
    if proc.poll() is not None:
        return int(proc.returncode)
    try:
        proc.terminate()
    except OSError:
        pass
    try:
        return int(proc.wait(timeout=terminate_timeout))
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            return int(proc.wait(timeout=5.0))
        except subprocess.TimeoutExpired:
            return -9


def _loopback_uri(doc: Mapping[str, Any]) -> str:
    quic_uri = str(doc.get("quic_uri") or "")
    raw_uri = str(doc.get("uri") or "")
    if quic_uri.startswith("quic://") or raw_uri.startswith("quic://"):
        scheme = "quic"
    elif raw_uri.startswith("tls://"):
        scheme = "tls"
    else:
        scheme = "tcp"
    host = str(doc.get("host") or "127.0.0.1")
    port = int(doc["port"])
    if host in ("0.0.0.0", ""):
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"
    if ":" in host and not host.startswith("["):
        base = f"{scheme}://[{host}]:{port}"
    else:
        base = f"{scheme}://{host}:{port}"
    tls_pin = doc.get("tls_pin")
    if scheme in ("tls", "quic") and isinstance(tls_pin, str) and tls_pin.strip():
        return f"{base}?pin={tls_pin.strip().lower()}"
    return base


class LocalFederatedLauncher:
    """Supervises one Master and K-1 Worker OS subprocesses over loopback TCP."""

    def __init__(
        self,
        config_path: Any,
        run_dir: str | Path,
        steps: int | None = None,
        *,
        federated_config: FederatedConfig | Mapping[str, Any],
        devices: str | list[str] | None = None,
        device: str | None = None,
        profile: Any = None,
        service_policy: dict[str, Any] | None = None,
        checkpoint_every: int | None = None,
        max_seconds: float | None = None,
        stop_after_steps: int | None = None,
        preview_every: Any = None,
        preview_keep: int | None = None,
        preview_keep_source: str | None = None,
        preview_name: str | None = None,
        progress_every: int | None = None,
        progress_json: bool = False,
        no_server: bool = True,
        server: bool = False,
        server_port: int | None = None,
        server_host: str | None = None,
        auth: str | None = None,
        public_origin: str | None = None,
        open_browser: bool = False,
        viewer_dev: bool = False,
        allow_dependency_change: bool = False,
        mirror: Any = None,
    ) -> None:
        self.config_path = config_path
        self.run_dir = Path(run_dir).resolve()
        self.steps = steps
        self.federated_config = _normalize_local_federated_config(federated_config)
        self.devices = devices
        self.device = device
        self.profile = profile
        self.service_policy = service_policy
        self.checkpoint_every = checkpoint_every
        self.max_seconds = max_seconds
        self.stop_after_steps = stop_after_steps
        self.preview_every = preview_every
        self.preview_keep = preview_keep
        self.preview_keep_source = preview_keep_source
        self.preview_name = preview_name
        self.progress_every = progress_every
        self.progress_json = progress_json
        self.no_server = no_server
        self.server = server
        self.server_port = server_port
        self.server_host = server_host
        self.auth = auth
        self.public_origin = public_origin
        self.open_browser = open_browser
        self.viewer_dev = viewer_dev
        self.allow_dependency_change = allow_dependency_change
        self.mirror = mirror

        self.islands: tuple[str, ...] = parse_island_spec(devices, self.federated_config.islands)

    def run(self) -> dict[str, Any]:
        base_config = load_config(self.config_path)
        if self.steps is not None:
            base_config = load_config(
                {**base_config, "training": {**base_config["training"], "steps": self.steps}}
            )
        if isinstance(self.config_path, (str, Path)) and "_source_path" not in base_config:
            base_config["_source_path"] = str(Path(self.config_path).resolve())

        run_cfg = base_config.get("run", {}) if isinstance(base_config, dict) else {}
        eff_checkpoint_every = (
            self.checkpoint_every
            if self.checkpoint_every is not None
            else run_cfg.get("checkpoint_every", 1000)
        )
        eff_preview_every = (
            self.preview_every
            if self.preview_every is not None
            else run_cfg.get("preview_every", "auto")
        )

        is_resume = (self.run_dir / "manifest.json").is_file()
        launch_dir = self.run_dir / ".federated-launch"
        workers_root = self.run_dir / "federated-workers"
        launch_dir.mkdir(parents=True, exist_ok=True)
        workers_root.mkdir(parents=True, exist_ok=True)

        # Ephemeral bearer token passed ONLY via HYPERGAN_FED_TOKEN env var (never argv or disk).
        token = self.federated_config.token or secrets.token_urlsafe(32)
        sys_path = [p for p in sys.path if isinstance(p, str) and p]

        master_bind = self.federated_config.bind or DEFAULT_LOCAL_BIND
        master_fed_dict = self.federated_config.to_dict()
        master_fed_dict["role"] = "master"
        master_fed_dict["bind"] = master_bind
        master_fed_dict["master"] = None
        master_fed_dict["token"] = None
        master_fed_dict["islands"] = []

        master_cfg, master_profile, master_env_ov = _build_island_launch_config(
            base_config,
            self.islands[0],
            base_profile=self.profile,
        )
        master_spec = {
            "role": "master",
            "is_resume": is_resume,
            "config": master_cfg,
            "run_dir": str(self.run_dir),
            "steps": self.steps,
            "federated_config": master_fed_dict,
            "inner_profile": master_profile,
            "service_policy": self.service_policy,
            "checkpoint_every": eff_checkpoint_every,
            "max_seconds": self.max_seconds,
            "stop_after_steps": self.stop_after_steps,
            "preview_every": eff_preview_every,
            "preview_keep": self.preview_keep,
            "preview_keep_source": self.preview_keep_source,
            "preview_name": self.preview_name,
            "allow_dependency_change": self.allow_dependency_change,
            "sys_path": sys_path,
        }
        master_env = dict(os.environ)
        master_env.update(master_env_ov)
        master_env[DEFAULT_TOKEN_ENV] = token

        if self.mirror is not None:
            from ..mirror.protocol import (
                MIRROR_CERT_PIN_ENV,
                MIRROR_TOKEN_ENV,
                MirrorConfig,
            )

            mirror_cfg = (
                MirrorConfig(url=self.mirror)
                if isinstance(self.mirror, str)
                else self.mirror
            )
            if not isinstance(mirror_cfg, MirrorConfig):
                raise ValueError(
                    f"mirror must be a MirrorConfig, URL string, or None, got {type(self.mirror).__name__}"
                )
            mirror_cfg = mirror_cfg.validate(require_url=True, resolve_env=True)
            # Never serialize bearer token to disk or argv; keep it strictly in env.
            master_spec["mirror"] = {
                "url": mirror_cfg.url,
                "checkpoints": mirror_cfg.checkpoints,
                "token_file": mirror_cfg.token_file,
                "ca_cert": mirror_cfg.ca_cert,
                "cert_pin": mirror_cfg.cert_pin,
                "drain_timeout": mirror_cfg.drain_timeout,
            }
            if mirror_cfg.token:
                master_env[MIRROR_TOKEN_ENV] = mirror_cfg.token
            if mirror_cfg.cert_pin:
                master_env[MIRROR_CERT_PIN_ENV] = mirror_cfg.cert_pin

        master_spec_path = launch_dir / "master.json"
        atomic_json(master_spec_path, master_spec)

        master_log_path = self.run_dir / "federated-master.log"
        open_logs: list[Any] = []
        master_proc: subprocess.Popen[Any] | None = None
        worker_procs: list[tuple[int, subprocess.Popen[Any], Path, Path]] = []

        received_signal: int | None = None
        previous_handlers: dict[int, Any] = {}
        is_main = threading.current_thread() is threading.main_thread()

        def _on_signal(signum: int, _frame: Any) -> None:
            nonlocal received_signal
            if received_signal is None:
                received_signal = signum

        if is_main:
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.signal(sig, _on_signal)

        master_uri: str | None = None
        worker_failure: tuple[int, int, Path] | None = None
        try:
            master_log_fh = master_log_path.open("w", encoding="utf-8")
            open_logs.append(master_log_fh)
            master_proc = subprocess.Popen(
                [sys.executable, "-m", "hypergan.federated.local", "--_subproc", str(master_spec_path)],
                env=master_env,
                stdout=master_log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            # Poll until Master writes <run_dir>/federated.json with its PID and bound TCP port.
            fed_json_path = self.run_dir / "federated.json"
            startup_deadline = time.monotonic() + max(30.0, float(self.federated_config.connect_timeout) * 2.0)
            master_finished_early = False

            while True:
                if received_signal is not None:
                    _signal_process(master_proc, received_signal)
                    break
                if master_proc.poll() is not None:
                    master_finished_early = True
                    break
                if fed_json_path.is_file():
                    try:
                        doc = json.loads(fed_json_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        doc = None
                    if (
                        isinstance(doc, dict)
                        and doc.get("pid") == master_proc.pid
                        and type(doc.get("port")) is int
                        and doc["port"] > 0
                    ):
                        if doc.get("phase") == "stopped":
                            master_finished_early = True
                        else:
                            master_uri = _loopback_uri(doc)
                        break
                if time.monotonic() >= startup_deadline:
                    log_tail = _read_log_tail(master_log_path)
                    raise TimeoutError(
                        f"Federated master (pid={master_proc.pid}) did not publish federated.json "
                        f"within startup timeout.\nMaster log:\n{log_tail}"
                    )
                time.sleep(0.02)

            if not master_finished_early and received_signal is None and master_uri is not None:
                for worker_idx, island_spec in enumerate(self.islands[1:], start=1):
                    worker_dir = workers_root / f"worker-{worker_idx}"
                    worker_dir.mkdir(parents=True, exist_ok=True)
                    worker_cfg, worker_profile, worker_env_ov = _build_island_launch_config(
                        base_config,
                        island_spec,
                        base_profile=self.profile,
                    )
                    worker_fed_dict = self.federated_config.to_dict()
                    worker_fed_dict["role"] = "worker"
                    worker_fed_dict["bind"] = None
                    worker_fed_dict["master"] = master_uri
                    worker_fed_dict["token"] = None
                    worker_fed_dict["islands"] = []
                    worker_fed_dict["node_id"] = None
                    worker_fed_dict["tls"] = (
                        "auto" if worker_fed_dict.get("transport", "tcp") in ("quic", "dual") else "off"
                    )
                    worker_fed_dict["tls_cert"] = None
                    worker_fed_dict["tls_key"] = None
                    worker_fed_dict["tls_pin"] = None
                    if not worker_fed_dict.get("label"):
                        worker_fed_dict["label"] = f"local-worker-{worker_idx}"

                    worker_spec = {
                        "role": "worker",
                        "config": worker_cfg,
                        "run_dir": str(worker_dir),
                        "steps": self.steps,
                        "federated_config": worker_fed_dict,
                        "inner_profile": worker_profile,
                        "service_policy": self.service_policy,
                        "max_seconds": self.max_seconds,
                        "stop_after_steps": None,
                        "sys_path": sys_path,
                    }
                    worker_spec_path = launch_dir / f"worker-{worker_idx}.json"
                    atomic_json(worker_spec_path, worker_spec)

                    worker_env = dict(os.environ)
                    worker_env.update(worker_env_ov)
                    worker_env[DEFAULT_TOKEN_ENV] = token
                    # Workers never mirror canonical run state and never receive mirror secrets.
                    for _mirror_env_key in ("HYPERGAN_MIRROR_URL", "HYPERGAN_MIRROR_TOKEN", "HYPERGAN_MIRROR_CERT_PIN"):
                        worker_env.pop(_mirror_env_key, None)

                    worker_log_path = worker_dir / "worker.log"
                    worker_log_fh = worker_log_path.open("w", encoding="utf-8")
                    open_logs.append(worker_log_fh)
                    w_proc = subprocess.Popen(
                        [sys.executable, "-m", "hypergan.federated.local", "--_subproc", str(worker_spec_path)],
                        env=worker_env,
                        stdout=worker_log_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    worker_procs.append((worker_idx, w_proc, worker_dir, worker_log_path))

            # Supervise Master (and watch Workers for fail_on_worker_error) until Master exits.
            forwarded_signal = False
            while master_proc.poll() is None:
                if received_signal is not None and not forwarded_signal:
                    _signal_process(master_proc, received_signal)
                    forwarded_signal = True
                if self.federated_config.fail_on_worker_error and not forwarded_signal:
                    for worker_idx, w_proc, _w_dir, w_log in worker_procs:
                        rc = w_proc.poll()
                        if rc is not None and rc != 0:
                            worker_failure = (worker_idx, int(rc), w_log)
                            _signal_process(master_proc, signal.SIGTERM)
                            forwarded_signal = True
                            break
                time.sleep(0.05)

            master_rc = int(master_proc.returncode)

            # Give workers a bounded grace window to observe cooldown/stopped and exit cleanly.
            worker_reap_deadline = time.monotonic() + min(5.0, max(2.0, float(self.federated_config.sync_timeout)))
            for _worker_idx, w_proc, _w_dir, _w_log in worker_procs:
                while w_proc.poll() is None and time.monotonic() < worker_reap_deadline:
                    if received_signal is not None:
                        break
                    time.sleep(0.05)
                if w_proc.poll() is None:
                    _reap_process(w_proc, terminate_timeout=5.0)
        finally:
            if is_main:
                for sig, prev in previous_handlers.items():
                    signal.signal(sig, prev)
            if master_proc is not None and master_proc.poll() is None:
                _reap_process(master_proc, terminate_timeout=5.0)
            for _worker_idx, w_proc, _w_dir, _w_log in worker_procs:
                if w_proc.poll() is None:
                    _reap_process(w_proc, terminate_timeout=5.0)
            for fh in open_logs:
                try:
                    fh.close()
                except OSError:
                    pass

        worker_rcs: list[int] = [int(w_proc.returncode) for _, w_proc, _, _ in worker_procs]
        worker_receipts: list[dict[str, Any]] = []
        for worker_idx, _w_proc, worker_dir, _w_log in worker_procs:
            receipt_path = worker_dir / "worker_receipt.json"
            if receipt_path.is_file():
                try:
                    worker_receipts.append(json.loads(receipt_path.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    worker_receipts.append({"worker_id": worker_idx, "error": "unreadable_receipt"})

        if worker_failure is not None:
            w_idx, w_rc, w_log = worker_failure
            raise RuntimeError(
                f"Federated worker {w_idx} exited with code {w_rc} (fail_on_worker_error=True).\n"
                f"Worker log:\n{_read_log_tail(w_log)}"
            )

        if master_rc != 0 and received_signal is None:
            raise RuntimeError(
                f"Federated master exited with non-zero code {master_rc}.\n"
                f"Master log:\n{_read_log_tail(master_log_path)}"
            )

        if self.federated_config.fail_on_worker_error and received_signal is None:
            for (w_idx, _w_proc, _w_dir, w_log), rc in zip(worker_procs, worker_rcs):
                if rc != 0:
                    raise RuntimeError(
                        f"Federated worker {w_idx} exited with non-zero code {rc} (fail_on_worker_error=True).\n"
                        f"Worker log:\n{_read_log_tail(w_log)}"
                    )

        manifest_path = self.run_dir / "manifest.json"
        if manifest_path.is_file():
            result: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            result = {"status": "stopped" if received_signal is not None else "complete", "run_dir": str(self.run_dir)}

        result["local_federated"] = {
            "islands": list(self.islands),
            "master_pid": int(master_proc.pid),
            "worker_pids": [int(w_proc.pid) for _, w_proc, _, _ in worker_procs],
            "master_returncode": int(master_rc),
            "worker_returncodes": worker_rcs,
            "worker_receipts": worker_receipts,
            "uri": master_uri,
            "signal": signal.Signals(received_signal).name if received_signal is not None else None,
        }
        return result


def run_federated_local(
    config_path: Any,
    run_dir: str | Path,
    steps: int | None = None,
    *,
    federated_config: FederatedConfig | Mapping[str, Any],
    devices: str | list[str] | None = None,
    device: str | None = None,
    profile: Any = None,
    service_policy: dict[str, Any] | None = None,
    checkpoint_every: int | None = None,
    max_seconds: float | None = None,
    stop_after_steps: int | None = None,
    preview_every: Any = None,
    preview_keep: int | None = None,
    preview_keep_source: str | None = None,
    preview_name: str | None = None,
    progress_every: int | None = None,
    progress_json: bool = False,
    no_server: bool = True,
    server: bool = False,
    server_port: int | None = None,
    server_host: str | None = None,
    auth: str | None = None,
    public_origin: str | None = None,
    open_browser: bool = False,
    viewer_dev: bool = False,
    allow_dependency_change: bool = False,
    mirror: Any = None,
) -> dict[str, Any]:
    """Launch a local multi-process federated run over real loopback TCP."""
    launcher = LocalFederatedLauncher(
        config_path,
        run_dir,
        steps,
        federated_config=federated_config,
        devices=devices,
        device=device,
        profile=profile,
        service_policy=service_policy,
        checkpoint_every=checkpoint_every,
        max_seconds=max_seconds,
        stop_after_steps=stop_after_steps,
        preview_every=preview_every,
        preview_keep=preview_keep,
        preview_keep_source=preview_keep_source,
        preview_name=preview_name,
        progress_every=progress_every,
        progress_json=progress_json,
        no_server=no_server,
        server=server,
        server_port=server_port,
        server_host=server_host,
        auth=auth,
        public_origin=public_origin,
        open_browser=open_browser,
        viewer_dev=viewer_dev,
        allow_dependency_change=allow_dependency_change,
        mirror=mirror,
    )
    return launcher.run()


def _run_subproc(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    for entry in spec.get("sys_path") or ():
        if isinstance(entry, str) and entry and entry not in sys.path:
            sys.path.append(entry)

    role = spec["role"]
    fed_cfg = resolve_federated_config(spec["federated_config"])
    if fed_cfg is None:
        raise ValueError("Subprocess federated spec produced empty federated_config")

    if role == "master":
        from .master import resume_federated_master, run_federated_master

        mirror_kw: dict[str, Any] = {}
        raw_mirror = spec.get("mirror")
        if isinstance(raw_mirror, dict):
            from ..mirror.protocol import DEFAULT_DRAIN_TIMEOUT, MirrorConfig

            mirror_kw["mirror"] = MirrorConfig(
                url=raw_mirror.get("url"),
                checkpoints=raw_mirror.get("checkpoints", "latest"),
                token_file=raw_mirror.get("token_file"),
                ca_cert=raw_mirror.get("ca_cert"),
                cert_pin=raw_mirror.get("cert_pin"),
                drain_timeout=raw_mirror.get("drain_timeout", DEFAULT_DRAIN_TIMEOUT),
            ).validate(require_url=True, resolve_env=True)

        if spec.get("is_resume"):
            resume_federated_master(
                spec["run_dir"],
                config_path=spec["config"],
                federated_config=fed_cfg,
                inner_profile=spec.get("inner_profile"),
                service_policy=spec.get("service_policy"),
                checkpoint_every=spec.get("checkpoint_every"),
                max_seconds=spec.get("max_seconds"),
                stop_after_steps=spec.get("stop_after_steps"),
                preview_every=spec.get("preview_every"),
                preview_keep=spec.get("preview_keep"),
                preview_keep_source=spec.get("preview_keep_source"),
                preview_name=spec.get("preview_name"),
                steps=spec.get("steps"),
                allow_dependency_change=bool(spec.get("allow_dependency_change", False)),
                **mirror_kw,
            )
        else:
            run_federated_master(
                spec["config"],
                spec["run_dir"],
                steps=spec.get("steps"),
                federated_config=fed_cfg,
                inner_profile=spec.get("inner_profile"),
                service_policy=spec.get("service_policy"),
                checkpoint_every=spec.get("checkpoint_every", 1000),
                max_seconds=spec.get("max_seconds"),
                stop_after_steps=spec.get("stop_after_steps"),
                preview_every=spec.get("preview_every", "auto"),
                preview_keep=spec.get("preview_keep"),
                preview_keep_source=spec.get("preview_keep_source"),
                preview_name=spec.get("preview_name"),
                **mirror_kw,
            )
        return 0

    if role == "worker":
        from .worker import run_federated_worker

        run_federated_worker(
            spec["config"],
            spec["run_dir"],
            steps=spec.get("steps"),
            federated_config=fed_cfg,
            inner_profile=spec.get("inner_profile"),
            service_policy=spec.get("service_policy"),
            max_seconds=spec.get("max_seconds"),
            stop_after_steps=spec.get("stop_after_steps"),
        )
        return 0

    raise ValueError(f"Unsupported federated subprocess role: {role!r}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_subproc":
        raise SystemExit(_run_subproc(sys.argv[2]))
    raise SystemExit("Usage: python -m hypergan.federated.local --_subproc <spec.json>")


__all__ = [
    "LocalFederatedLauncher",
    "run_federated_local",
]
