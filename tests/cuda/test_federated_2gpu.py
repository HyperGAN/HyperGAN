"""2-GPU CUDA integration tests for hierarchical asynchronous federated training.

Exercises real separate OS processes (``CUDA_VISIBLE_DEVICES=0`` Master,
``CUDA_VISIBLE_DEVICES=1`` Worker) communicating over real loopback TCP via
``hypergan train --federated local`` / ``LocalFederatedLauncher`` and
``hypergan resume --federated master`` + ``hypergan train --federated worker``.

Uses ``defaults = "particlegan:unified_v18"`` with a frozen discriminator trunk
(``requires_grad=False`` parameters + frozen buffers), a learned particle prior,
and synthetic 32x32 RGB image data (small batch, bounded steps, <2 GiB VRAM per GPU).

Covers:
1. ``test_federated_2gpu_delta_sgd_unified_v18_frozen_skip``:
   - Master (GPU 0) + Worker (GPU 1), warmup=4, sync_every=4, stagger=1, cooldown=2,
     steps=18, merge_rule="delta_sgd", sync_optimizer_state="merge".
   - Verifies exit 0, distinct OS PIDs, distinct physical GPU contexts (UUIDs &
     CUDA_VISIBLE_DEVICES masking), ``federated.json`` + ``worker_receipt.json`` +
     ``manifest.json`` (status="complete"), ``excluded_frozen_bytes > 0``,
     ``frozen_bytes_transmitted == 0`` (and wire traffic strictly smaller than
     the frozen trunk), ``syncs >= 2``, finite losses, valid exported EMA
     inference bundle (``model.pt``), and zero leftover child processes.
2. ``test_federated_2gpu_weight_average_and_bf16_wire_deltas``:
   - Verifies ``weight_average`` (including strict prior touched-row participation
     on CUDA ``particlegan:unified_v18`` state) AND ``delayed_nesterov`` with
     ``wire_dtype="bfloat16"`` both complete cleanly with finite losses,
     ``syncs >= 1``, ``0`` frozen bytes sent, and zero leftover child processes.
3. ``test_federated_2gpu_master_checkpoint_resume``:
   - Runs Master (GPU 0) + Worker (GPU 1) with ``--stop-after-steps`` / checkpoint,
     then resumes Master on GPU 0 (``hypergan resume --federated master``) +
     Worker on GPU 1 (``hypergan train --federated worker``), verifying warmup
     is skipped, ``master_version`` advances continuously, outer velocity restores,
     and losses remain finite with zero leftover child processes.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.multi_gpu

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
_THIS_MOD = "tests.cuda.test_federated_2gpu"

_PROBE_DIR_ENV = "HYPERGAN_TEST_FED_PROBE_DIR"
_WAIT_RUN_DIR_ENV = "HYPERGAN_TEST_FED_WAIT_RUN_DIR"
_MASTER_DELAY_ENV = "HYPERGAN_TEST_FED_MASTER_DELAY_S"
_WAIT_CALL_ENV = "HYPERGAN_TEST_FED_WAIT_CALL"


# ---------------------------------------------------------------------------
# Opaque Capability Detection & Fixtures
# ---------------------------------------------------------------------------


def is_2gpu_cuda_available() -> bool:
    """Opaque capability detection for at least 2 visible CUDA GPUs."""
    try:
        if not torch.cuda.is_available():
            return False
        if torch.cuda.device_count() < 2:
            return False
        return True
    except Exception:
        return False


@pytest.fixture(autouse=True)
def require_2gpu_cuda():
    """Autouse fixture that skips cleanly when fewer than 2 CUDA GPUs are visible."""
    if not is_2gpu_cuda_available():
        pytest.skip("Test suite requires at least 2 visible CUDA GPUs")


# ---------------------------------------------------------------------------
# Test-Only Probe & Synthetic 32x32 particlegan:unified_v18 Modules
# ---------------------------------------------------------------------------


def _write_probe_file(prefix: str, payload: dict[str, Any]) -> None:
    probe_dir = os.environ.get(_PROBE_DIR_ENV)
    if not probe_dir:
        return
    path = Path(probe_dir) / f"{prefix}_{os.getpid()}.json"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _gpu_uuid_str(device_index: int) -> str:
    props = torch.cuda.get_device_properties(device_index)
    uuid_val = getattr(props, "uuid", None)
    if uuid_val is not None:
        return str(uuid_val)
    return f"{props.name}:{getattr(props, 'pci_bus_id', device_index)}"


class Synthetic32x32Generator(nn.Module):
    """Lightweight 32x32 RGB generator (<200 KB trainable params, fast on CUDA)."""

    def __init__(self, z_dim: int = 16) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.stem = nn.Sequential(
            nn.Linear(self.z_dim, 32 * 4 * 4),
            nn.SiLU(),
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(32, 24, kernel_size=4, stride=2, padding=1),  # 4 -> 8
            nn.SiLU(),
            nn.ConvTranspose2d(24, 16, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.SiLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),   # 16 -> 32
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x).reshape(x.shape[0], 32, 4, 4)
        return self.up(h)


class Synthetic32x32FrozenDiscriminator(nn.Module):
    """32x32 RGB critic with a multi-MB frozen trunk + frozen buffers and small trainable head.

    The frozen trunk has ``requires_grad=False`` parameters (>10 MB float32, plus EMA
    critic copy) and frozen buffers (``frozen_mean``, ``frozen_scale``) so federated
    state extraction must exclude all frozen tensors (0 frozen bytes ever sent).
    Uses fwAD / double-backward-safe ops (Conv2d, SiLU, spatial mean, Linear, Tanh, LeakyReLU).
    """

    def __init__(self, frozen_channels: int = 64, frozen_hidden: int = 1536) -> None:
        super().__init__()
        self.frozen_trunk = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),                 # 32 -> 16
            nn.SiLU(),
            nn.Conv2d(32, frozen_channels, kernel_size=4, stride=2, padding=1),   # 16 -> 8
            nn.SiLU(),
            nn.Conv2d(frozen_channels, frozen_channels, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            nn.SiLU(),
        )
        self.frozen_proj = nn.Sequential(
            nn.Linear(frozen_channels, frozen_hidden),
            nn.Tanh(),
            nn.Linear(frozen_hidden, frozen_hidden),
            nn.Tanh(),
        )
        # Frozen buffers inside the frozen subtrees (hashed at handshake, never transmitted).
        self.frozen_proj.register_buffer("frozen_mean", torch.zeros(1, frozen_hidden))
        self.frozen_proj.register_buffer("frozen_scale", torch.ones(1, frozen_hidden))

        for sub in (self.frozen_trunk, self.frozen_proj):
            for p in sub.parameters():
                p.requires_grad_(False)
            sub.eval()

        self.head = nn.Sequential(
            nn.Linear(frozen_hidden, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 1),
        )
        self._probed = False

    def train(self, mode: bool = True) -> "Synthetic32x32FrozenDiscriminator":
        super().train(mode)
        self.frozen_trunk.eval()
        self.frozen_proj.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._probed and x.is_cuda:
            self._probed = True
            cur_dev = torch.cuda.current_device()
            _write_probe_file(
                "cuda",
                {
                    "pid": os.getpid(),
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                    "device_count": int(torch.cuda.device_count()),
                    "current_device": int(cur_dev),
                    "device_name": torch.cuda.get_device_name(cur_dev),
                    "device_uuid": _gpu_uuid_str(cur_dev),
                    "param_device": str(next(self.head.parameters()).device),
                    "vram_allocated_mb": round(torch.cuda.memory_allocated(cur_dev) / (1024 ** 2), 3),
                },
            )
        feat = self.frozen_trunk(x).mean(dim=(-2, -1))
        proj = (self.frozen_proj(feat) - self.frozen_proj.frozen_mean) * self.frozen_proj.frozen_scale
        return self.head(proj)


class Synthetic32x32ImageData:
    """Stateless, deterministic synthetic 32x32 RGB image batch generator."""

    resume_stateless = True

    def __init__(self, image_size: int = 32, channels: int = 3) -> None:
        self.image_size = int(image_size)
        self.channels = int(channels)
        self._calls = 0
        self._waited_for_worker = False
        _write_probe_file(
            "boot",
            {
                "pid": os.getpid(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            },
        )

    @staticmethod
    def _master_published_federated_json(wait_run_dir: str | None) -> bool:
        if not wait_run_dir:
            return False
        fed_path = Path(wait_run_dir) / "federated.json"
        if not fed_path.is_file():
            return False
        try:
            doc = json.loads(fed_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return isinstance(doc, dict) and doc.get("pid") == os.getpid()

    def _maybe_pace_master(self) -> None:
        # Optional test-only pacing for Master (CUDA_VISIBLE_DEVICES == "0") so fast synthetic
        # 18-step GPU tests never outrun Worker's Python+CUDA startup on a shared busy host.
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            return
        probe_dir = os.environ.get(_PROBE_DIR_ENV)
        wait_run_dir = os.environ.get(_WAIT_RUN_DIR_ENV)
        if not self._master_published_federated_json(wait_run_dir):
            return
        wait_call = int(os.environ.get(_WAIT_CALL_ENV, "3"))
        if not self._waited_for_worker and probe_dir and self._calls >= wait_call:
            self._waited_for_worker = True
            deadline = time.monotonic() + 25.0
            my_pid = os.getpid()
            while time.monotonic() < deadline:
                for p in Path(probe_dir).glob("boot_*.json"):
                    try:
                        doc = json.loads(p.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    if doc.get("pid") != my_pid and doc.get("cuda_visible_devices") == "1":
                        # Brief settle so worker's TCP REGISTER completes before warmup closes.
                        time.sleep(0.35)
                        return
                time.sleep(0.05)

        delay_raw = os.environ.get(_MASTER_DELAY_ENV)
        if delay_raw:
            delay = float(delay_raw)
            if delay > 0.0:
                time.sleep(delay)

    def __call__(self, batch_size: int, *, generator: torch.Generator) -> dict[str, torch.Tensor]:
        self._calls += 1
        self._maybe_pace_master()
        real = torch.randn(
            batch_size,
            self.channels,
            self.image_size,
            self.image_size,
            generator=generator,
            dtype=torch.float32,
        ).clamp(-1.0, 1.0)
        return {"real": real}


# ---------------------------------------------------------------------------
# Helpers for TOML Config, Subprocess Environment, Verification & Cleanup
# ---------------------------------------------------------------------------


def _default_particlegan_preset() -> str:
    try:
        from hypergan.particlegan_integration import particlegan_recipe_fields

        particlegan_recipe_fields("unified_v18")
        return "particlegan:unified_v18"
    except Exception:
        return "particlegan:unified_v17"


_DEFAULT_PARTICLEGAN_PRESET = _default_particlegan_preset()


def _write_synthetic_v18_toml(
    path: Path,
    *,
    steps: int = 18,
    batch_size: int = 16,
    num_particles: int = 512,
    seed: int = 17,
    export_bundle: str = "on_checkpoint",
) -> Path:
    toml_text = (
        'format = "hypergan-model/1"\n'
        'name = "federated-2gpu-synthetic-v18"\n'
        f'defaults = "{_DEFAULT_PARTICLEGAN_PRESET}"\n\n'
        "[data]\n"
        f'factory = "{_THIS_MOD}:Synthetic32x32ImageData"\n'
        "args = { image_size = 32, channels = 3 }\n\n"
        "[prior]\n"
        'kind = "particles"\n'
        "z_dim = 16\n"
        f"num_particles = {num_particles}\n"
        f"initialization_seed = {seed + 2}\n\n"
        "[networks.generator]\n"
        'role = "generator"\n'
        f'module = "{_THIS_MOD}:Synthetic32x32Generator"\n'
        'inputs = { x = "latent" }\n'
        "args = { z_dim = 16 }\n\n"
        "[networks.discriminator]\n"
        'role = "critic"\n'
        f'module = "{_THIS_MOD}:Synthetic32x32FrozenDiscriminator"\n'
        'inputs = { x = "candidate" }\n'
        "args = { frozen_channels = 64, frozen_hidden = 1536 }\n\n"
        "[[losses]]\n"
        'type = "adversarial"\n'
        'critic = "discriminator"\n'
        "weight = 1.0\n"
        "penalty = 1.0\n\n"
        "[[losses]]\n"
        'type = "prior"\n'
        "weight = 1.0\n\n"
        "[train]\n"
        f"steps = {steps}\n"
        f"batch_size = {batch_size}\n"
        f"seed = {seed}\n"
        'device = "cuda"\n'
        'precision = "float32"\n'
        "ema = 0.995\n"
        "lr_floor = 1.0\n\n"
        "[sampling]\n"
        "count = 4\n"
        "seed = 99\n\n"
        "[metrics]\n"
        'preset = "standard"\n'
        "every_steps = 1\n\n"
        "[checkpoints]\n"
        "keep_last = 2\n"
        f'export_bundle = "{export_bundle}"\n'
    )
    path.write_text(toml_text, encoding="utf-8")
    return path


def _make_cli_env(
    *,
    probe_dir: Path,
    wait_run_dir: Path | None = None,
    master_delay_s: float = 0.20,
    wait_call: int = 3,
    fed_token: str | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    for needed in (str(_SRC_DIR), str(_REPO_ROOT)):
        if needed not in parts:
            parts.insert(0, needed)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    # Remove any ambient single-GPU restriction so --devices 0,1 / 0 / 1 maps real GPUs 0 & 1.
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env[_PROBE_DIR_ENV] = str(probe_dir)
    if wait_run_dir is not None:
        env[_WAIT_RUN_DIR_ENV] = str(wait_run_dir)
        env[_MASTER_DELAY_ENV] = str(master_delay_s)
        env[_WAIT_CALL_ENV] = str(wait_call)
    else:
        env.pop(_WAIT_RUN_DIR_ENV, None)
        env.pop(_MASTER_DELAY_ENV, None)
        env.pop(_WAIT_CALL_ENV, None)
    if fed_token is not None:
        env["HYPERGAN_FED_TOKEN"] = fed_token
    else:
        env.pop("HYPERGAN_FED_TOKEN", None)
    return env


def _assert_pid_exited(pid: int) -> None:
    """Assert no orphan child process with ``pid`` remains alive."""
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            return
        time.sleep(0.05)
    raise AssertionError(f"Orphan federated subprocess pid={pid} is still alive after run exit")


def _assert_all_losses_finite(run_dir: Path) -> dict[str, float]:
    events_path = run_dir / "events.jsonl"
    assert events_path.is_file(), f"Missing events.jsonl in {run_dir}"
    loss_keys = ("loss/d_total", "loss/g_total", "loss/prior_regularizer")
    last_losses: dict[str, float] = {}
    update_count = 0
    for line in events_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        metrics = rec.get("metrics")
        if not isinstance(metrics, dict):
            continue
        for key in loss_keys:
            if key in metrics and metrics[key] is not None:
                val = float(metrics[key])
                assert math.isfinite(val), f"Non-finite {key}={val!r} at step {rec.get('step')}"
                last_losses[key] = val
                update_count += 1
    assert update_count > 0, f"No loss metrics recorded in {events_path}"
    assert "loss/d_total" in last_losses and "loss/g_total" in last_losses
    return last_losses


def _load_cuda_probes(probe_dir: Path) -> dict[int, dict[str, Any]]:
    probes: dict[int, dict[str, Any]] = {}
    for path in sorted(probe_dir.glob("cuda_*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        probes[int(doc["pid"])] = doc
    return probes


def _assert_distinct_2gpu_contexts(
    probes: dict[int, dict[str, Any]],
    master_pid: int,
    worker_pid: int,
) -> None:
    assert master_pid in probes, f"Master pid={master_pid} did not record CUDA probe (found {list(probes)})"
    assert worker_pid in probes, f"Worker pid={worker_pid} did not record CUDA probe (found {list(probes)})"
    m_probe = probes[master_pid]
    w_probe = probes[worker_pid]

    # Each OS process must be masked to a single distinct physical GPU.
    assert m_probe["cuda_visible_devices"] == "0"
    assert w_probe["cuda_visible_devices"] == "1"
    assert m_probe["device_count"] == 1
    assert w_probe["device_count"] == 1
    assert m_probe["current_device"] == 0
    assert w_probe["current_device"] == 0
    assert m_probe["param_device"] == "cuda:0"
    assert w_probe["param_device"] == "cuda:0"
    assert m_probe["device_uuid"] != w_probe["device_uuid"], (
        f"Master and Worker mapped to the same physical GPU UUID: {m_probe['device_uuid']}"
    )
    # Respectful VRAM footprint (< 2 GiB allocated per process).
    assert m_probe["vram_allocated_mb"] < 2048.0
    assert w_probe["vram_allocated_mb"] < 2048.0


def _assert_zero_frozen_wire_traffic(
    fed_doc: dict[str, Any],
    manifest_fed: dict[str, Any],
    worker_receipt: dict[str, Any],
) -> None:
    excluded = int(fed_doc["excluded_frozen_bytes"])
    # Frozen trunk alone has 1536*1536*4 (~9.4 MB) + convs + buffers + EMA copy (~18+ MB total).
    assert excluded > 8_000_000, f"Expected multi-MB frozen discriminator trunk, got {excluded}"
    assert int(manifest_fed["excluded_frozen_bytes"]) == excluded
    assert int(worker_receipt["excluded_frozen_bytes"]) == excluded
    assert fed_doc["frozen_sha256"] == manifest_fed["frozen_sha256"] == worker_receipt["frozen_sha256"]
    assert int(fed_doc.get("frozen_bytes_transmitted", 0)) == 0
    assert int(manifest_fed.get("frozen_bytes_transmitted", 0)) == 0
    assert int(worker_receipt.get("frozen_bytes_sent", worker_receipt.get("frozen_bytes_transmitted", 0))) == 0

    # Physical proof on the real TCP wire: total bytes sent/received across all syncs must be
    # strictly smaller than a single copy of the excluded frozen trunk.
    bytes_sent = int(worker_receipt["bytes_sent"])
    bytes_received = int(worker_receipt["bytes_received"])
    bytes_in = int(manifest_fed["bytes_in"])
    bytes_out = int(manifest_fed["bytes_out"])
    assert bytes_sent > 0 and bytes_received > 0
    assert bytes_in > 0 and bytes_out > 0
    assert bytes_sent < excluded, f"Worker wire upload ({bytes_sent}) >= excluded frozen bytes ({excluded})"
    assert bytes_received < excluded, f"Worker wire download ({bytes_received}) >= excluded frozen bytes ({excluded})"
    assert bytes_in < excluded, f"Master bytes_in ({bytes_in}) >= excluded frozen bytes ({excluded})"
    assert bytes_out < excluded, f"Master bytes_out ({bytes_out}) >= excluded frozen bytes ({excluded})"


def _wait_for_federated_json(
    run_dir: Path,
    master_proc: subprocess.Popen[Any],
    master_log: Path,
    *,
    expected_pid: int | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    fed_json = run_dir / "federated.json"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if master_proc.poll() is not None:
            raise AssertionError(
                f"Master exited early (rc={master_proc.returncode}).\nLog:\n"
                f"{master_log.read_text(encoding='utf-8', errors='replace')}"
            )
        if fed_json.is_file():
            try:
                doc = json.loads(fed_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                doc = None
            if (
                isinstance(doc, dict)
                and type(doc.get("port")) is int
                and doc["port"] > 0
                and (expected_pid is None or doc.get("pid") == expected_pid)
            ):
                return doc
        time.sleep(0.05)
    raise TimeoutError(
        f"Timed out waiting for {fed_json}.\nMaster log:\n"
        f"{master_log.read_text(encoding='utf-8', errors='replace')}"
    )


def _cleanup_procs(*procs: subprocess.Popen[Any]) -> None:
    for proc in procs:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass


def _run_local_cli(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.Popen(
        cmd,
        cwd=str(_REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _cleanup_procs(proc)
        raise AssertionError(f"CLI command timed out after {timeout}s: {' '.join(cmd)}") from None
    return subprocess.CompletedProcess(cmd, int(proc.returncode), stdout, stderr)


# ---------------------------------------------------------------------------
# Test 1: 2-GPU delta_sgd + particlegan:unified_v18 + Frozen Trunk Skip
# ---------------------------------------------------------------------------


def test_federated_2gpu_delta_sgd_unified_v18_frozen_skip(tmp_path: Path) -> None:
    """Real 2-GPU local federated run via CLI (GPU 0 Master, GPU 1 Worker) with delta_sgd."""
    model_toml = _write_synthetic_v18_toml(tmp_path / "model.toml", steps=18, batch_size=16, seed=17)
    run_dir = tmp_path / "run-delta-sgd"
    probe_dir = tmp_path / "probes-delta-sgd"
    probe_dir.mkdir(parents=True)

    env = _make_cli_env(probe_dir=probe_dir, wait_run_dir=run_dir, master_delay_s=0.22, wait_call=3)
    cmd = [
        sys.executable,
        "-m",
        "hypergan",
        "train",
        str(model_toml),
        "--run-dir",
        str(run_dir),
        "--devices",
        "0,1",
        "--steps",
        "18",
        "--checkpoint-every",
        "18",
        "--progress-every",
        "6",
        "--no-server",
        "--no-previews",
        "--federated",
        "local",
        "--fed-warmup",
        "4",
        "--fed-sync-every",
        "4",
        "--fed-stagger",
        "1",
        "--fed-cooldown",
        "2",
        "--fed-stop-on",
        "effective_steps",
        "--fed-merge",
        "delta_sgd",
        "--fed-outer-lr",
        "0.5",
        "--fed-opt-sync",
        "merge",
        "--fed-fail-on-worker-error",
    ]
    res = _run_local_cli(cmd, env=env, timeout=120.0)
    assert res.returncode == 0, f"CLI failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    fed_json_path = run_dir / "federated.json"
    manifest_path = run_dir / "manifest.json"
    receipt_path = run_dir / "federated-workers" / "worker-1" / "worker_receipt.json"
    assert fed_json_path.is_file()
    assert manifest_path.is_file()
    assert receipt_path.is_file()

    fed_doc = json.loads(fed_json_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    worker_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    assert manifest["status"] == "complete"
    manifest_fed = manifest["federated"]
    assert manifest_fed["role"] == "master"
    assert manifest_fed["merge_rule"] == "delta_sgd"
    assert manifest_fed["phase"] == "stopped"
    assert manifest_fed["syncs"] >= 2, f"Expected >= 2 worker syncs, got {manifest_fed}"
    assert worker_receipt["sync_count"] >= 2
    assert manifest_fed["master_version"] >= 2
    assert manifest_fed["merged_worker_steps"] >= 8
    assert manifest_fed["effective_steps"] >= 18
    assert manifest_fed["rejected"] == 0

    # Distinct OS PIDs (Master, Worker, and pytest runner) and zero leftover child processes.
    master_pid = int(fed_doc["pid"])
    worker_pid = int(worker_receipt["pid"])
    assert len({os.getpid(), master_pid, worker_pid}) == 3
    _assert_pid_exited(master_pid)
    _assert_pid_exited(worker_pid)

    # Distinct physical GPU contexts (GPU 0 vs GPU 1 masked to separate processes).
    probes = _load_cuda_probes(probe_dir)
    _assert_distinct_2gpu_contexts(probes, master_pid, worker_pid)

    # Zero frozen weights ever sent over TCP.
    _assert_zero_frozen_wire_traffic(fed_doc, manifest_fed, worker_receipt)

    # All recorded losses are finite.
    _assert_all_losses_finite(run_dir)

    # Valid exported EMA inference bundle (model.pt) loads and samples finite 32x32 RGB images.
    bundle_candidates = [Path(manifest["bundle_path"])]
    if "exported_bundle_path" in manifest:
        bundle_candidates.append(Path(manifest["exported_bundle_path"]))
    for bundle_path in bundle_candidates:
        assert bundle_path.is_file(), f"Missing exported EMA bundle: {bundle_path}"
        assert bundle_path.name == "model.pt"

    import hypergan as hg

    state, _cfg, _graph, _prior, sha = hg.load_inference(bundle_candidates[0])
    assert state["kind"] == "ema-inference" and len(sha) == 64
    loaded = hg.load_bundle(bundle_candidates[0], device="cuda:0")
    with torch.no_grad():
        samples = loaded.sample(4, seed=123)
    assert isinstance(samples, torch.Tensor)
    assert tuple(samples.shape) == (4, 3, 32, 32)
    assert torch.isfinite(samples).all()


# ---------------------------------------------------------------------------
# Test 2: 2-GPU weight_average (Strict Touched Prior Rows) & BF16 Wire Deltas
# ---------------------------------------------------------------------------


def test_federated_2gpu_weight_average_and_bf16_wire_deltas(tmp_path: Path) -> None:
    """Verify weight_average + strict prior touched-row masking and delayed_nesterov bf16 deltas on 2 GPUs."""
    # Part A: weight_average over real 2-GPU loopback TCP
    wa_toml = _write_synthetic_v18_toml(tmp_path / "model_wa.toml", steps=18, batch_size=16, num_particles=512, seed=23)
    wa_run_dir = tmp_path / "run-weight-average"
    wa_probe_dir = tmp_path / "probes-weight-average"
    wa_probe_dir.mkdir(parents=True)

    wa_env = _make_cli_env(probe_dir=wa_probe_dir, wait_run_dir=wa_run_dir, master_delay_s=0.22, wait_call=3)
    wa_cmd = [
        sys.executable,
        "-m",
        "hypergan",
        "train",
        str(wa_toml),
        "--run-dir",
        str(wa_run_dir),
        "--devices",
        "0,1",
        "--steps",
        "18",
        "--checkpoint-every",
        "18",
        "--progress-every",
        "6",
        "--no-server",
        "--no-previews",
        "--federated",
        "local",
        "--fed-warmup",
        "4",
        "--fed-sync-every",
        "4",
        "--fed-stagger",
        "1",
        "--fed-cooldown",
        "2",
        "--fed-stop-on",
        "effective_steps",
        "--fed-merge",
        "weight_average",
        "--fed-mix-alpha",
        "0.25",
        "--fed-opt-sync",
        "merge",
        "--fed-fail-on-worker-error",
    ]
    wa_res = _run_local_cli(wa_cmd, env=wa_env, timeout=120.0)
    assert wa_res.returncode == 0, f"weight_average CLI failed:\nSTDOUT:\n{wa_res.stdout}\nSTDERR:\n{wa_res.stderr}"

    wa_fed_doc = json.loads((wa_run_dir / "federated.json").read_text(encoding="utf-8"))
    wa_manifest = json.loads((wa_run_dir / "manifest.json").read_text(encoding="utf-8"))
    wa_receipt = json.loads((wa_run_dir / "federated-workers" / "worker-1" / "worker_receipt.json").read_text(encoding="utf-8"))

    assert wa_manifest["status"] == "complete"
    assert wa_manifest["federated"]["merge_rule"] == "weight_average"
    assert wa_manifest["federated"]["syncs"] >= 1
    assert wa_receipt["payload_kind"] == "weights"
    assert wa_receipt["sync_count"] >= 1
    _assert_pid_exited(int(wa_fed_doc["pid"]))
    _assert_pid_exited(int(wa_receipt["pid"]))
    _assert_distinct_2gpu_contexts(_load_cuda_probes(wa_probe_dir), int(wa_fed_doc["pid"]), int(wa_receipt["pid"]))
    _assert_zero_frozen_wire_traffic(wa_fed_doc, wa_manifest["federated"], wa_receipt)
    _assert_all_losses_finite(wa_run_dir)

    # Verify strict prior touched-row participation directly on CUDA particlegan:unified_v18 state:
    # untouched particle rows on Master must experience ZERO drift during weight_average merge.
    from hypergan.config import load_config
    from hypergan.federated.config import FederatedConfig
    from hypergan.federated.island import SingleDeviceIsland
    from hypergan.federated.merge import WorkerSubmission, create_federated_merge_rule
    from hypergan.federated.state import compute_touched_prior_rows

    cfg_wa = load_config(wa_toml)
    master_island = SingleDeviceIsland.from_config(cfg_wa)
    worker_island = SingleDeviceIsland.from_config(cfg_wa)
    try:
        master_island.start()
        worker_island.start()
        spec = master_island.state_spec
        assert len(spec.prior_particle_keys) > 0
        # Verify frozen keys are completely absent from trainable wire extraction.
        base_state = master_island.extract_trainable_state(include_optimizer=True)
        for frozen_root, frozen_key in (*spec.frozen_param_keys, *spec.frozen_buffer_keys):
            canon = f"{frozen_root}.{frozen_key}"
            assert canon not in base_state.params
            assert canon not in base_state.buffers

        # Sync Worker to Master v0, then take 1 distinct local CUDA step on each island.
        worker_island.seed_island(1)
        worker_island.apply_trainable_state(base_state, sync_step=0, sync_optimizer_mode="merge")
        master_island.update()
        worker_island.update()

        master_after = master_island.extract_trainable_state(include_optimizer=True)
        worker_after = worker_island.extract_trainable_state(base_buffers=base_state.buffers, include_optimizer=True)
        touched_map = compute_touched_prior_rows(worker_after.params, base_state.params, spec)
        worker_after.prior_touched_rows = touched_map

        rule = create_federated_merge_rule(
            FederatedConfig(role="master", merge_rule="weight_average", mix_alpha=0.25)
        )
        outcome = rule.merge(
            master_after,
            WorkerSubmission(
                worker_id=1,
                base_version=0,
                local_steps=1,
                payload_kind="weights",
                payload=worker_after,
            ),
            spec=spec,
            master_version=0,
        )
        assert outcome.accepted and outcome.new_state is not None
        for pkey in spec.prior_particle_keys:
            touched = touched_map[pkey]
            num_rows = master_after.params[pkey].shape[0]
            assert 0 < touched.numel() < num_rows, (
                f"Expected strict subset of touched prior rows (got {touched.numel()}/{num_rows})"
            )
            untouched_mask = torch.ones(num_rows, dtype=torch.bool)
            untouched_mask[touched] = False
            assert torch.equal(
                outcome.new_state.params[pkey][untouched_mask],
                master_after.params[pkey][untouched_mask],
            ), f"Untouched particle rows drifted during weight_average merge for {pkey}"
    finally:
        master_island.shutdown()
        worker_island.shutdown()

    # Part B: delayed_nesterov with wire_dtype="bfloat16" over real 2-GPU loopback TCP
    bf16_toml = _write_synthetic_v18_toml(tmp_path / "model_bf16.toml", steps=18, batch_size=16, num_particles=512, seed=29)
    bf16_run_dir = tmp_path / "run-delayed-nesterov-bf16"
    bf16_probe_dir = tmp_path / "probes-delayed-nesterov-bf16"
    bf16_probe_dir.mkdir(parents=True)

    bf16_env = _make_cli_env(probe_dir=bf16_probe_dir, wait_run_dir=bf16_run_dir, master_delay_s=0.22, wait_call=3)
    bf16_cmd = [
        sys.executable,
        "-m",
        "hypergan",
        "train",
        str(bf16_toml),
        "--run-dir",
        str(bf16_run_dir),
        "--devices",
        "0,1",
        "--steps",
        "18",
        "--checkpoint-every",
        "18",
        "--progress-every",
        "6",
        "--no-server",
        "--no-previews",
        "--federated",
        "local",
        "--fed-warmup",
        "4",
        "--fed-sync-every",
        "4",
        "--fed-stagger",
        "1",
        "--fed-cooldown",
        "2",
        "--fed-stop-on",
        "effective_steps",
        "--fed-merge",
        "delayed_nesterov",
        "--fed-outer-lr",
        "0.5",
        "--fed-outer-momentum",
        "0.8",
        "--fed-wire-dtype",
        "bfloat16",
        "--fed-opt-sync",
        "merge",
        "--fed-fail-on-worker-error",
    ]
    bf16_res = _run_local_cli(bf16_cmd, env=bf16_env, timeout=120.0)
    assert bf16_res.returncode == 0, (
        f"delayed_nesterov bf16 CLI failed:\nSTDOUT:\n{bf16_res.stdout}\nSTDERR:\n{bf16_res.stderr}"
    )

    bf16_fed_doc = json.loads((bf16_run_dir / "federated.json").read_text(encoding="utf-8"))
    bf16_manifest = json.loads((bf16_run_dir / "manifest.json").read_text(encoding="utf-8"))
    bf16_receipt = json.loads((bf16_run_dir / "federated-workers" / "worker-1" / "worker_receipt.json").read_text(encoding="utf-8"))

    assert bf16_manifest["status"] == "complete"
    assert bf16_manifest["federated"]["merge_rule"] == "delayed_nesterov"
    assert bf16_manifest["federated"]["syncs"] >= 1
    assert bf16_manifest["federated"]["master_version"] >= 1
    assert bf16_receipt["payload_kind"] == "delta"
    assert bf16_receipt["sync_count"] >= 1
    _assert_pid_exited(int(bf16_fed_doc["pid"]))
    _assert_pid_exited(int(bf16_receipt["pid"]))
    _assert_distinct_2gpu_contexts(_load_cuda_probes(bf16_probe_dir), int(bf16_fed_doc["pid"]), int(bf16_receipt["pid"]))
    _assert_zero_frozen_wire_traffic(bf16_fed_doc, bf16_manifest["federated"], bf16_receipt)
    _assert_all_losses_finite(bf16_run_dir)

    # Outer Nesterov velocity checkpoint must exist, be non-empty, and contain only finite values.
    ckpt_dir = Path(bf16_manifest["checkpoint_path"])
    outer_state = torch.load(ckpt_dir / "federated_outer.pt", map_location="cpu", weights_only=True)
    assert outer_state["rule"] == "delayed_nesterov"
    assert len(outer_state.get("velocity", {})) > 0
    for k, vel in outer_state["velocity"].items():
        assert torch.isfinite(vel).all(), f"Non-finite outer velocity tensor for {k}"


# ---------------------------------------------------------------------------
# Test 3: 2-GPU Master Checkpoint & Resume Continuity (CLI master + worker)
# ---------------------------------------------------------------------------


def test_federated_2gpu_master_checkpoint_resume(tmp_path: Path) -> None:
    """Stop Master+Worker at checkpoint on 2 GPUs, then resume Master on GPU 0 + Worker on GPU 1."""
    model_toml = _write_synthetic_v18_toml(tmp_path / "model_resume.toml", steps=24, batch_size=16, seed=31)
    master_dir = tmp_path / "master-resume"
    worker1_dir = tmp_path / "worker-resume-1"
    worker2_dir = tmp_path / "worker-resume-2"
    token = "cuda-2gpu-resume-secret-token"

    # ---- Phase 1: Train Master (GPU 0) + Worker (GPU 1) up to --stop-after-steps 10 ----
    probe_dir_1 = tmp_path / "probes-resume-1"
    probe_dir_1.mkdir(parents=True)
    m1_log = tmp_path / "master1.log"
    w1_log = tmp_path / "worker1.log"

    m1_env = _make_cli_env(
        probe_dir=probe_dir_1,
        wait_run_dir=master_dir,
        master_delay_s=0.35,
        wait_call=3,
        fed_token=token,
    )
    w1_env = _make_cli_env(probe_dir=probe_dir_1, fed_token=token)

    m1_cmd = [
        sys.executable,
        "-m",
        "hypergan",
        "train",
        str(model_toml),
        "--run-dir",
        str(master_dir),
        "--devices",
        "0",
        "--steps",
        "24",
        "--checkpoint-every",
        "5",
        "--stop-after-steps",
        "10",
        "--progress-every",
        "5",
        "--no-server",
        "--no-previews",
        "--federated",
        "master",
        "--fed-bind",
        "127.0.0.1:0",
        "--fed-warmup",
        "4",
        "--fed-sync-every",
        "4",
        "--fed-stagger",
        "1",
        "--fed-cooldown",
        "2",
        "--fed-stop-on",
        "effective_steps",
        "--fed-merge",
        "delayed_nesterov",
        "--fed-outer-lr",
        "0.4",
        "--fed-outer-momentum",
        "0.8",
    ]

    m1_proc = w1_proc = None
    m1_fh = w1_fh = None
    try:
        m1_fh = m1_log.open("w", encoding="utf-8")
        m1_proc = subprocess.Popen(m1_cmd, cwd=str(_REPO_ROOT), env=m1_env, stdout=m1_fh, stderr=subprocess.STDOUT)

        fed_doc_1 = _wait_for_federated_json(master_dir, m1_proc, m1_log, expected_pid=m1_proc.pid, timeout=45.0)
        uri_1 = f"tcp://127.0.0.1:{fed_doc_1['port']}"

        # Cap Phase 1 Worker to 1 round (4 local steps) so Master merges version 0->1 and
        # checkpoints cleanly in 'active' phase (effective_steps = 10 + 4 = 14 < 22).
        w1_cmd = [
            sys.executable,
            "-m",
            "hypergan",
            "train",
            str(model_toml),
            "--run-dir",
            str(worker1_dir),
            "--devices",
            "1",
            "--steps",
            "24",
            "--stop-after-steps",
            "4",
            "--no-server",
            "--no-previews",
            "--federated",
            "worker",
            "--fed-master",
            uri_1,
            "--fed-node-id",
            "1",
            "--fed-sync-every",
            "4",
            "--fed-stagger",
            "1",
            "--fed-merge",
            "delayed_nesterov",
        ]
        w1_fh = w1_log.open("w", encoding="utf-8")
        w1_proc = subprocess.Popen(w1_cmd, cwd=str(_REPO_ROOT), env=w1_env, stdout=w1_fh, stderr=subprocess.STDOUT)

        rc_m1 = m1_proc.wait(timeout=120.0)
        rc_w1 = w1_proc.wait(timeout=45.0)
        assert rc_m1 == 0, f"Phase 1 Master failed (rc={rc_m1}):\n{m1_log.read_text(encoding='utf-8', errors='replace')}"
        assert rc_w1 == 0, f"Phase 1 Worker failed (rc={rc_w1}):\n{w1_log.read_text(encoding='utf-8', errors='replace')}"
    finally:
        _cleanup_procs(*(p for p in (m1_proc, w1_proc) if p is not None))
        for fh in (m1_fh, w1_fh):
            if fh is not None:
                fh.close()

    assert m1_proc is not None and w1_proc is not None
    _assert_pid_exited(m1_proc.pid)
    _assert_pid_exited(w1_proc.pid)
    _assert_distinct_2gpu_contexts(_load_cuda_probes(probe_dir_1), m1_proc.pid, w1_proc.pid)

    manifest_1 = json.loads((master_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_1["status"] == "stopped"
    assert manifest_1["steps"] == 10
    ckpt_dir_1 = Path(manifest_1["checkpoint_path"])
    saved_fed = json.loads((ckpt_dir_1 / "federated_state.json").read_text(encoding="utf-8"))
    saved_outer = torch.load(ckpt_dir_1 / "federated_outer.pt", map_location="cpu", weights_only=True)
    assert saved_fed["master_version"] == 1, f"Expected exact 1 merge before stop, got {saved_fed}"
    assert saved_fed["federated_merged_steps"] == 4
    assert saved_fed["phase"] == "active"
    assert saved_outer["rule"] == "delayed_nesterov"
    assert len(saved_outer["velocity"]) > 0
    assert sum(float(v.pow(2).sum().item()) for v in saved_outer["velocity"].values()) > 0.0

    # ---- Phase 2: Resume Master on GPU 0 (`hypergan resume --federated master`) + Worker on GPU 1 ----
    probe_dir_2 = tmp_path / "probes-resume-2"
    probe_dir_2.mkdir(parents=True)
    m2_log = tmp_path / "master2.log"
    w2_log = tmp_path / "worker2.log"

    # wait_call=1 ensures resumed Master waits on its very first resumed step for Worker 2 to boot on GPU 1.
    m2_env = _make_cli_env(
        probe_dir=probe_dir_2,
        wait_run_dir=master_dir,
        master_delay_s=0.35,
        wait_call=1,
        fed_token=token,
    )
    w2_env = _make_cli_env(probe_dir=probe_dir_2, fed_token=token)

    m2_cmd = [
        sys.executable,
        "-m",
        "hypergan",
        "resume",
        str(master_dir),
        "--devices",
        "0",
        "--checkpoint-every",
        "8",
        "--progress-every",
        "4",
        "--no-server",
        "--no-previews",
        "--federated",
        "master",
        "--fed-bind",
        "127.0.0.1:0",
        "--fed-warmup",
        "4",
        "--fed-sync-every",
        "4",
        "--fed-stagger",
        "1",
        "--fed-cooldown",
        "2",
        "--fed-stop-on",
        "effective_steps",
        "--fed-merge",
        "delayed_nesterov",
        "--fed-outer-lr",
        "0.4",
        "--fed-outer-momentum",
        "0.8",
    ]

    m2_proc = w2_proc = None
    m2_fh = w2_fh = None
    try:
        m2_fh = m2_log.open("w", encoding="utf-8")
        m2_proc = subprocess.Popen(m2_cmd, cwd=str(_REPO_ROOT), env=m2_env, stdout=m2_fh, stderr=subprocess.STDOUT)

        fed_doc_2 = _wait_for_federated_json(master_dir, m2_proc, m2_log, expected_pid=m2_proc.pid, timeout=45.0)
        # Warmup (4 steps) was already completed in Attempt 1; resumed Master must enter active immediately!
        assert fed_doc_2["phase"] == "active", f"Resumed master failed to skip warmup: {fed_doc_2}"
        uri_2 = f"tcp://127.0.0.1:{fed_doc_2['port']}"

        w2_cmd = [
            sys.executable,
            "-m",
            "hypergan",
            "train",
            str(model_toml),
            "--run-dir",
            str(worker2_dir),
            "--devices",
            "1",
            "--steps",
            "24",
            "--no-server",
            "--no-previews",
            "--federated",
            "worker",
            "--fed-master",
            uri_2,
            "--fed-node-id",
            "1",
            "--fed-sync-every",
            "4",
            "--fed-stagger",
            "1",
            "--fed-merge",
            "delayed_nesterov",
        ]
        w2_fh = w2_log.open("w", encoding="utf-8")
        w2_proc = subprocess.Popen(w2_cmd, cwd=str(_REPO_ROOT), env=w2_env, stdout=w2_fh, stderr=subprocess.STDOUT)

        rc_m2 = m2_proc.wait(timeout=120.0)
        rc_w2 = w2_proc.wait(timeout=45.0)
        assert rc_m2 == 0, f"Phase 2 Master failed (rc={rc_m2}):\n{m2_log.read_text(encoding='utf-8', errors='replace')}"
        assert rc_w2 == 0, f"Phase 2 Worker failed (rc={rc_w2}):\n{w2_log.read_text(encoding='utf-8', errors='replace')}"
    finally:
        _cleanup_procs(*(p for p in (m2_proc, w2_proc) if p is not None))
        for fh in (m2_fh, w2_fh):
            if fh is not None:
                fh.close()

    assert m2_proc is not None and w2_proc is not None
    _assert_pid_exited(m2_proc.pid)
    _assert_pid_exited(w2_proc.pid)
    _assert_distinct_2gpu_contexts(_load_cuda_probes(probe_dir_2), m2_proc.pid, w2_proc.pid)

    manifest_2 = json.loads((master_dir / "manifest.json").read_text(encoding="utf-8"))
    worker2_receipt = json.loads((worker2_dir / "worker_receipt.json").read_text(encoding="utf-8"))
    assert manifest_2["status"] == "complete"
    assert manifest_2["attempt_index"] == 2
    assert manifest_2["federated"]["master_version"] > saved_fed["master_version"]
    assert manifest_2["federated"]["merged_worker_steps"] > saved_fed["federated_merged_steps"]
    assert worker2_receipt["sync_count"] >= 1
    _assert_zero_frozen_wire_traffic(fed_doc_2, manifest_2["federated"], worker2_receipt)
    _assert_all_losses_finite(master_dir)


def test_federated_2gpu_replicated_island_shm_ipc_and_reverse_apply_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 2-GPU NCCL ReplicatedIsland uses /dev/shm IPC, executes GPU-direct fed-reverse-apply with exact math & untouched prior rows under local-SGD parameter_average, and cleans up /dev/shm."""
    from hypergan.config import load_config
    from hypergan.federated.island import ReplicatedIsland
    from hypergan.federated.state import compute_reverse_merge_tensors
    from hypergan.run_controller import AttemptContext

    monkeypatch.setenv("NCCL_P2P_DISABLE", os.environ.get("NCCL_P2P_DISABLE", "1"))
    monkeypatch.setenv("NCCL_IB_DISABLE", os.environ.get("NCCL_IB_DISABLE", "1"))

    model_toml = _write_synthetic_v18_toml(
        tmp_path / "model_replicated_reverse.toml",
        steps=10,
        batch_size=8,
        num_particles=64,
        seed=71,
        export_bundle="never",
    )
    cfg = load_config(model_toml)
    profile = {
        "schema_version": 1,
        "execution": {
            "name": "cuda-replicated-nccl",
            "world_size": 2,
            "nodes": 1,
            "node_rank": 0,
            "ranks_per_node": 2,
            "accumulation_steps": 1,
        },
        "aggregation": {
            "strategy": "parameter_average",
            "sync_every_steps": 4,
        },
    }
    run_dir = tmp_path / "rep-reverse-run"
    attempt_dir = run_dir / "attempts" / "0001-rev"
    attempt_dir.mkdir(parents=True, exist_ok=True)

    island = ReplicatedIsland.from_config(cfg, profile)
    ctx = AttemptContext(
        run_id="run-rep-rev",
        attempt_id="0001-rev",
        attempt_index=1,
        run_dir=run_dir,
        attempt_dir=attempt_dir,
    )
    island.execution.configure_attempt(ctx, preview_every=0, on_event=None)
    ipc_dir_created: Path | None = None
    try:
        island.start()
        spec = island.state_spec
        ipc_dir_created = island.execution._fed_ipc_dir
        if Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK | os.X_OK):
            assert ipc_dir_created is not None
            assert str(ipc_dir_created).startswith("/dev/shm/hypergan-fed-ipc-")
            assert ipc_dir_created.is_dir()

        # Run 2 steps, capture snap_state, then run 3 more overlap steps (mid-local-SGD round, step 5 % 4 != 0!).
        island.update()
        island.update()
        snap_state = island.extract_trainable_state(include_optimizer=False, include_ema=True)
        for _ in range(3):
            island.update()
        # Capture post-synchronize_replicas current state as ground truth for reverse-merge math.
        cur_state = island.extract_trainable_state(include_optimizer=False, include_ema=True)

        # Build synthetic master_state shifted cleanly from snap_state.
        master_state = snap_state.clone()
        for k in spec.canonical_trainable_param_keys:
            master_state.params[k] = snap_state.params[k] + 0.05

        expected = compute_reverse_merge_tensors(
            cur_state.params,
            snap_state.params,
            master_state.params,
            spec,
            alpha=0.5,
        )

        # GPU-direct fed-reverse-apply across 2 NCCL ranks (must pass _assert_replicas internally!).
        island.apply_reverse_merge(
            master_state,
            snap_state,
            alpha=0.5,
            sync_step=5,
            sync_optimizer_mode="local",
            apply_ema=True,
        )
        applied = island.extract_trainable_state(include_optimizer=False, include_ema=False)

        for k in spec.canonical_trainable_param_keys:
            assert torch.allclose(applied.params[k], expected[k], atol=1e-5), f"Mismatch in {k}"

        # Untouched particle prior rows MUST equal master_state bit-for-bit!
        if "prior.z" in spec.prior_particle_keys:
            changed = (cur_state.params["prior.z"] != snap_state.params["prior.z"]).any(dim=-1)
            untouched = torch.nonzero(~changed, as_tuple=False).reshape(-1)
            if untouched.numel() > 0:
                assert torch.equal(
                    applied.params["prior.z"][untouched],
                    master_state.params["prior.z"][untouched],
                )

        # Training continues cleanly after GPU-direct reverse-merge with zero replica divergence!
        cu = island.update()
        assert cu.step == 6
    finally:
        island.shutdown()

    if ipc_dir_created is not None:
        assert not ipc_dir_created.exists(), f"/dev/shm IPC dir was not cleaned up: {ipc_dir_created}"
