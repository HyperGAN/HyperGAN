"""Zero-bottleneck performance, head-of-line isolation, and Torch-free proof for MirrorPublisher."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from hypergan.mirror import MirrorConfig
from hypergan.mirror.publisher import MirrorPublisher
from hypergan.run_controller import run_train
from hypergan.run_state import EventJournal, validate_event_boundary
from hypergan.single_execution import SingleProcessExecution

from .test_mirror_publisher import MockMirrorServer, _make_catalog, _tiny_cpu_config, _wait_until


# ---------------------------------------------------------------------------
# 1. Zero Torch / Starlette import isolation
# ---------------------------------------------------------------------------


def test_mirror_publisher_imports_zero_torch_or_web_modules():
    code = (
        "import sys; "
        "import hypergan.mirror.publisher as pub; "
        "assert hasattr(pub, 'MirrorPublisher'); "
        "forbidden = [m for m in ('torch', 'starlette', 'uvicorn', 'particlegan', 'httpx', 'aiohttp', 'numpy') "
        "if m in sys.modules]; "
        "assert not forbidden, f'Forbidden imports loaded: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 2. Microbenchmark: 10,000 notify() calls < 25 ms
# ---------------------------------------------------------------------------


def test_notify_microbenchmark_under_25ms(tmp_path):
    run_dir = tmp_path / "bench_notify"
    run_dir.mkdir()
    pub = MirrorPublisher(
        run_dir,
        MirrorConfig(url="http://127.0.0.1:8766", checkpoints="none"),
        run_id="bench-notify",
    )

    # Warmup
    for _ in range(100):
        pub.notify()

    # Measure 10,000 calls (hot steady-state + alternating clear/set)
    t0 = time.perf_counter()
    for _ in range(10_000):
        pub.notify()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[BENCH] 10,000 notify() calls: {elapsed_ms:.3f} ms")
    assert elapsed_ms < 25.0, f"10,000 notify() calls took {elapsed_ms:.3f} ms (budget < 25 ms)"


# ---------------------------------------------------------------------------
# 3. Head-of-line isolation: Lane 1 arrives < 500 ms during throttled 12 MiB Lane 2 upload
# ---------------------------------------------------------------------------


def test_head_of_line_isolation_during_throttled_large_artifact_upload(tmp_path):
    master_dir = tmp_path / "hol_master"
    master_dir.mkdir()
    mirror_root = tmp_path / "hol_mirror"
    run_id = "run-hol-iso"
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

    # 12 MiB binary artifact split into 48 x 256 KiB chunks, throttled to ~2.4s total on Lane 2.
    artifact_size = 12 * 1024 * 1024
    artifact_bytes = os.urandom(artifact_size)
    artifact_sha = hashlib.sha256(artifact_bytes).hexdigest()
    (master_dir / "model.pt").write_bytes(artifact_bytes)
    (master_dir / "model.sha256").write_text(artifact_sha + "\n", encoding="utf-8")

    with MockMirrorServer(mirror_root) as server:
        server.chunk_delay_seconds = 0.05  # 48 chunks * 50ms = ~2.4s Lane 2 transfer
        cfg = MirrorConfig(url=server.url, checkpoints="bundle", drain_timeout=10.0)
        pub = MirrorPublisher(
            master_dir,
            cfg,
            run_id=run_id,
            chunk_size=256 * 1024,
            telemetry_min_interval=0.05,
        )
        pub.start()
        try:
            # Wait until Lane 1 has registered + synced initial event AND Lane 2 is actively mid-upload.
            assert _wait_until(
                lambda: server.counts["artifact_chunk"] >= 2
                and (mirror_root / run_id / "events.jsonl").is_file()
                and not (mirror_root / run_id / "model.pt").exists(),
                timeout=5.0,
            )

            # Ensure Lane 1 burst throttle window has elapsed so this measures pure Lane 1 latency.
            time.sleep(0.08)

            # Append live telemetry event while Lane 2 is heavily throttled mid-upload!
            t_emit = time.monotonic()
            journal.append(
                {
                    "schema_version": 2,
                    "event": "train",
                    "run_id": run_id,
                    "catalog": cat_rev,
                    "attempt_id": attempt_id,
                    "sequence": 2,
                    "step": 1,
                    "seconds": 0.5,
                    "metrics": {"loss/g_total": 0.42},
                }
            )
            target_size = (master_dir / "events.jsonl").stat().st_size
            pub.notify()

            arrived = _wait_until(
                lambda: (mirror_root / run_id / "events.jsonl").stat().st_size >= target_size,
                timeout=2.0,
                interval=0.005,
            )
            latency_ms = (time.monotonic() - t_emit) * 1000.0
            print(f"[BENCH] Lane 1 telemetry latency during 12 MiB throttled Lane 2 upload: {latency_ms:.1f} ms")
            assert arrived, "Lane 1 telemetry did not arrive while Lane 2 was uploading"
            assert latency_ms < 500.0, f"Lane 1 head-of-line blocked: took {latency_ms:.1f} ms (budget < 500 ms)"
            # Prove Lane 2 was genuinely still mid-upload when Lane 1 landed!
            assert not (mirror_root / run_id / "model.pt").exists(), "Lane 2 finished too early to test HOL isolation"

            # Remove delay and verify full 12 MiB artifact finishes byte-exact.
            server.chunk_delay_seconds = 0.0
            assert _wait_until(lambda: (mirror_root / run_id / "model.pt").is_file(), timeout=10.0)
            pub.close(final_status="complete")
        finally:
            pub.close(drain_timeout=1.0)

        assert hashlib.sha256((mirror_root / run_id / "model.pt").read_bytes()).hexdigest() == artifact_sha


# ---------------------------------------------------------------------------
# 4. Real CPU training throughput: baseline vs live vs 5s-stalled vs refused
# ---------------------------------------------------------------------------


def test_real_cpu_training_throughput_and_bounded_shutdown(tmp_path):
    steps = 30
    cfg = _tiny_cpu_config(steps=steps)
    drain_timeout = 0.5

    def _run_case(label: str, *, mirror: MirrorConfig | None) -> tuple[dict, float, float]:
        run_dir = tmp_path / f"run_{label}"
        step_times: list[float] = []

        def on_event(ev: dict) -> None:
            if ev.get("event") == "train":
                step_times.append(time.monotonic())

        t0 = time.monotonic()
        manifest = run_train(
            cfg,
            run_dir,
            steps=steps,
            checkpoint_every=15,
            preview_every=0,
            on_event=on_event,
            execution_factory=SingleProcessExecution,
            mirror=mirror,
        )
        total_wall = time.monotonic() - t0
        loop_seconds = float(manifest.get("training_seconds", total_wall))
        return manifest, loop_seconds, total_wall

    # Warmup (JIT/allocators/imports)
    _run_case("warmup", mirror=None)

    # 1. Baseline (no mirror)
    m_base, loop_base, wall_base = _run_case("baseline", mirror=None)
    assert m_base["status"] == "complete"

    # 2. Live healthy mirror
    mirror_live_root = tmp_path / "mirror_live"
    with MockMirrorServer(mirror_live_root) as live_server:
        m_live, loop_live, wall_live = _run_case(
            "live",
            mirror=MirrorConfig(url=live_server.url, checkpoints="latest", drain_timeout=3.0),
        )
        assert m_live["status"] == "complete"
        mirrored_live = mirror_live_root / m_live["run_id"]
        assert (mirrored_live / "events.jsonl").read_bytes() == (tmp_path / "run_live" / "events.jsonl").read_bytes()
        latest_doc = json.loads((mirrored_live / "checkpoints" / "latest.json").read_text(encoding="utf-8"))
        ckpt_m = json.loads(
            (mirrored_live / "checkpoints" / latest_doc["checkpoint"] / "manifest.json").read_text(encoding="utf-8")
        )
        validate_event_boundary(mirrored_live, ckpt_m)

    # 3. 5s-stalled mirror (every HTTP response stalls 5.0s; drain_timeout=0.5s)
    mirror_stalled_root = tmp_path / "mirror_stalled"
    with MockMirrorServer(mirror_stalled_root) as stalled_server:
        stalled_server.stall_seconds = 5.0
        m_stalled, loop_stalled, wall_stalled = _run_case(
            "stalled",
            mirror=MirrorConfig(url=stalled_server.url, checkpoints="latest", drain_timeout=drain_timeout),
        )
        assert m_stalled["status"] == "complete"

    # 4. Connection-refused mirror
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    dead_port = sock.getsockname()[1]
    sock.close()
    m_refused, loop_refused, wall_refused = _run_case(
        "refused",
        mirror=MirrorConfig(url=f"http://127.0.0.1:{dead_port}", checkpoints="latest", drain_timeout=drain_timeout),
    )
    assert m_refused["status"] == "complete"

    print(
        f"[BENCH] CPU train ({steps} steps): "
        f"baseline={loop_base:.3f}s (wall={wall_base:.3f}s), "
        f"live={loop_live:.3f}s (wall={wall_live:.3f}s), "
        f"stalled_5s={loop_stalled:.3f}s (wall={wall_stalled:.3f}s), "
        f"refused={loop_refused:.3f}s (wall={wall_refused:.3f}s)"
    )

    # Assertions:
    # - Stalled 5s server must NOT stall the training loop (nowhere near 5s overhead!)
    assert loop_stalled < loop_base + 1.0, (
        f"5s-stalled mirror slowed training loop: baseline={loop_base:.3f}s vs stalled={loop_stalled:.3f}s"
    )
    # - Bounded shutdown exits well under baseline + drain_timeout + 1.5s (and strictly < 5s stall!)
    shutdown_overhead_stalled = wall_stalled - loop_stalled
    assert shutdown_overhead_stalled < drain_timeout + 1.5, (
        f"Stalled mirror shutdown took {shutdown_overhead_stalled:.3f}s (limit < {drain_timeout + 1.5:.2f}s)"
    )
    assert wall_stalled < wall_base + drain_timeout + 2.0, (
        f"Stalled mirror total wall time excessive: wall_stalled={wall_stalled:.3f}s vs wall_base={wall_base:.3f}s"
    )
    # - Connection-refused mirror adds negligible step overhead and fast bounded exit.
    assert loop_refused < loop_base + 1.0, (
        f"Refused mirror slowed training loop: baseline={loop_base:.3f}s vs refused={loop_refused:.3f}s"
    )
    shutdown_overhead_refused = wall_refused - loop_refused
    assert shutdown_overhead_refused < drain_timeout + 1.5, (
        f"Refused mirror shutdown took {shutdown_overhead_refused:.3f}s (limit < {drain_timeout + 1.5:.2f}s)"
    )
