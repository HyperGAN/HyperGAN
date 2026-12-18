"""Playwright browser UI acceptance tests for the Federated Swarm Observatory."""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import pytest
from playwright.sync_api import expect, sync_playwright
import uvicorn

from hypergan.config import config_values, load_config
from hypergan.event_views import Projector
from hypergan.metrics import FEDERATED_METRICS, digest
from hypergan.run_state import atomic_json
from hypergan.web_launch import bind_loopback
from hypergan.web_server import create_app
from hypergan.web_session import LocalSession


def _build_federated_run(runs_root: Path, run_id: str = "swarm-ui-test") -> tuple[Path, dict]:
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True)

    metrics = {
        "loss/g_total": {"kind": "scalar", "source": "g_loss", "label": "Generator total", "unit": "loss"},
        "loss/d_total": {"kind": "scalar", "source": "d_loss", "label": "Discriminator total", "unit": "loss"},
        "critic/accuracy": {"kind": "scalar", "source": "critic/accuracy", "label": "Critic accuracy", "unit": "ratio"},
        "diversity/ratio": {"kind": "scalar", "source": "preview:ratio", "label": "Diversity ratio", "unit": "ratio"},
        "fid50k_train": {
            "kind": "scalar",
            "scope": "snapshot",
            "source": "custom:fid50k_train",
            "label": "FID-50k",
            "unit": "FID",
            "direction": "minimize",
            "specification": {"mode": "snapshot", "trigger": "interval", "every_steps": 50},
        },
    }
    for name, (label, unit) in FEDERATED_METRICS.items():
        metrics[name] = {"kind": "scalar", "source": name, "label": label, "unit": unit}
    for defn in metrics.values():
        defn["definition_hash"] = digest(defn)

    catalog = {"schema_version": 1, "metrics": metrics}
    cat_rev = digest(catalog)
    atomic_json(run_dir / "metrics" / f"catalog-{cat_rev}.json", catalog)

    rows = [
        {
            "schema_version": 2,
            "event": "start",
            "run_id": run_id,
            "stream_id": "training",
            "stream_generation": run_id,
            "attempt_id": "0001-swarm",
            "sequence": 1,
            "step": 0,
            "catalog": cat_rev,
            "parent_attempt_id": None,
            "restored_step": 0,
            "seconds": 0.0,
        }
    ]
    seq = 2
    for step in range(10, 101, 10):
        rows.append(
            {
                "schema_version": 2,
                "event": "train",
                "run_id": run_id,
                "stream_id": "training",
                "stream_generation": run_id,
                "attempt_id": "0001-swarm",
                "sequence": seq,
                "step": step,
                "catalog": cat_rev,
                "seconds": step * 0.5,
                "metrics": {
                    "loss/g_total": round(2.0 - step * 0.01, 3),
                    "loss/d_total": round(1.2 - step * 0.004, 3),
                    "critic/accuracy": round(0.55 + step * 0.002, 3),
                    "diversity/ratio": round(0.6 + step * 0.003, 3),
                    "federated/version": step // 10,
                    "federated/syncs": step // 10,
                    "federated/effective_steps": step * 4,
                    "federated/merged_worker_steps": step * 3,
                    "federated/active_workers": 2,
                    "federated/staleness": 1,
                    "federated/wire_mb_in": float(step),
                    "federated/wire_mb_out": float(step) * 1.2,
                    "federated/rejected": 1 if step >= 60 else 0,
                    "federated/total_gpus": 4,
                    "federated/effective_steps_per_second": 5.4,
                    "federated/speedup_ratio": 3.0,
                    "federated/delta_norm": 0.85,
                    "federated/delta_norm_median": 0.82,
                    "federated/queue_depth": 0,
                    "federated/workers_dropped": 0,
                    "federated/workers_quarantined": 1 if step >= 80 else 0,
                    "federated/mean_worker_rtt_ms": 19.5,
                },
            }
        )
        seq += 1

    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with Projector(run_dir) as projector:
        projector.project(limit=10000)

    # Snapshot FID evaluations so FID chart overlay is exercised too
    proto_sha = digest({"eval": "fid50k"})
    snap_sha = digest({"snap": "swarm"})
    for step_ev, fid_val in ((50, 28.4), (100, 14.2)):
        eval_id = f"step-{step_ev}-fid50k_train"
        ev_dir = run_dir / "metrics" / "evaluations" / eval_id
        ev_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(
            ev_dir / "stream.json",
            {
                "schema_version": 1,
                "run_id": run_id,
                "stream_id": f"evaluation:{eval_id}",
                "stream_generation": eval_id,
                "path": f"metrics/evaluations/{eval_id}/events.jsonl",
            },
        )
        ev_doc = {
            "schema_version": 2,
            "event": "evaluation",
            "run_id": run_id,
            "stream_id": f"evaluation:{eval_id}",
            "stream_generation": eval_id,
            "attempt_id": "0001-swarm",
            "sequence": 1,
            "step": step_ev,
            "catalog": cat_rev,
            "evaluation_id": eval_id,
            "status": "complete",
            "source_position_known": True,
            "protocol_sha256": proto_sha,
            "snapshot_sha256": snap_sha,
            "metrics": {"fid50k_train": fid_val},
            "seconds": 12.0,
            "execution_mode": "parallel",
            "device": "cuda:1",
            "hostname": "master-node",
            "evaluation_protocol": {"evaluation": {"device": "cuda:1", "sample_count": 5000}},
        }
        (ev_dir / "events.jsonl").write_text(json.dumps(ev_doc) + "\n", encoding="utf-8")
        atomic_json(
            ev_dir / "receipt.json",
            {
                "status": "complete",
                "source_step": step_ev,
                "catalog": cat_rev,
                "result": {"metrics": {"fid50k_train": fid_val}},
            },
        )

    now = time.time()
    fed_summary = {
        "role": "master",
        "phase": "active",
        "merge_rule": "diloco",
        "stop_on": "effective_steps",
        "master_version": 10,
        "master_step": 100,
        "merged_worker_steps": 300,
        "effective_steps": 400,
        "syncs": 10,
        "rejected": 2,
        "active_workers": 2,
        "stale_workers": 1,
        "dropped_workers": 0,
        "quarantined_workers": 1,
        "total_workers": 3,
        "master_gpu_count": 2,
        "active_swarm_gpus": 4,
        "active_islands": 3,
        "gpu_inventory": {"NVIDIA RTX A6000": 2, "NVIDIA RTX 4090": 2},
        "master_steps_per_second": 1.8,
        "effective_steps_per_second": 5.4,
        "speedup_ratio": 3.0,
        "last_staleness": 1,
        "last_delta_norm": 8.5,
        "mean_worker_rtt_ms": 19.5,
        "mean_worker_gpu_util_pct": 98.4,
        "mean_sync_stall_ms": 14.2,
        "bytes_in": 120 * 1024 * 1024,
        "bytes_out": 150 * 1024 * 1024,
        "delta_replies_sent": 8,
        "full_replies_sent": 2,
        "bytes_saved_delta": 180 * 1024 * 1024,
        "bytes_saved_compression": 24 * 1024 * 1024,
        "trainable_bytes": 42 * 1024 * 1024,
        "excluded_frozen_bytes": 128 * 1024 * 1024,
        "coordinator_epoch": "epoch-1",
        "uri": "tls://127.0.0.1:49100",
        "quic_uri": "quic://127.0.0.1:49100",
        "transport": "dual",
        "wire_compression": "auto",
        "tls_pin": None,
    }
    fed_doc = {
        "schema_version": 2,
        "role": "master",
        "phase": "active",
        "uri": fed_summary["uri"],
        "quic_uri": fed_summary["quic_uri"],
        "transport": fed_summary["transport"],
        "wire_compression": fed_summary["wire_compression"],
        "coordinator_epoch": "epoch-1",
        "merge_rule": "diloco",
        "stop_on": "effective_steps",
        "updated_at": now,
        "trainable_bytes": fed_summary["trainable_bytes"],
        "excluded_frozen_bytes": fed_summary["excluded_frozen_bytes"],
        "summary": fed_summary,
        "master": {
            "hostname": "master-node",
            "gpu_name": "NVIDIA RTX A6000",
            "gpu_count": 2,
            "steps_per_second": 1.8,
            "batch_size": 256,
            "precision": "bf16",
            "step": 100,
        },
        "workers": [
            {
                "worker_id": "w-4090-a",
                "session_id": "s-1",
                "label": "rig-4090-a",
                "hostname": "host-a",
                "remote_addr": "10.0.0.2:50001",
                "gpu_name": "NVIDIA RTX 4090",
                "gpu_count": 1,
                "batch_size": 128,
                "precision": "bf16",
                "transport_proto": "quic",
                "gpu_util_pct": 99.1,
                "sync_stall_ms_ema": 12.0,
                "async_overlap_enabled": True,
                "state": "training",
                "local_steps_per_second": 2.4,
                "round_progress_steps": 60,
                "round_target_steps": 100,
                "last_seen_at": now - 2.0,
                "lease_seconds": 30.0,
                "rtt_ms_ema": 14.0,
                "last_staleness": 1,
                "mean_staleness": 1.1,
                "last_delta_norm": 8.5,
                "syncs_accepted": 8,
                "syncs_rejected": 0,
                "consecutive_rejections": 0,
                "total_local_steps": 240,
                "bytes_in": 80 * 1024 * 1024,
                "bytes_out": 95 * 1024 * 1024,
                "joined_at": now - 300,
                "disconnected_at": None,
                "disconnect_reason": None,
            },
            {
                "worker_id": "w-4090-b",
                "session_id": "s-2",
                "label": "rig-4090-b",
                "hostname": "host-b",
                "remote_addr": "10.0.0.3:50002",
                "gpu_name": "NVIDIA RTX 4090",
                "gpu_count": 1,
                "batch_size": 128,
                "precision": "bf16",
                "state": "stale",
                "local_steps_per_second": 1.2,
                "round_progress_steps": 30,
                "round_target_steps": 100,
                "last_seen_at": now - 22.0,
                "lease_seconds": 30.0,
                "rtt_ms_ema": 31.0,
                "last_staleness": 2,
                "mean_staleness": 1.8,
                "last_delta_norm": 21.0,
                "syncs_accepted": 2,
                "syncs_rejected": 0,
                "consecutive_rejections": 0,
                "total_local_steps": 60,
                "bytes_in": 30 * 1024 * 1024,
                "bytes_out": 40 * 1024 * 1024,
                "joined_at": now - 250,
                "disconnected_at": None,
                "disconnect_reason": None,
            },
            {
                "worker_id": "w-bad-l4",
                "session_id": "s-3",
                "label": "spot-l4-bad",
                "hostname": "host-c",
                "remote_addr": "10.0.0.4:50003",
                "gpu_name": "NVIDIA L4",
                "gpu_count": 1,
                "batch_size": 64,
                "precision": "fp16",
                "state": "quarantined",
                "local_steps_per_second": 0.6,
                "round_progress_steps": 0,
                "round_target_steps": 100,
                "last_seen_at": now - 120.0,
                "lease_seconds": 30.0,
                "rtt_ms_ema": 55.0,
                "last_staleness": 4,
                "mean_staleness": 3.5,
                "last_delta_norm": 52.0,
                "syncs_accepted": 0,
                "syncs_rejected": 3,
                "consecutive_rejections": 3,
                "total_local_steps": 0,
                "bytes_in": 10 * 1024 * 1024,
                "bytes_out": 15 * 1024 * 1024,
                "joined_at": now - 200,
                "disconnected_at": now - 120,
                "disconnect_reason": "3 consecutive rejected syncs",
            },
        ],
        "guard": {
            "median_norm": 0.82,
            "mad_sigma": 0.12,
            "soft_threshold": 2.0,
            "reject_threshold": 3.4,
            "accepted_samples": 10,
        },
        "recent_events": [
            {"ts": now - 280, "step": 20, "effective_steps": 20, "master_version": 1, "kind": "worker_joined", "worker_id": "w-4090-a", "worker_label": "rig-4090-a", "gpu_name": "NVIDIA RTX 4090"},
            {"ts": now - 200, "step": 40, "effective_steps": 140, "master_version": 4, "kind": "sync_merged", "worker_id": "w-4090-a", "worker_label": "rig-4090-a", "staleness": 1, "local_steps": 100, "delta_norm": 8.5, "rtt_ms": 14.0},
            {"ts": now - 140, "step": 60, "effective_steps": 220, "master_version": 6, "kind": "sync_rejected", "worker_id": "w-bad-l4", "worker_label": "spot-l4-bad", "staleness": 4, "local_steps": 100, "delta_norm": 52.0, "rtt_ms": 55.0, "reason": "delta_norm > reject_threshold"},
            {"ts": now - 120, "step": 80, "effective_steps": 300, "master_version": 8, "kind": "worker_quarantined", "worker_id": "w-bad-l4", "worker_label": "spot-l4-bad", "reason": "3 consecutive rejected syncs"},
        ],
    }
    atomic_json(run_dir / "federated.json", fed_doc)

    cfg = config_values(load_config({"name": "Swarm Browser Test", "training": {"steps": 1000, "batch_size": 256, "device": "cuda"}}))
    atomic_json(
        run_dir / "manifest.json",
        {
            "schema_version": 1,
            "run_id": run_id,
            "name": "Swarm Browser Test",
            "status": "running",
            "attempt_id": "0001-swarm",
            "steps": 100,
            "total_steps": 1000,
            "last_durable_step": 100,
            "steps_per_second": 1.8,
            "training_seconds": 90.0,
            "samples_seen": 25600,
            "global_batch_size": 256,
            "metrics_catalog": cat_rev,
            "execution": {"name": "cuda-replicated-nccl", "world_size": 2, "nodes": 1, "ranks_per_node": 2, "global_batch_size": 256, "local_batch_size": 128},
            "runtime": {"device": "cuda:0", "cuda": {"name": "NVIDIA RTX A6000"}},
            "federated": fed_summary,
            "config": cfg,
        },
    )
    return run_dir, fed_doc


def _build_plain_run(runs_root: Path, run_id: str = "plain-ui-test") -> Path:
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True)
    defn = {"kind": "scalar", "source": "g_loss", "label": "Generator total", "unit": "loss"}
    defn["definition_hash"] = digest(defn)
    catalog = {"schema_version": 1, "metrics": {"loss/g_total": defn}}
    cat_rev = digest(catalog)
    atomic_json(run_dir / "metrics" / f"catalog-{cat_rev}.json", catalog)
    rows = [
        {"schema_version": 2, "event": "start", "run_id": run_id, "stream_id": "training", "stream_generation": run_id, "attempt_id": "0001-plain", "sequence": 1, "step": 0, "catalog": cat_rev, "parent_attempt_id": None, "restored_step": 0, "seconds": 0.0},
        {"schema_version": 2, "event": "train", "run_id": run_id, "stream_id": "training", "stream_generation": run_id, "attempt_id": "0001-plain", "sequence": 2, "step": 10, "catalog": cat_rev, "seconds": 1.0, "metrics": {"loss/g_total": 1.2}},
    ]
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with Projector(run_dir) as projector:
        projector.project(limit=10000)
    cfg = config_values(load_config({"name": "Plain Run", "training": {"steps": 100, "batch_size": 32, "device": "cpu"}}))
    atomic_json(
        run_dir / "manifest.json",
        {
            "schema_version": 1,
            "run_id": run_id,
            "name": "Plain Run",
            "status": "stopped",
            "attempt_id": "0001-plain",
            "steps": 10,
            "total_steps": 100,
            "metrics_catalog": cat_rev,
            "config": cfg,
        },
    )
    return run_dir


def _run_server(runs_root: Path):
    listener = bind_loopback()
    session = LocalSession(listener.getsockname()[1])
    app = create_app(runs_root, session=session, poll_seconds=0.05)
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
    thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise AssertionError("ASGI server did not start")
        time.sleep(0.01)
    return server, thread, listener, session


def test_federated_swarm_section_roster_filter_markers_and_live_sse(tmp_path):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    run_dir, fed_doc = _build_federated_run(runs_root)

    server, thread, listener, session = _run_server(runs_root)
    page_errors: list[str] = []
    console_errors: list[str] = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1400, "height": 960})
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

            # 1. Multi-run dashboard renders swarm topology and effective progress/speed
            page.goto(session.origin + "/", wait_until="networkidle")
            row = page.locator("tr.run-row[data-id='swarm-ui-test']")
            row.wait_for(state="visible")
            row_text = row.inner_text()
            assert "4 GPUs · 3 islands (swarm)" in row_text
            assert "400 / 1,000 eff" in row_text
            assert "5.4 eff/s" in row_text

            # 2. Run detail page loads Swarm Observatory section, KPIs, and markers
            page.goto(f"{session.origin}/runs/swarm-ui-test", wait_until="networkidle")
            page.locator("#swarm:not([hidden])").wait_for(state="visible")
            page.locator(".swarm-roster-table tbody tr").first.wait_for(state="visible")
            page.locator("#charts .chart-card canvas").first.wait_for(state="visible")

            assert page.locator("#step").inner_text().strip() == "400"
            assert "Master step 100" in page.locator("#total-steps").inner_text()
            assert "3.00×" in page.locator("#steps-rate-note").inner_text()
            assert "4 GPUs · 3 islands (swarm)" in page.locator("#run-topology-pill").inner_text()
            assert "quarantined" in page.locator("#health-alerts-list").inner_text().lower()
            assert page.locator("#jump-swarm").is_visible()
            assert page.locator("#preset-swarm").is_visible()
            assert page.locator("#swarm-markers-control").is_visible()
            swarm_text = page.locator("#swarm").inner_text()
            assert "quic://127.0.0.1:49100" in swarm_text
            assert "QUIC" in swarm_text
            assert "GPU 99%" in swarm_text
            assert "stall 12ms" in swarm_text
            assert "8 delta" in swarm_text
            assert "saved 204.0 MB" in swarm_text

            # 3. Worker roster Active / All filter toggle + step-normalized Δ-norm threshold highlighting
            assert page.locator(".swarm-roster-table tbody tr").count() == 2
            # Healthy worker w-4090-a has raw delta_norm=8.5 over 100 local_steps -> 0.85/sqrt(step) (healthy, NOT danger/warn)
            row_a = page.locator(".swarm-roster-table tbody tr", has_text="rig-4090-a")
            assert "0.85" in row_a.inner_text()
            assert "raw 8.500" in row_a.inner_text()
            assert row_a.locator(".swarm-norm-danger, .swarm-norm-warn").count() == 0
            # Soft-clipping worker w-4090-b has raw delta_norm=21.0 over 100 steps -> 2.100 >= soft 2.0 (warn, NOT danger)
            row_b = page.locator(".swarm-roster-table tbody tr", has_text="rig-4090-b")
            assert row_b.locator(".swarm-norm-warn").inner_text().strip() == "2.100"
            assert row_b.locator(".swarm-norm-danger").count() == 0
            page.locator(".swarm-filter-btn", has_text="All (3)").click()
            assert page.locator(".swarm-roster-table tbody tr").count() == 3
            assert "3 consecutive rejected syncs" in page.locator(".swarm-roster-table").inner_text()
            # Quarantined outlier w-bad-l4 has raw delta_norm=52.0 over 100 steps -> 5.200 >= reject 3.4 (danger)
            row_bad = page.locator(".swarm-roster-table tbody tr", has_text="spot-l4-bad")
            assert row_bad.locator(".swarm-norm-danger").inner_text().strip() == "5.200"
            page.locator(".swarm-filter-btn", has_text="Active (2)").click()
            assert page.locator(".swarm-roster-table tbody tr").count() == 2

            # 4. Both inline Swarm ECharts canvases render visibly
            canvases = page.locator("#swarm .swarm-chart-canvas canvas")
            assert canvases.count() == 2
            for idx in range(2):
                box = canvases.nth(idx).bounding_box()
                assert box is not None and box["width"] > 200 and box["height"] > 150

            # 5. Swarm markers selector (churn -> all -> off) + Swarm preset button
            markers_select = page.locator("#swarm-markers")
            assert markers_select.input_value() == "churn"
            markers_select.select_option("all")
            markers_select.select_option("off")
            markers_select.select_option("churn")

            page.locator("#preset-swarm").click()
            expect(page.locator("#charts .chart-card")).to_have_count(8, timeout=5000)

            # 6. Live SSE 'federated' event updates phase, effective steps, and worker roster in place
            updated = json.loads(json.dumps(fed_doc))
            updated["phase"] = "cooldown"
            updated["summary"]["phase"] = "cooldown"
            updated["summary"]["effective_steps"] = 620
            updated["workers"].append(
                {
                    **updated["workers"][0],
                    "worker_id": "w-h100-live",
                    "label": "h100-live-join",
                    "gpu_name": "NVIDIA H100",
                    "state": "training",
                    "last_seen_at": time.time(),
                }
            )
            atomic_json(run_dir / "federated.json", updated)

            page.locator("#swarm .swarm-phase-pill[data-phase='cooldown']").wait_for(
                state="visible", timeout=5000
            )
            expect(page.locator("#step")).to_have_text("620", timeout=5000)
            expect(page.locator(".swarm-roster-table tbody tr")).to_have_count(3, timeout=5000)
            assert "h100-live-join" in page.locator(".swarm-roster-table").inner_text()

            # Neither the old canvas size nor the worker table should widen
            # the page while the charts resize to the new viewport.
            for width in (768, 390):
                page.set_viewport_size({"width": width, "height": 844})
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                # Live updates replace the roster. Measure the attached table
                # and its viewport together after the canvas resize callback.
                page.wait_for_function("""() => {
                    const roster = document.querySelector('.swarm-roster-scroll');
                    const charts = [...document.querySelectorAll('.chart-canvas canvas')];
                    return roster?.clientWidth > 0 && roster.scrollWidth > roster.clientWidth &&
                        charts.length > 0 && charts.every(canvas =>
                            canvas.clientWidth <= canvas.closest('.chart-canvas').clientWidth);
                }""", timeout=5000)
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()

    assert page_errors == []
    assert console_errors == []


def test_non_federated_run_hides_swarm_section_and_controls(tmp_path):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    _build_plain_run(runs_root)

    server, thread, listener, session = _run_server(runs_root)
    page_errors: list[str] = []
    bad_responses: list[tuple[int, str]] = []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on("response", lambda resp: bad_responses.append((resp.status, resp.url)) if resp.status >= 400 else None)

            page.goto(f"{session.origin}/runs/plain-ui-test", wait_until="networkidle")
            page.locator("#charts .chart-card canvas").first.wait_for(state="visible")

            assert page.locator("#swarm").is_hidden()
            assert page.locator("#jump-swarm").is_hidden()
            assert page.locator("#preset-swarm").is_hidden()
            assert page.locator("#swarm-markers-control").is_hidden()
            assert page.locator("#step").inner_text().strip() == "10"

            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        listener.close()

    assert page_errors == []
    assert bad_responses == []
