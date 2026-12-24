"""Tests for auto-trimming storage defaults: GB-scaled checkpoints, budget-aware
metric/preview cadence, and smart-culling GC compaction."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import hypergan as hg
from hypergan import cli
from hypergan.checkpoints import (
    _thin_milestone_eviction_order,
    prune_checkpoints,
    prune_checkpoints_all,
)
from hypergan.config import fingerprint, resolve_config
from hypergan.inspection import (
    DEFAULT_GC_DENSE_TAIL,
    DEFAULT_GC_MAX_EVENTS,
    _thin_event_indices,
    compact_events,
    gc_run,
)
from hypergan.model_file import DEFAULT_CHECKPOINT_POLICY, lower, normalize_checkpoint_policy
from hypergan.run_state import run_lock
from hypergan.stream_cadence import (
    DEFAULT_METRIC_MAX_POINTS,
    DEFAULT_PREVIEW_BACKOFF_WINDOW,
    MAX_PREVIEW_AUTO_INTERVAL,
    AdaptiveMetricCadence,
    PreviewCadence,
    resolve_metric_cadence_mode,
)


class _FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += float(dt)
        return self.now


def _make_sized_ckpt(
    run_dir: Path,
    attempt: str,
    step: int,
    size_bytes: int,
    *,
    suffix: str | None = None,
) -> Path:
    ckpt_dir = run_dir / "checkpoints" / f"{attempt}-step-{step:08d}-{suffix or format(step, '012x')}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"run_id": "run-gb", "attempt_id": attempt, "step": step}
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    (ckpt_dir / "manifest.json").write_bytes(manifest_bytes)
    payload_len = max(1, size_bytes - len(manifest_bytes))
    (ckpt_dir / "state.pt").write_bytes(b"\0" * payload_len)
    return ckpt_dir


def _write_run_manifest(run_dir: Path, *, attempt: str = "0001-a", policy: dict | None = None, checkpoint_path: Path | None = None):
    manifest: dict = {
        "run_id": "run-gb",
        "attempt_id": attempt,
        "status": "complete",
        "config": {"checkpoints": policy if policy is not None else {}},
    }
    if checkpoint_path is not None:
        manifest["checkpoint_path"] = str(checkpoint_path)
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    att_dir = run_dir / "attempts" / attempt
    att_dir.mkdir(parents=True, exist_ok=True)
    (att_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _point_latest(run_dir: Path, ckpt_dir: Path, step: int):
    (run_dir / "checkpoints" / "latest.json").write_text(
        json.dumps({"schema_version": 1, "checkpoint": ckpt_dir.name, "step": step}),
        encoding="utf-8",
    )


def _add_eval(run_dir: Path, step: int, value: float, *, metric_id: str = "fid50k_train", status: str = "complete"):
    ed = run_dir / "metrics" / "evaluations" / f"eval-{step:08d}"
    ed.mkdir(parents=True, exist_ok=True)
    receipt = {
        "status": status,
        "metric_id": metric_id,
        "source_step": step,
        "result": {"value": value, "step": step},
    }
    (ed / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")


# --------------------------------------------------------------------------- 1. GB-scaled checkpoints


def test_normalize_checkpoint_policy_max_gb_defaults_and_validation():
    default_pol = normalize_checkpoint_policy(None)
    assert default_pol["max_gb"] == DEFAULT_CHECKPOINT_POLICY["max_gb"] == 4.0

    for disable_val in (None, False, 0, 0.0):
        assert normalize_checkpoint_policy({"max_gb": disable_val})["max_gb"] is None

    assert normalize_checkpoint_policy({"max_gb": 2})["max_gb"] == 2.0
    assert normalize_checkpoint_policy({"max_gb": 0.5})["max_gb"] == 0.5
    assert normalize_checkpoint_policy({"latest_only": True})["max_gb"] is None

    for bad in (-1, -0.5, True, float("nan"), float("inf"), "4gb"):
        with pytest.raises(ValueError, match="max_gb"):
            normalize_checkpoint_policy({"max_gb": bad})

    # Observation-only: changing max_gb never alters the numerical fingerprint.
    base = resolve_config({})
    capped = resolve_config({"checkpoints": {"max_gb": 1.5}})
    assert capped["checkpoints"]["max_gb"] == 1.5
    assert fingerprint(capped) == fingerprint(base)

    lowered = lower({
        "name": "gb-check",
        "generator": {"network": "reference.hndl", "input_shape": ["B", 4], "output_shape": ["B", 2]},
        "discriminator": {"network": "reference.hndl", "input_shape": ["B", 2], "output_shape": ["B", 1]},
        "checkpoints": {"max_gb": 2.5},
    })
    assert lowered["checkpoints"]["max_gb"] == 2.5


def test_thin_milestone_eviction_order_halves_density_evenly():
    milestones = [{"step": s} for s in range(1000, 9000, 1000)]
    order = [c["step"] for c in _thin_milestone_eviction_order(milestones)]
    # First halving pass drops interior odd indices 2000, 4000, 6000 -> surviving [1000, 3000, 5000, 7000, 8000]
    assert order[:3] == [2000, 4000, 6000]
    # Newest milestone survives longest
    assert order[-1] == 8000
    assert sorted(order) == [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]


def test_max_gb_evicts_by_priority_and_preserves_safety_invariants(tmp_path):
    run_dir = tmp_path / "run"
    unit = 1024 * 1024  # 1 MiB per checkpoint
    # Create checkpoints:
    # step 0 (step_zero)
    # steps 1000, 2000, 3000, 4000, 5000 (milestones; 2000 is best #2, 4000 is best #1, 3000 is running eval)
    # steps 5500, 6000 (keep_last; 6000 is latest)
    steps = [0, 1000, 2000, 3000, 4000, 5000, 5500, 6000]
    ckpts = {s: _make_sized_ckpt(run_dir, "0001-a", s, unit) for s in steps}
    _point_latest(run_dir, ckpts[6000], 6000)

    _add_eval(run_dir, 4000, 5.0)  # best #1
    _add_eval(run_dir, 2000, 8.0)  # best #2
    _add_eval(run_dir, 3000, 99.0, status="running")  # active_evaluation (hard-protected)

    policy = {
        "keep_last": 2,
        "keep_every": 1000,
        "keep_best": {"metric": "fid50k_train", "mode": "min", "count": 2},
        "max_gb": 5 * unit / (1024 ** 3),  # budget for 5 checkpoints (currently 8)
    }
    _write_run_manifest(run_dir, policy=policy, checkpoint_path=ckpts[6000])

    # Dry run: must drop 3 lowest-priority checkpoints: step 0 first, then milestones 1000 and 5000.
    dry = prune_checkpoints(run_dir, dry_run=True)
    deleted_steps = sorted(item["step"] for item in dry["deleted"])
    retained_steps = sorted(item["step"] for item in dry["retained"])
    assert deleted_steps == [0, 1000, 5000]
    assert retained_steps == [2000, 3000, 4000, 5500, 6000]

    # Tighter budget (3 checkpoints): must drop keep_last 5500, then best #2 (2000),
    # preserving latest (6000), active_evaluation (3000), and best #1 (4000)!
    tight = prune_checkpoints(run_dir, dry_run=True, max_gb=3 * unit / (1024 ** 3))
    assert sorted(item["step"] for item in tight["retained"]) == [3000, 4000, 6000]

    # Impossible budget (0.5 checkpoint): hard invariants latest (6000) and active_evaluation (3000) survive!
    tiny = prune_checkpoints(run_dir, dry_run=True, max_gb=(unit // 2) / (1024 ** 3))
    assert sorted(item["step"] for item in tiny["retained"]) == [3000, 6000]


def test_checkpoints_prune_all_and_max_gb_cli(tmp_path, monkeypatch, capsys):
    ws = tmp_path / "ws"
    runs = ws / "runs"
    unit = 1024 * 1024

    r1 = runs / "run1"
    for s in (0, 1000, 2000, 3000):
        last = _make_sized_ckpt(r1, "0001-a", s, unit)
    _point_latest(r1, last, 3000)
    _write_run_manifest(r1, policy={"keep_last": 3, "keep_every": 1000, "keep_best": None}, checkpoint_path=last)

    r2 = runs / "run2"
    for s in (0, 1000, 2000):
        last2 = _make_sized_ckpt(r2, "0001-a", s, unit)
    _point_latest(r2, last2, 2000)
    _write_run_manifest(r2, policy={"keep_last": 3, "keep_every": 1000, "keep_best": None}, checkpoint_path=last2)

    # Without workspace and without root, prune --all fails clearly.
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="needs a workspace"):
        prune_checkpoints_all(root=None, cwd=empty)

    # With explicit runs root and --max-gb allowing 2 checkpoints per run, locks are respected.
    max_gb_2 = 2 * unit / (1024 ** 3)
    with run_lock(r2):
        rc = cli.main(["checkpoints", "prune", "--all", str(runs), "--max-gb", str(max_gb_2), "--json"])
    assert rc in (0, None)
    payload = json.loads(capsys.readouterr().out)
    assert payload["deleted_count"] == 2
    assert len(payload["skipped"]) == 1 and payload["skipped"][0]["reason"] == "locked"
    assert sorted(p.name for p in (r1 / "checkpoints").iterdir() if p.is_dir()) == [
        "0001-a-step-00002000-0000000007d0",
        "0001-a-step-00003000-000000000bb8",
    ]


# --------------------------------------------------------------------------- 2. Budget-aware metric & preview cadence


def test_adaptive_metric_cadence_caps_slow_100k_run_near_max_points():
    clock = _FakeClock()
    cadence = AdaptiveMetricCadence(mode="adaptive", target_fps=2.0, max_points=DEFAULT_METRIC_MAX_POINTS, clock=clock)
    published_steps = []
    total_steps = 100_000
    step_dt = 0.8  # ~1.25 steps/s — previously logged ALL 100,000 steps!
    for step in range(1, total_steps + 1):
        clock.advance(step_dt)
        dec = cadence.observe_and_decide(step, step_dt, total_steps=total_steps)
        if dec.publish_metrics:
            published_steps.append(step)

    # Dense early startup preserved (steps 1..100).
    assert published_steps[:100] == list(range(1, 101))
    # Final step always published.
    assert published_steps[-1] == total_steps
    # Total published is tightly bounded near 2,000 (~50x smaller than 100,000).
    assert 1500 <= len(published_steps) <= 2200
    assert cadence.suppressed_empty_count > 97_000
    assert cadence.snapshot()["max_points"] == DEFAULT_METRIC_MAX_POINTS


def test_adaptive_metric_cadence_max_points_unlimited_and_config_validation():
    # max_points=0 / False / None restores full every-step slow logging (debug mode).
    clock = _FakeClock()
    cadence = AdaptiveMetricCadence(mode="adaptive", target_fps=2.0, max_points=0, clock=clock)
    pubs = []
    for step in range(1, 501):
        clock.advance(1.0)
        if cadence.observe_and_decide(step, 1.0, total_steps=100_000).publish_metrics:
            pubs.append(step)
    assert len(pubs) == 500

    # Config & model-file lowering validation + fingerprint invariance.
    default_cfg = resolve_config({})
    budget_cfg = resolve_config({"metrics": {"max_points": 500}})
    assert resolve_metric_cadence_mode(budget_cfg["metrics"]) == "adaptive"
    assert budget_cfg["metrics"]["max_points"] == 500
    assert fingerprint(budget_cfg) == fingerprint(default_cfg)

    lowered = lower({
        "name": "budget-check",
        "generator": {"network": "reference.hndl", "input_shape": ["B", 4], "output_shape": ["B", 2]},
        "discriminator": {"network": "reference.hndl", "input_shape": ["B", 2], "output_shape": ["B", 1]},
        "metrics": {"max_points": 1000},
    })
    assert lowered["metrics"]["max_points"] == 1000

    for bad in (
        {"max_points": -10},
        {"max_points": True},
        {"max_points": 1.5},
        {"cadence": "fixed", "max_points": 500},
    ):
        with pytest.raises(ValueError):
            resolve_config({"metrics": bad})


def test_preview_cadence_auto_backs_off_progressively_over_long_runs():
    cadence = PreviewCadence("auto")
    # First 32 previews fire every 5s.
    first_32_steps = []
    for step in range(1, 500):
        if cadence.due(step, 1.0):
            first_32_steps.append(step)
            if len(first_32_steps) == DEFAULT_PREVIEW_BACKOFF_WINDOW:
                break
    assert first_32_steps == [5 * i for i in range(1, DEFAULT_PREVIEW_BACKOFF_WINDOW + 1)]
    assert cadence.current_interval == 10.0

    # Simulate a 15-hour run (54,000s at 1s/step): ~300 previews instead of 10,800!
    long_cadence = PreviewCadence("auto")
    total_previews = sum(1 for step in range(1, 54_001) if long_cadence.due(step, 1.0))
    assert 250 <= total_previews <= 400
    assert long_cadence.current_interval == MAX_PREVIEW_AUTO_INTERVAL

    # Resume inherits published count so backoff doesn't reset to 5s.
    resumed = PreviewCadence("auto", initial_published=DEFAULT_PREVIEW_BACKOFF_WINDOW * 2)
    assert resumed.current_interval == 20.0


# --------------------------------------------------------------------------- 3. Smart-culling GC


def test_smart_culling_gc_thins_train_events_and_prunes_orphan_previews(tmp_path):
    run_dir = tmp_path / "runs" / "bloated"
    run_dir.mkdir(parents=True)
    run_id = "ab" * 16
    (run_dir / "manifest.json").write_text(
        json.dumps({"run_id": run_id, "attempt_id": "0001", "status": "complete"}),
        encoding="utf-8",
    )
    # Pin step 1234 via checkpoint and step 2345 via evaluation.
    _make_sized_ckpt(run_dir, "0001", 1234, 128)
    _add_eval(run_dir, 2345, 12.3)

    # Preview index retains only sequences 1 and 50 (simulating pruned preview PNGs).
    (run_dir / "previews").mkdir()
    (run_dir / "previews" / "index.json").write_text(
        json.dumps({
            "schema_version": 1,
            "previews": [
                {"identity": {"sample_sequence": 1}},
                {"identity": {"sample_sequence": 50}},
            ],
        }),
        encoding="utf-8",
    )

    # Write 5,000 dense train events + 50 preview + 50 preview-metric events.
    events_path = run_dir / "events.jsonl"
    seq = 0
    with events_path.open("w", encoding="utf-8") as f:
        for step in range(1, 5001):
            seq += 1
            f.write(json.dumps({
                "event": "train", "run_id": run_id, "attempt_id": "0001",
                "sequence": seq, "step": step, "metrics": {"loss/g_total": 1.0 / step},
            }) + "\n")
            if step % 100 == 0:
                pseq = step // 100
                seq += 1
                f.write(json.dumps({
                    "event": "preview", "run_id": run_id, "attempt_id": "0001",
                    "sequence": seq, "step": step,
                    "preview": {"identity": {"sample_sequence": pseq}},
                }) + "\n")
                seq += 1
                f.write(json.dumps({
                    "event": "metric", "run_id": run_id, "attempt_id": "0001",
                    "sequence": seq, "step": step, "source": "preview",
                    "preview_identity": {"sample_sequence": pseq},
                    "metrics": {"diversity/ratio": 0.5},
                }) + "\n")

    dry = gc_run(str(run_dir), dry_run=True, max_events=500, cwd=tmp_path)
    real = gc_run(str(run_dir), max_events=500, cwd=tmp_path)
    assert dry["events_reclaimed"] == real["events_reclaimed"] > 0

    kept = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines()]
    # Sequences strictly contiguous 1..N.
    assert [ev["sequence"] for ev in kept] == list(range(1, len(kept) + 1))

    train_steps = [ev["step"] for ev in kept if ev["event"] == "train"]
    # First step, pinned checkpoint/eval steps, and dense tail preserved!
    assert train_steps[0] == 1
    assert 1234 in train_steps and 2345 in train_steps
    assert train_steps[-DEFAULT_GC_DENSE_TAIL:] == list(range(5001 - DEFAULT_GC_DENSE_TAIL, 5001))
    assert len(train_steps) <= 505  # 500 budget + pinned steps

    # Orphaned preview & preview-metric events pruned; retained sequences 1 and 50 survive!
    preview_seqs = [ev["preview"]["identity"]["sample_sequence"] for ev in kept if ev["event"] == "preview"]
    metric_seqs = [ev["preview_identity"]["sample_sequence"] for ev in kept if ev["event"] == "metric"]
    assert preview_seqs == [1, 50]
    assert metric_seqs == [1, 50]


def test_gc_rejects_conflicting_stride_and_max_events(tmp_path):
    with pytest.raises(ValueError, match="either stride or max_events"):
        compact_events(tmp_path, stride=10, max_events=500)
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["gc", "run", "--stride", "10", "--max-events", "500"])
    # Default GC args leave both None (enabling smart power-of-2 thinning at DEFAULT_GC_MAX_EVENTS).
    args = cli._parser().parse_args(["gc", "run"])
    assert args.stride is None and args.max_events is None
    assert DEFAULT_GC_MAX_EVENTS == 2000
    assert _thin_event_indices(100, 2000) == set(range(100))
