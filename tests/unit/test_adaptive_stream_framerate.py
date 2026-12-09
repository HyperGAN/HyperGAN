"""Unit and controller integration tests for adaptive frame-rate metric cadence and stream pacing."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hypergan.config import fingerprint, resolve_config
from hypergan.metrics import DEFAULT_METRICS, metric_catalog, select_metrics
from hypergan.model_file import lower
from hypergan.run_controller import CompletedUpdate, ExecutionInfo, run_train
from hypergan.run_events import read_event_page
from hypergan.run_state import validate_event_boundary
from hypergan.stream_cadence import (
    DEFAULT_METRIC_TARGET_FPS,
    MAX_BATCH_BYTES,
    AdaptiveMetricCadence,
    AdaptiveStreamPacer,
    PreviewCadence,
    build_frame_batch,
    resolve_metric_cadence_mode,
)
from hypergan.summary import read_summary_json


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, dt: float) -> float:
        self.now += float(dt)
        return self.now


def test_auto_previews_follow_measured_training_time_across_speed_changes():
    cadence = PreviewCadence('auto')
    durations = [0.125] * 80 + [1.0] * 10 + [8.0] * 2
    samples = [step for step, seconds in enumerate(durations, 1) if cadence.due(step, seconds)]
    assert samples == [40, 80, 85, 90, 91, 92]


def test_adaptive_metric_cadence_fast_burst_throttles_to_target_fps():
    clock = FakeClock()
    cadence = AdaptiveMetricCadence(mode='adaptive', target_fps=2.0, warmup_steps=10, clock=clock)
    published_steps = []
    emitted_steps = []
    # Simulate 500 steps/s (2ms per step) for 5 seconds = 2,500 steps.
    total_steps = 2500
    step_dt = 0.002
    for step in range(1, total_steps + 1):
        clock.advance(step_dt)
        decision = cadence.observe_and_decide(step, step_dt, total_steps=total_steps)
        if decision.publish_metrics:
            published_steps.append(step)
        if decision.emit_train_event:
            emitted_steps.append(step)

    # First and final steps are non-droppable.
    assert published_steps[0] == 1
    assert published_steps[-1] == total_steps
    # At 2 Hz over 5 seconds -> ~10-12 published updates (not 250 or 2500).
    assert 8 <= len(published_steps) <= 15, published_steps
    # Effective stride scaled up near 500 / 2 = 250.
    assert 180 <= cadence.effective_every_steps <= 320
    # Empty cadence rows suppressed after 10-step warmup.
    assert len(emitted_steps) <= len(published_steps) + 10
    assert cadence.suppressed_empty_count > 2400


def test_adaptive_metric_cadence_slow_steps_publish_every_step():
    clock = FakeClock()
    cadence = AdaptiveMetricCadence(mode='adaptive', target_fps=2.0, warmup_steps=10, clock=clock)
    published_steps = []
    # Simulate slow model: 0.25 steps/s (4 seconds per step) for 15 steps.
    for step in range(1, 16):
        clock.advance(4.0)
        decision = cadence.observe_and_decide(step, 4.0, total_steps=100)
        if decision.publish_metrics:
            published_steps.append(step)

    # Every single step must publish immediately (zero starvation).
    assert published_steps == list(range(1, 16))
    assert cadence.effective_every_steps == 1
    assert cadence.suppressed_empty_count == 0


def test_adaptive_metric_cadence_adapts_dynamically_across_midrun_rate_changes():
    clock = FakeClock()
    cadence = AdaptiveMetricCadence(mode='adaptive', target_fps=2.0, warmup_steps=10, clock=clock)

    # Phase 1: Fast (400 steps/s, 2.5ms/step) for 3 seconds = 1200 steps.
    phase1_pub = []
    step = 0
    for _ in range(1200):
        step += 1
        clock.advance(0.0025)
        dec = cadence.observe_and_decide(step, 0.0025, total_steps=5000)
        if dec.publish_metrics:
            phase1_pub.append(step)
    assert 5 <= len(phase1_pub) <= 9
    assert cadence.effective_every_steps >= 150

    # Phase 2: Sudden heavy load drops speed 800x -> 0.5 steps/s (2.0s/step) for 6 steps.
    # Must NOT wait 200 steps (400s)! Wall-clock deadline triggers immediately on the first slow step.
    phase2_pub = []
    for _ in range(6):
        step += 1
        clock.advance(2.0)
        dec = cadence.observe_and_decide(step, 2.0, total_steps=5000)
        if dec.publish_metrics:
            phase2_pub.append(step)
    assert len(phase2_pub) == 6
    assert cadence.effective_every_steps == 1

    # Phase 3: Load clears -> speed spikes to 1000 steps/s (1ms/step) for 3 seconds = 3000 steps.
    # Min-interval prevents a burst flood while EWMA ramps stride back up near 500.
    phase3_pub = []
    for _ in range(3000):
        step += 1
        clock.advance(0.001)
        dec = cadence.observe_and_decide(step, 0.001, total_steps=5000)
        if dec.publish_metrics:
            phase3_pub.append(step)
    assert 4 <= len(phase3_pub) <= 9, phase3_pub
    assert 350 <= cadence.effective_every_steps <= 650


def test_adaptive_metric_cadence_fixed_mode_and_config_validation():
    # Default config resolves to adaptive automatically without altering DEFAULT_METRICS.
    default_cfg = resolve_config({})
    assert default_cfg['metrics']['every_steps'] == DEFAULT_METRICS['every_steps'] == 10
    assert resolve_metric_cadence_mode(default_cfg['metrics']) == 'adaptive'

    # Explicit non-default every_steps stays fixed-stride for deterministic workflows/tests.
    explicit_fixed = resolve_config({'metrics': {'every_steps': 2}})
    assert resolve_metric_cadence_mode(explicit_fixed['metrics']) == 'fixed'

    # Explicit adaptive + target_fps validates and preserves numerical fingerprint invariance.
    adaptive_cfg = resolve_config({'metrics': {'cadence': 'adaptive', 'target_fps': 4.5}})
    assert resolve_metric_cadence_mode(adaptive_cfg['metrics']) == 'adaptive'
    assert adaptive_cfg['metrics']['target_fps'] == 4.5
    assert fingerprint(adaptive_cfg) == fingerprint(default_cfg)

    # Explicit fixed cadence at every_steps=10 works too.
    fixed10 = resolve_config({'metrics': {'cadence': 'fixed', 'every_steps': 10}})
    assert resolve_metric_cadence_mode(fixed10['metrics']) == 'fixed'

    # Lowering [metrics] table preserves cadence & target_fps.
    lowered = lower({
        'name': 'cadence-check',
        'generator': {'network': 'reference.hndl', 'input_shape': ['B', 4], 'output_shape': ['B', 2]},
        'discriminator': {'network': 'reference.hndl', 'input_shape': ['B', 2], 'output_shape': ['B', 1]},
        'metrics': {'cadence': 'adaptive', 'target_fps': 3.0},
    })
    assert lowered['metrics']['cadence'] == 'adaptive'
    assert lowered['metrics']['target_fps'] == 3.0

    # Invalid cadence / target_fps fail structurally.
    for bad in (
        {'cadence': 'turbo'},
        {'target_fps': 0},
        {'target_fps': -1.0},
        {'target_fps': 100.0},
        {'target_fps': float('nan')},
        {'target_fps': True},
        {'cadence': 'fixed', 'target_fps': 2.0},
    ):
        with pytest.raises(ValueError):
            resolve_config({'metrics': bad})

    # Fixed mode publishes strictly on step % every_steps == 0 and keeps every train event.
    clock = FakeClock()
    fixed = AdaptiveMetricCadence(mode='fixed', every_steps=3, clock=clock)
    pubs = []
    emits = []
    for s in range(1, 10):
        clock.advance(0.001)
        d = fixed.observe_and_decide(s, 0.001, total_steps=9, force=(s == 9))
        if d.publish_metrics:
            pubs.append(s)
        if d.emit_train_event:
            emits.append(s)
    assert pubs == [3, 6, 9]
    assert emits == list(range(1, 10))


def test_select_metrics_publish_now_override():
    cfg = resolve_config({})
    cat = metric_catalog(cfg)
    row = {'d_loss': 1.0, 'g_loss': 2.0}
    # Default uses every_steps=10 -> step 3 is skipped.
    assert select_metrics(cfg, cat, row, 3, 0.1)[2] == 'cadence'
    # Explicit publish_now=True samples step 3; publish_now=False skips step 10.
    vals, _, mode = select_metrics(cfg, cat, row, 3, 0.1, publish_now=True)
    assert mode == 'sampled' and vals['loss/g_total'] == 2.0
    assert select_metrics(cfg, cat, row, 10, 0.1, publish_now=False) == ({}, {}, 'cadence')


def test_adaptive_stream_pacer_immediate_when_idle_backs_off_under_load_and_recovers():
    clock = FakeClock()
    pacer = AdaptiveStreamPacer(target_fps=8.0, min_fps=1.0, max_fps=10.0, clock=clock)

    # First frame delivers immediately with zero delay.
    assert pacer.wait_seconds() == 0.0
    pacer.record_tick(frames_covered=1, payload_bytes=512, send_seconds=0.001, lag_frames=0)
    assert pacer.current_fps == 8.0

    # Immediate next frame waits ~1/8s; after idle period (>1/8s) waits 0.0s.
    assert 0.12 <= pacer.wait_seconds() <= 0.13
    clock.advance(0.5)
    assert pacer.wait_seconds() == 0.0

    # Congestion (slow sends / high lag / near-full batch) backs FPS down toward min_fps.
    for _ in range(12):
        clock.advance(pacer.frame_interval)
        pacer.record_tick(
            frames_covered=500,
            payload_bytes=int(MAX_BATCH_BYTES * 0.95),
            send_seconds=0.2,
            lag_frames=1000,
        )
    assert pacer.current_fps < 3.0
    assert pacer.current_fps >= 1.0

    # Once caught up and fast, FPS smoothly recovers back toward target_fps.
    low_fps = pacer.current_fps
    for _ in range(25):
        clock.advance(pacer.frame_interval)
        pacer.record_tick(frames_covered=2, payload_bytes=1024, send_seconds=0.001, lag_frames=0)
    assert pacer.current_fps > low_fps
    assert pacer.current_fps == pytest.approx(8.0)


def test_build_frame_batch_collapses_empties_filters_series_and_bounds_bytes():
    map_rev = 'a' * 64
    def_hash = 'b' * 64
    raw_frames = []
    raw_cursors = []
    for seq in range(1, 201):
        emissions = []
        if seq % 10 == 0:
            for idx, metric in enumerate(('loss/g_total', 'loss/d_total', 'critic/margin')):
                emissions.append({
                    'id': f'{seq:032x}{idx:032x}',
                    'key': [metric, 'att-1', seq],
                    'definition_hash': def_hash,
                    'value': float(seq + idx),
                })
        raw_frames.append({
            'schema_version': 1,
            'map_revision': map_rev,
            'projection_sequence': seq,
            'source_cursor': 'sc',
            'source': {
                'run_id': 'run-1', 'stream_id': 'training', 'stream_generation': 'run-1',
                'attempt_id': 'att-1', 'sequence': seq,
            },
            'emissions': emissions,
        })
        raw_cursors.append(f'cur-{seq}')

    # Filter to only loss/g_total: 180 empty frames collapse, 20 sampled frames keep 1 emission each.
    batch, consumed, last_cursor, end_seq = build_frame_batch(
        'projection:' + map_rev,
        raw_frames,
        raw_cursors,
        selected_series={'loss/g_total'},
        max_bytes=65536,
    )
    assert consumed == 200
    assert last_cursor == 'cur-200'
    assert batch['start_sequence'] == 1
    assert batch['end_sequence'] == 200 == end_seq
    assert batch['frames_count'] == 200
    assert batch['latest_step'] == 200
    assert len(batch['frames']) == 20
    assert all(len(f['emissions']) == 1 and f['emissions'][0]['key'][0] == 'loss/g_total' for f in batch['frames'])

    # Tight byte cap stops cleanly at a frame boundary and guarantees forward progress.
    tight, tight_consumed, tight_cursor, tight_end = build_frame_batch(
        'projection:' + map_rev,
        raw_frames,
        raw_cursors,
        selected_series={'loss/g_total', 'loss/d_total', 'critic/margin'},
        max_bytes=6000,
    )
    assert 1 <= tight_consumed < 200
    assert tight_cursor == f'cur-{tight_consumed}'
    assert tight['end_sequence'] == tight_end == tight_consumed


def test_run_train_adaptive_cadence_fast_run_compact_journal_and_durable_checkpoints(tmp_path, monkeypatch):
    """End-to-end controller run: 300 fast steps -> compact events.jsonl, valid checkpoints, final step & summary."""
    import hypergan.run_controller as controller_mod

    summary_calls = []
    real_write_summary = controller_mod.write_summary_json

    def tracked_summary(*args, **kwargs):
        summary_calls.append(kwargs.get('metrics'))
        return real_write_summary(*args, **kwargs)

    monkeypatch.setattr(controller_mod, 'write_summary_json', tracked_summary)

    class FastExecution:
        inference_available = False

        def __init__(self, config):
            self.config = config
            self.step = 0

        def environment(self):
            return {'runtime': {'device': 'cpu'}, 'source': {'hypergan_commit': 'test'}}

        def start(self):
            return ExecutionInfo(step=0, data_identity={'kind': 'fake'}, recovery_reasons=[], checkpoint_metadata={'step': 0})

        def update(self):
            self.step += 1
            return CompletedUpdate(
                step=self.step,
                metrics={
                    'd_loss': 1.0 / (self.step + 1),
                    'g_loss': 2.0 / (self.step + 1),
                    'd_adversarial': 0.5,
                    'g_adversarial': 0.5,
                    'd_adversarial_weighted': 0.5,
                    'g_adversarial_weighted': 0.5,
                    'gradient_penalty': 0.1,
                    'prior_loss': 0.05,
                    'lr_scale': 1.0,
                    'objectives': [],
                },
            )

        def checkpoint(self, run_dir, metadata):
            ckpt_dir = Path(run_dir) / 'checkpoints' / f'step-{self.step:07d}'
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            info = dict(metadata, step=self.step, config_sha256=fingerprint(self.config))
            (ckpt_dir / 'manifest.json').write_text(json.dumps(info), encoding='utf-8')
            return ckpt_dir

        def observe(self, callback, event):
            callback(event)

        def shutdown(self):
            pass

    cfg_path = tmp_path / 'config.toml'
    cfg_path.write_text(
        'name = "fast-adaptive"\n[training]\nsteps = 300\nbatch_size = 16\ndevice = "cpu"\n',
        encoding='utf-8',
    )
    run_dir = tmp_path / 'run'
    result = run_train(
        cfg_path,
        run_dir,
        checkpoint_every=150,
        execution_factory=FastExecution,
    )

    assert result['status'] == 'complete'
    assert result['steps'] == 300
    assert result['metric_cadence']['mode'] == 'adaptive'
    assert result['metric_cadence']['target_fps'] == DEFAULT_METRIC_TARGET_FPS
    assert result['metric_cadence']['suppressed_empty_count'] > 200

    # Events log is contiguous, compact (far fewer than 300 train rows), and preserves first + final + checkpoints.
    page = read_event_page(run_dir, limit=1000)
    events = page['events']
    assert [e['sequence'] for e in events] == list(range(1, len(events) + 1))
    train_events = [e for e in events if e['event'] == 'train']
    sampled_steps = [e['step'] for e in train_events if e.get('metrics')]
    assert len(train_events) < 60
    assert sampled_steps[0] == 1
    assert sampled_steps[-1] == 300

    # Checkpoints retain valid durable event boundaries even when intermediate empty train rows were omitted.
    ckpt_events = [e for e in events if e['event'] == 'checkpoint']
    assert [e['step'] for e in ckpt_events] == [0, 150, 300]
    for step_num in (0, 150, 300):
        ckpt_manifest = json.loads((run_dir / 'checkpoints' / f'step-{step_num:07d}' / 'manifest.json').read_text())
        validate_event_boundary(run_dir, ckpt_manifest)

    # Final summary.json has latest step and final metrics, and write_summary_json was bounded.
    summary = read_summary_json(run_dir)
    assert summary['step'] == 300
    assert summary['latest']['loss/g_total'] == pytest.approx(2.0 / 301)
    assert len(summary_calls) <= 15
