"""Adaptive frame-rate controllers for metric emission and SSE streaming.

Pure, torch-free timing and batching helpers shared by the training controller
(producer cadence) and the local observation server (consumer stream pacing).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

DEFAULT_METRIC_TARGET_FPS = 2.0
DEFAULT_METRIC_MAX_POINTS = 2000
DEFAULT_METRIC_DENSE_START = 100
DEFAULT_PREVIEW_TARGET_FPS = 0.2
DEFAULT_PREVIEW_BACKOFF_WINDOW = 32
MAX_PREVIEW_AUTO_INTERVAL = 300.0
MIN_TARGET_FPS = 0.1
MAX_TARGET_FPS = 30.0
DEFAULT_WARMUP_STEPS = 10
MAX_ADAPTIVE_STRIDE = 10000
DEFAULT_SUMMARY_MIN_INTERVAL = 0.5

DEFAULT_STREAM_TARGET_FPS = 6.0
MIN_STREAM_FPS = 1.0
MAX_STREAM_FPS = 10.0
MAX_BATCH_BYTES = 65536
MAX_BATCH_FRAMES = 512
MAX_CATCHUP_LAG_FRAMES = 8192

VALID_METRIC_CADENCES = ('adaptive', 'fixed')


def validate_target_fps(
    value,
    name: str = 'metrics.target_fps',
    *,
    low: float = MIN_TARGET_FPS,
    high: float = MAX_TARGET_FPS,
) -> float:
    """Validate a finite positive frame rate in updates per second."""
    if type(value) not in (int, float) or not math.isfinite(value) or not (low <= float(value) <= high):
        raise ValueError(f'{name} must be a finite number in {low}..{high}')
    return float(value)


def validate_max_points(value, name: str = 'metrics.max_points') -> int | None:
    """Validate optional per-run adaptive metric point budget (positive int, or 0/false/null for unlimited)."""
    if value is None or value is False or (type(value) is int and value == 0):
        return None
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer, 0, false, or null')
    return int(value)


def resolve_metric_cadence_mode(metrics_spec: dict, *, default_every_steps: int = 10) -> str:
    """Resolve effective producer cadence mode ('adaptive' or 'fixed').

    Explicit ``cadence`` wins. Explicit ``target_fps`` or ``max_points`` implies
    ``adaptive``. When none are set, an explicit non-default ``every_steps``
    (such as 1 or 2) keeps deterministic fixed-stride publication, while the
    default ``every_steps`` uses adaptive frame-rate cadence automatically with
    no manual tuning.
    """
    if not isinstance(metrics_spec, dict):
        return 'adaptive'
    explicit = metrics_spec.get('cadence')
    if explicit in VALID_METRIC_CADENCES:
        return explicit
    if metrics_spec.get('target_fps') is not None or metrics_spec.get('max_points') is not None:
        return 'adaptive'
    every_steps = metrics_spec.get('every_steps', default_every_steps)
    if type(every_steps) is int and every_steps != default_every_steps:
        return 'fixed'
    return 'adaptive'


class PreviewCadence:
    """Accumulate measured update time so evaluation pauses never advance the preview clock.

    In ``'auto'`` mode, previews start at ``DEFAULT_PREVIEW_TARGET_FPS`` (5s) for
    the first ``DEFAULT_PREVIEW_BACKOFF_WINDOW`` publications and then double
    their interval (capped at ``MAX_PREVIEW_AUTO_INTERVAL`` = 5 min) so long
    runs do not render thousands of throwaway grids or flood ``events.jsonl``.
    """

    def __init__(self, every, *, initial_published: int = 0):
        self.every = every
        self.elapsed = 0.0
        self.published = max(0, int(initial_published))

    @property
    def current_interval(self) -> float:
        base = 1.0 / DEFAULT_PREVIEW_TARGET_FPS
        shift = min(10, self.published // DEFAULT_PREVIEW_BACKOFF_WINDOW)
        return min(MAX_PREVIEW_AUTO_INTERVAL, base * (1 << shift))

    def due(self, step, step_seconds):
        if self.every != 'auto':
            return self.every > 0 and step % self.every == 0
        self.elapsed += step_seconds
        if self.elapsed < self.current_interval:
            return False
        self.elapsed = 0.0
        self.published += 1
        return True


@dataclass(frozen=True)
class CadenceDecision:
    """Per-step decision for metric sampling and training event emission."""

    publish_metrics: bool
    emit_train_event: bool
    effective_every_steps: int
    reason: str


class AdaptiveMetricCadence:
    """Dynamically adjusts metric publication stride to match a target frame rate.

    Uses an EWMA of per-step duration plus dual time-deadline / min-interval
    guards so that:
    - Slow runs (step rate <= target_fps) publish every step (no starvation).
    - Fast runs (step rate >> target_fps) automatically widen step stride and
      suppress redundant empty cadence rows after a brief warmup window.
    - Mid-run speed changes (load spikes, contention, recovery) adapt in <1s.
    - Non-droppable boundaries (step 1 / first step, final step, explicit force)
      always publish.
    """

    def __init__(
        self,
        *,
        mode: str = 'adaptive',
        every_steps: int = 10,
        target_fps: float = DEFAULT_METRIC_TARGET_FPS,
        max_points: int | None = DEFAULT_METRIC_MAX_POINTS,
        dense_start: int = DEFAULT_METRIC_DENSE_START,
        initial_published_count: int = 0,
        min_stride: int = 1,
        max_stride: int = MAX_ADAPTIVE_STRIDE,
        warmup_steps: int = DEFAULT_WARMUP_STEPS,
        ema_alpha: float = 0.25,
        clock=time.monotonic,
    ):
        if mode not in VALID_METRIC_CADENCES:
            raise ValueError(f'metrics.cadence must be one of {", ".join(VALID_METRIC_CADENCES)}')
        if type(every_steps) is not int or every_steps < 1:
            raise ValueError('metrics.every_steps must be a positive integer')
        self.mode = mode
        self.every_steps = every_steps
        self.target_fps = validate_target_fps(target_fps)
        self.max_points = validate_max_points(max_points)
        self.dense_start = max(0, int(dense_start))
        self.target_interval = 1.0 / self.target_fps
        self.min_interval = 0.5 / self.target_fps
        self.min_stride = max(1, int(min_stride))
        self.max_stride = max(self.min_stride, int(max_stride))
        self.warmup_steps = max(0, int(warmup_steps))
        self.ema_alpha = float(ema_alpha)
        self._clock = clock

        self.effective_every_steps = every_steps if mode == 'fixed' else max(1, min(every_steps, self.max_stride))
        self.ema_step_seconds: float | None = None
        self.steps_per_second: float | None = None
        self._attempt_steps = 0
        self._steps_since_publish = 0
        self._last_publish_time: float | None = None
        self._last_step_time: float | None = None
        self.published_count = max(0, int(initial_published_count))
        self.suppressed_empty_count = 0

    def _budget_stride(self, step: int, total_steps: int | None) -> int:
        """Minimum step spacing that keeps long runs within ``max_points``."""
        if self.max_points is None:
            return 1
        dense = min(self.dense_start, max(1, self.max_points // 4))
        if step <= dense:
            return 1
        remaining_budget = self.max_points - self.published_count
        if total_steps is not None and total_steps > step:
            if remaining_budget > 0:
                return max(1, min(self.max_stride, (total_steps - step) // remaining_budget))
        if remaining_budget <= 0:
            over = self.published_count - self.max_points
            bucket = max(1, self.max_points // 8)
            shift = min(14, (over // bucket) + 1)
            return max(1, min(self.max_stride, 1 << shift))
        return 1

    def _update_rate(self, step_seconds: float, now: float, *, floor_stride: int = 1) -> None:
        observed = float(step_seconds) if (type(step_seconds) in (int, float) and math.isfinite(step_seconds) and step_seconds >= 0) else 0.0
        if self._last_step_time is not None:
            wall_dt = max(0.0, now - self._last_step_time)
            if observed <= 0.0 and wall_dt > 0.0:
                observed = wall_dt
        self._last_step_time = now

        min_eff = max(self.min_stride, int(floor_stride))
        if observed <= 0.0:
            if self.effective_every_steps < min_eff:
                self.effective_every_steps = min_eff
            return
        if self.ema_step_seconds is None:
            self.ema_step_seconds = observed
        else:
            # Respond quickly to both speedups and slowdowns while smoothing single-step jitter.
            alpha = self.ema_alpha
            self.ema_step_seconds = alpha * observed + (1.0 - alpha) * self.ema_step_seconds
        if self.ema_step_seconds > 0.0:
            sps = 1.0 / self.ema_step_seconds
            if math.isfinite(sps):
                self.steps_per_second = sps
                desired = max(min_eff, min(self.max_stride, round(sps / self.target_fps) or 1))
                if desired <= min_eff:
                    self.effective_every_steps = min_eff
                elif (
                    self.effective_every_steps <= min_eff
                    or abs(desired - self.effective_every_steps) / max(1, self.effective_every_steps) >= 0.25
                ):
                    self.effective_every_steps = desired

    def observe_and_decide(
        self,
        step: int,
        step_seconds: float,
        *,
        total_steps: int | None = None,
        attempt_step: int | None = None,
        force: bool = False,
        has_train_metrics: bool = True,
        now: float | None = None,
    ) -> CadenceDecision:
        """Record one completed step and decide whether to publish metrics and emit a train row."""
        ts = self._clock() if now is None else float(now)
        self._attempt_steps = (self._attempt_steps + 1) if attempt_step is None else int(attempt_step)
        self._steps_since_publish += 1
        budget_stride = self._budget_stride(step, total_steps) if self.mode == 'adaptive' else 1
        self._update_rate(step_seconds, ts, floor_stride=budget_stride)

        if self.mode == 'fixed':
            publish = bool(has_train_metrics and (step % self.every_steps == 0))
            if publish:
                self._steps_since_publish = 0
                self._last_publish_time = ts
                self.published_count += 1
            return CadenceDecision(
                publish_metrics=publish,
                emit_train_event=True,
                effective_every_steps=self.every_steps,
                reason='fixed_sampled' if publish else 'fixed_cadence',
            )

        is_first = self._attempt_steps == 1
        is_final = total_steps is not None and step >= total_steps
        in_warmup = self._attempt_steps <= self.warmup_steps
        dt = (ts - self._last_publish_time) if self._last_publish_time is not None else self.target_interval
        min_eff = max(self.min_stride, budget_stride)

        publish = False
        reason = 'adaptive_skip'
        if not has_train_metrics:
            publish = False
            reason = 'disabled'
        elif force:
            publish = True
            reason = 'forced'
        elif is_first:
            publish = True
            reason = 'first_step'
        elif is_final:
            publish = True
            reason = 'final_step'
        elif dt >= self.target_interval and self._steps_since_publish >= budget_stride:
            # Time-deadline floor: immediately emit if step rate dropped mid-run,
            # while honoring the per-run point budget stride on long runs.
            publish = True
            reason = 'budget_stride' if budget_stride > 1 and self._steps_since_publish == budget_stride else 'frame_deadline'
            if dt > 0.0 and self._steps_since_publish > 0:
                window_sps = self._steps_since_publish / dt
                desired = max(min_eff, min(self.max_stride, round(window_sps / self.target_fps) or 1))
                self.effective_every_steps = desired
        elif self._steps_since_publish >= self.max_stride:
            publish = True
            reason = 'max_stride'
        elif self._steps_since_publish >= max(self.effective_every_steps, budget_stride) and dt >= self.min_interval:
            publish = True
            reason = 'adaptive_stride'

        if publish:
            self._steps_since_publish = 0
            self._last_publish_time = ts
            self.published_count += 1
            return CadenceDecision(
                publish_metrics=True,
                emit_train_event=True,
                effective_every_steps=self.effective_every_steps,
                reason=reason,
            )

        emit_train = in_warmup or is_final or force
        if not emit_train:
            self.suppressed_empty_count += 1
        return CadenceDecision(
            publish_metrics=False,
            emit_train_event=emit_train,
            effective_every_steps=self.effective_every_steps,
            reason='warmup_cadence' if in_warmup else reason,
        )

    def snapshot(self) -> dict:
        """Compact JSON-serializable state for manifest telemetry."""
        data = {
            'mode': self.mode,
            'effective_every_steps': self.effective_every_steps,
            'published_count': self.published_count,
        }
        if self.mode == 'adaptive':
            data['target_fps'] = self.target_fps
            data['max_points'] = self.max_points
            data['suppressed_empty_count'] = self.suppressed_empty_count
        if self.steps_per_second is not None and math.isfinite(self.steps_per_second):
            data['steps_per_second'] = round(self.steps_per_second, 3)
        return data


class AdaptiveStreamPacer:
    """Adaptive frame-rate pacer for server -> browser SSE delivery.

    Smoothly adapts delivery FPS between ``min_fps`` and ``max_fps`` based on
    live send latency, payload density, and pending frame lag. When the source
    is slower than ``current_fps``, ``wait_seconds()`` returns ``0.0`` so new
    frames deliver immediately with zero artificial delay.
    """

    def __init__(
        self,
        *,
        target_fps: float = DEFAULT_STREAM_TARGET_FPS,
        min_fps: float = MIN_STREAM_FPS,
        max_fps: float = MAX_STREAM_FPS,
        max_batch_bytes: int = MAX_BATCH_BYTES,
        clock=time.monotonic,
    ):
        self.min_fps = validate_target_fps(min_fps, 'min_fps', low=0.25, high=MAX_TARGET_FPS)
        self.max_fps = validate_target_fps(max_fps, 'max_fps', low=self.min_fps, high=MAX_TARGET_FPS)
        self.target_fps = max(self.min_fps, min(self.max_fps, validate_target_fps(target_fps, 'target_fps')))
        self.current_fps = self.target_fps
        self.max_batch_bytes = max(4096, int(max_batch_bytes))
        self._clock = clock
        self._last_emit_time: float | None = None
        self._ema_send_seconds: float | None = None
        self._ema_frame_rate: float | None = None

    @property
    def frame_interval(self) -> float:
        return 1.0 / self.current_fps

    def wait_seconds(self, *, now: float | None = None) -> float:
        """Seconds remaining before the next paced frame tick (0.0 when ready now)."""
        if self._last_emit_time is None:
            return 0.0
        ts = self._clock() if now is None else float(now)
        remaining = (self._last_emit_time + self.frame_interval) - ts
        return max(0.0, remaining)

    def max_frames_for_tick(self, lag_frames: int) -> int:
        """How many raw frames to scan into one tick (byte-bounded by build_frame_batch)."""
        if lag_frames >= 256:
            return 2048
        return MAX_BATCH_FRAMES

    def record_tick(
        self,
        *,
        frames_covered: int,
        payload_bytes: int,
        send_seconds: float,
        lag_frames: int,
        now: float | None = None,
    ) -> float:
        """Update pacer state after delivering one batch and return the new FPS."""
        ts = self._clock() if now is None else float(now)
        if self._last_emit_time is not None and frames_covered > 0:
            elapsed = ts - self._last_emit_time
            if elapsed > 0.0:
                inst_rate = frames_covered / elapsed
                if math.isfinite(inst_rate):
                    self._ema_frame_rate = (
                        inst_rate if self._ema_frame_rate is None
                        else 0.3 * inst_rate + 0.7 * self._ema_frame_rate
                    )
        self._last_emit_time = ts

        send_s = max(0.0, float(send_seconds)) if math.isfinite(send_seconds) else 0.0
        self._ema_send_seconds = (
            send_s if self._ema_send_seconds is None
            else 0.35 * send_s + 0.65 * self._ema_send_seconds
        )

        budget = self.frame_interval
        congested = (
            self._ema_send_seconds > 0.25 * budget
            or payload_bytes >= int(self.max_batch_bytes * 0.85)
            or lag_frames >= 256
        )
        healthy = (
            self._ema_send_seconds < 0.10 * budget
            and payload_bytes < int(self.max_batch_bytes * 0.50)
            and lag_frames == 0
        )
        if congested:
            self.current_fps = max(self.min_fps, self.current_fps * 0.75)
        elif healthy and self.current_fps < self.target_fps:
            self.current_fps = min(self.target_fps, self.current_fps * 1.15)
        return self.current_fps

    def metadata(self, *, frames_covered: int, emitted_frames: int) -> dict:
        data = {
            'fps': round(self.current_fps, 2),
            'target_fps': round(self.target_fps, 2),
            'frames_per_tick': int(frames_covered),
            'emitted_frames': int(emitted_frames),
        }
        if self._ema_frame_rate is not None and math.isfinite(self._ema_frame_rate):
            data['source_frames_per_second'] = round(self._ema_frame_rate, 2)
        return data


def _compact_json_len(value) -> int:
    return len(json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode('utf-8'))


def build_frame_batch(
    stream_id: str,
    raw_frames: list[dict],
    raw_cursors: list[str],
    *,
    selected_series: set[str] | frozenset[str] | None = None,
    max_bytes: int = MAX_BATCH_BYTES,
    cadence: dict | None = None,
) -> tuple[dict, int, str, int]:
    """Pack a contiguous slice of projection frames into one bounded ``frame_batch``.

    Empty frames (and frames whose emissions are all outside ``selected_series``)
    collapse to zero wire payload while still advancing ``end_sequence`` and
    ``cursor``. Stops cleanly at a frame boundary before exceeding ``max_bytes``
    (always consuming at least one frame to guarantee forward progress).
    """
    if not raw_frames or len(raw_frames) != len(raw_cursors):
        raise ValueError('Frame batch requires matching non-empty frames and cursors')

    map_revision = raw_frames[0]['map_revision']
    run_id = raw_frames[0]['source']['run_id']
    start_seq = raw_frames[0]['projection_sequence']

    # Reserve overhead for envelope fields, cursor, and cadence metadata.
    envelope_overhead = 512 + len(raw_cursors[-1])
    budget = max(4096, int(max_bytes) - envelope_overhead)
    used_bytes = 0
    compact_frames: list[dict] = []
    consumed = 0
    latest_step: int | None = None
    end_seq = start_seq
    last_cursor = raw_cursors[0]

    for frame, cursor in zip(raw_frames, raw_cursors, strict=True):
        emissions = frame.get('emissions') or []
        if selected_series is not None:
            filtered = [e for e in emissions if e['key'][0] in selected_series]
        else:
            filtered = list(emissions)

        entry = None
        entry_bytes = 0
        if filtered:
            entry = {
                'projection_sequence': frame['projection_sequence'],
                'source': frame['source'],
                'emissions': filtered,
            }
            entry_bytes = _compact_json_len(entry) + 1
            if consumed > 0 and used_bytes + entry_bytes > budget:
                break

        if entry is not None:
            compact_frames.append(entry)
            used_bytes += entry_bytes

        # Track latest step across ALL emissions (even unselected) so header step advances cleanly.
        for e in emissions:
            step = e['key'][2]
            if latest_step is None or step > latest_step:
                latest_step = step

        consumed += 1
        end_seq = frame['projection_sequence']
        last_cursor = cursor

    batch = {
        'stream_id': stream_id,
        'map_revision': map_revision,
        'run_id': run_id,
        'start_sequence': start_seq,
        'end_sequence': end_seq,
        'cursor': last_cursor,
        'frames_count': consumed,
        'latest_step': latest_step,
        'frames': compact_frames,
    }
    if cadence is not None:
        batch['cadence'] = cadence
    return batch, consumed, last_cursor, end_seq
