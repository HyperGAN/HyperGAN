"""Bounded snapshot evaluation (paused-training or parallel), supervised outside the training loop."""
from concurrent.futures import Future
from datetime import datetime, timezone
import json
from pathlib import Path
import socket
from threading import Event, Thread
import re
import tempfile
import time
import uuid
import warnings

from .cpu_worker_service import CPUServiceCancelled
from .metric_evaluation import _evaluate_pinned, _write_catalog, _recover_abandoned, _running_outputs, _retire_running
from .metric_plugins import enabled_custom
from .metrics import metric_catalog, resolve_evaluation_execution_mode
from .run_state import atomic_json


class EvaluationWorker:
    """One immutable snapshot in flight, with no live numerical state in the thread."""
    def __init__(self):
        self.future = None
        self.directory = None
        self.started_monotonic = None
        self.execution_meta = {}
        self.cancel = Event()

    @property
    def busy(self):
        return self.future is not None

    def submit(self, root, selected, metric_id, identity, snapshot, *, execution_meta=None):
        if self.busy:
            raise RuntimeError('Snapshot evaluator is busy')
        self.cancel.clear()
        self.future = Future()
        self.source = dict(identity, metric_id=metric_id)
        self.directory = Path(root) / 'metrics' / 'evaluations' / identity['evaluation_id']
        self.started_monotonic = time.monotonic()
        self.execution_meta = dict(execution_meta or {})
        self.deadline = self.started_monotonic + selected['metrics']['custom'][metric_id]['timeout']
        future = self.future
        meta = dict(self.execution_meta)

        def evaluate():
            temporary = snapshot.get('temporary')
            directory = None
            try:
                if temporary is None:
                    temporary = tempfile.TemporaryDirectory(prefix='.evaluation-', dir=root)
                    from .preview_snapshot import write_snapshot
                    try:
                        descriptor = write_snapshot(snapshot.pop('state'), Path(temporary.name) / 'snapshot.pt',
                            cancellation_event=self.cancel, deadline=self.deadline)
                    except RuntimeError as error:
                        if self.cancel.is_set() and str(error) == 'Preview cancelled during snapshot persistence':
                            raise CPUServiceCancelled('Evaluation cancelled during snapshot persistence') from error
                        raise
                else:
                    descriptor = snapshot['descriptor']
                if self.cancel.is_set():
                    raise CPUServiceCancelled('Evaluation cancelled before worker startup')
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Evaluation snapshot persistence deadline exceeded')
                directory = Path(root) / 'metrics' / 'evaluations' / identity['evaluation_id']
                directory.mkdir(parents=True, exist_ok=False)
                catalog = metric_catalog(selected)
                atomic_json(directory / 'receipt.json', {'schema_version': 1, 'status': 'running',
                    **identity, 'snapshot_sha256': descriptor['sha256'], 'metric_id': metric_id,
                    'catalog': _write_catalog(Path(root), catalog), **_running_outputs(catalog), **meta})
                # The numerical protocol retains configured timeout. The service
                # receives only the remaining wall-time budget after persistence.
                result = _evaluate_pinned(Path(root), selected, metric_id, directory,
                    Path(temporary.name) / 'snapshot.pt', descriptor['sha256'], identity,
                    cancellation_event=self.cancel, timeout=remaining, execution_meta=meta)
                if result.get('evaluation_id', directory.name) != directory.name:
                    _retire_running(directory)
                if (result.get('status') == 'complete'
                        and isinstance(selected.get('checkpoints'), dict)
                        and selected['checkpoints'].get('export_bundle') == 'on_eval'):
                    try:
                        from .checkpoints import atomic_copy_bundle
                        atomic_copy_bundle(Path(temporary.name) / 'snapshot.pt', descriptor['sha256'], Path(root))
                    except Exception as export_exc:
                        result = dict(result, export_bundle_error=f'{type(export_exc).__name__}: {export_exc}'[:1000])
            except BaseException as error:
                failure = error
            else:
                failure = None
            try:
                if temporary is not None:
                    temporary.cleanup()
            except BaseException as error:
                if failure is None:
                    failure = error
                elif hasattr(failure, 'add_note'):
                    failure.add_note(f'Evaluation snapshot cleanup also failed: {error}')
            if failure is not None:
                future.set_exception(failure)
            else:
                future.set_result(result)

        self.thread = Thread(target=evaluate, name='hypergan-evaluation-supervisor', daemon=True)
        try:
            self.thread.start()
        except BaseException:
            self.future = None
            self.directory = None
            self.started_monotonic = None
            temporary = snapshot.get('temporary')
            if temporary is not None:
                temporary.cleanup()
            raise

    def poll(self):
        if self.future is None:
            return None
        if not self.future.done():
            if time.monotonic() > self.deadline + 8:
                self.cancel.set()
                raise TimeoutError('Evaluation exceeded its deadline and cleanup grace')
            return None
        future, self.future = self.future, None
        self.directory = None
        self.started_monotonic = None
        return future.result()

    def abort(self, *, preserve_outcome=False):
        if self.future is None:
            return
        self.cancel.set()
        self.thread.join(8)
        if self.thread.is_alive():
            raise RuntimeError('Evaluation dispatcher has not completed worker cleanup')
        future, self.future = self.future, None
        self.directory = None
        self.started_monotonic = None
        if preserve_outcome:
            return future.result()


_LIVE_PROGRESS_KEYS = (
    'phase', 'samples_done', 'progress', 'samples_per_second',
    'elapsed_seconds', 'eta_seconds', 'started_at', 'queued', 'queued_step',
)


class IntervalEvaluations:
    """Attempt-scoped cadence; recovery starts strictly after the restored step."""
    def __init__(self, config, root, manifest, execution, emit):
        self.config, self.root, self.manifest = config, Path(root), manifest
        self.execution, self.emit = execution, emit
        self.specs = {key: value for key, value in enabled_custom(config).items()
                      if value['mode'] == 'snapshot' and value['trigger'] == 'interval'}
        self.worker = EvaluationWorker()
        self.disabled = set()
        # Due metrics waiting for the evaluator, mapped to the step they fell due.
        self.pending = {}
        self.last_run = {}
        self._hostname = socket.gethostname()
        self._active_paused = False
        self._progress_mtime = None
        self._last_elapsed_sync = 0.0

    @property
    def training_paused(self):
        return bool(self.worker.busy and self._active_paused)

    def _mode_info(self, key):
        return resolve_evaluation_execution_mode(self.specs[key], self.config, self.manifest)

    def _clear_live_fields(self, record):
        record['training_paused'] = False
        for field in _LIVE_PROGRESS_KEYS:
            record.pop(field, None)

    def start(self):
        _recover_abandoned(self.root, self.manifest['run_id'])
        _clean_abandoned_snapshots(self.root)
        if self.specs and not callable(getattr(self.execution, 'evaluation_snapshot', None)):
            raise ValueError('Execution adapter does not support interval evaluation snapshots')
        step = self.manifest['steps']
        schedule = {}
        for key, spec in self.specs.items():
            mode_info = self._mode_info(key)
            schedule[key] = {
                'status': 'pending',
                'next_step': (step // spec['every_steps'] + 1) * spec['every_steps'],
                'skipped_busy': 0,
                'execution_mode': mode_info['mode'],
                'configured_execution_mode': mode_info['configured'],
                'shared_gpu': mode_info['shared_gpu'],
                'device': mode_info['eval_device'],
                'hostname': self._hostname,
                'sample_count': spec['evaluation']['sample_count'],
                'training_paused': False,
            }
        self.manifest['evaluation_schedule'] = schedule

    def _event(self, key, status, step, **values):
        self.emit('evaluation_' + status, _observe=False, _step=step, metric_id=key, **values)

    def _failure(self, key, source, error):
        self._active_paused = False
        self._progress_mtime = None
        record = self.manifest['evaluation_schedule'][key]
        self._clear_live_fields(record)
        record.update(status='failed', source_step=source['source_step'], reason=str(error)[:1000])
        self._event(key, 'failed', source['source_step'], reason=record['reason'],
                    evaluation_id=source['evaluation_id'])
        if self.specs[key]['on_error'] == 'fail':
            raise RuntimeError(f'Interval metric {key} failed: {error}') from error
        self.disabled.add(key)
        record.update(status='disabled', next_step=None)

    def _complete(self, key, source, receipt):
        self._active_paused = False
        self._progress_mtime = None
        record = self.manifest['evaluation_schedule'][key]
        self._clear_live_fields(record)
        record.update(status='complete', source_step=source['source_step'],
                      evaluation_id=receipt['evaluation_id'])
        if isinstance(receipt.get('seconds'), (int, float)):
            record['seconds'] = round(float(receipt['seconds']), 2)
        record.pop('reason', None)
        if receipt.get('export_bundle_error'):
            warnings.warn(
                f"Automatic bundle export on evaluation failed: {receipt['export_bundle_error']}",
                RuntimeWarning,
            )
        elif (isinstance(self.config.get('checkpoints'), dict)
                and self.config['checkpoints'].get('export_bundle') == 'on_eval'
                and (self.root / 'model.pt').is_file()):
            self.manifest['exported_bundle_path'] = str(self.root / 'model.pt')
        self._event(key, 'complete', source['source_step'], evaluation_id=receipt['evaluation_id'])
        if self.manifest.get('resume_supported') and isinstance(self.config.get('checkpoints'), dict):
            try:
                from .checkpoints import _prune_run_checkpoints
                pruned = _prune_run_checkpoints(
                    self.root, policy=self.config.get('checkpoints'), dry_run=False, manifest=self.manifest
                )
                for item in pruned['failed']:
                    warnings.warn(
                        f"Automatic checkpoint pruning could not delete {item['name']}: {item['error']}",
                        RuntimeWarning,
                    )
            except Exception as exc:
                warnings.warn(f'Automatic checkpoint pruning failed: {exc}', RuntimeWarning)
        try:
            from .summary import write_summary_json
            write_summary_json(self.root, self.manifest)
        except Exception:
            pass

    def sync_progress(self):
        """Merge throttled worker progress.json into manifest evaluation_schedule."""
        if not self.worker.busy:
            return False
        source = getattr(self.worker, 'source', None)
        if not isinstance(source, dict):
            return False
        key = source.get('metric_id')
        record = self.manifest.get('evaluation_schedule', {}).get(key)
        if not isinstance(record, dict):
            return False
        directory = getattr(self.worker, 'directory', None)
        changed = False
        if directory is not None:
            progress_path = Path(directory) / 'progress.json'
            try:
                st = progress_path.stat()
                if st.st_mtime_ns != self._progress_mtime and st.st_size <= 16384:
                    data = json.loads(progress_path.read_text(encoding='utf-8'))
                    if isinstance(data, dict):
                        self._progress_mtime = st.st_mtime_ns
                        for field in ('phase', 'samples_done', 'sample_count', 'progress',
                                      'samples_per_second', 'elapsed_seconds', 'eta_seconds',
                                      'device', 'hostname', 'started_at'):
                            if field in data:
                                record[field] = data[field]
                        changed = True
            except (OSError, ValueError):
                pass
        started_mono = getattr(self.worker, 'started_monotonic', None)
        if not changed and started_mono is not None:
            now = time.monotonic()
            if now - self._last_elapsed_sync >= 0.5:
                self._last_elapsed_sync = now
                record['elapsed_seconds'] = round(max(0.0, now - started_mono), 2)
                changed = True
        return changed

    def poll(self):
        if not self.worker.busy:
            return
        source = self.worker.source
        key = source['metric_id']
        try:
            receipt = self.worker.poll()
            if receipt is None:
                self.sync_progress()
                return
            if receipt['status'] == 'cancelled':
                self._cancelled(key, source)
                return
            if receipt['status'] != 'complete':
                raise RuntimeError(receipt['result']['error'])
        except CPUServiceCancelled:
            self.worker.abort()
            self._cancelled(key, source)
            return
        except Exception as error:
            # A persistence timeout may still own its slot; cleanup must finish
            # before disabling a metric or considering another submission.
            self.worker.abort()
            self._failure(key, source, error)
            return
        self._complete(key, source, receipt)

    def submit_pending(self):
        step = self.manifest['steps']
        keys = list(self.specs)
        while self.pending and not self.worker.busy:
            # Oldest due point first; ties go to the metric that ran least recently.
            key = min(self.pending, key=lambda name: (self.pending[name], self.last_run.get(name, -1), keys.index(name)))
            del self.pending[key]
            if key in self.disabled:
                continue
            spec = self.specs[key]
            record = self.manifest['evaluation_schedule'][key]
            mode_info = self._mode_info(key)
            is_paused = mode_info['mode'] == 'pause'
            identity = {name: self.manifest[name] for name in ('run_id', 'attempt_id', 'attempt_index')}
            clean_key = re.sub(r'[^A-Za-z0-9_-]', '_', key)
            short_uuid = uuid.uuid4().hex[:8]
            eval_id = f"step-{step:08d}-{clean_key}-{short_uuid}"
            identity.update(evaluation_id=eval_id, source_step=step)
            started_at = datetime.now(timezone.utc).isoformat()
            execution_meta = {
                'execution_mode': mode_info['mode'],
                'configured_execution_mode': mode_info['configured'],
                'training_paused': is_paused,
                'shared_gpu': mode_info['shared_gpu'],
                'device': mode_info['eval_device'],
                'hostname': self._hostname,
                'sample_count': spec['evaluation']['sample_count'],
                'started_at': started_at,
            }
            record.update(
                status='running',
                source_step=step,
                evaluation_id=identity['evaluation_id'],
                phase='snapshotting',
                samples_done=0,
                progress=0.0,
                elapsed_seconds=0.0,
                eta_seconds=None,
                **execution_meta,
            )
            record.pop('reason', None)
            record.pop('queued', None)
            record.pop('queued_step', None)
            try:
                snapshot = self.execution.evaluation_snapshot(self.root, identity)
                if is_paused and mode_info['shared_gpu']:
                    release = getattr(self.execution, 'release_evaluation_memory', None)
                    if callable(release):
                        release()
                selected = dict(self.config)
                selected['metrics'] = dict(self.config['metrics'], preset='none', custom={key: spec},
                                           disable=[], overrides={})
                self._progress_mtime = None
                self._last_elapsed_sync = time.monotonic()
                if isinstance(self.worker, EvaluationWorker):
                    self.worker.submit(self.root, selected, key, identity, snapshot, execution_meta=execution_meta)
                else:
                    self.worker.submit(self.root, selected, key, identity, snapshot)
            except Exception as error:
                from .run_controller import FatalExecutionError
                if isinstance(error, FatalExecutionError):
                    self._active_paused = False
                    self._clear_live_fields(record)
                    record.update(status='failed', reason=str(error)[:1000])
                    self._event(key, 'failed', step, reason=record['reason'], evaluation_id=identity['evaluation_id'])
                    raise
                self._failure(key, identity, error)
                continue
            self._active_paused = is_paused
            self.last_run[key] = step
            self._event(key, 'scheduled', step, evaluation_id=identity['evaluation_id'],
                        execution_mode=mode_info['mode'], training_paused=is_paused,
                        device=mode_info['eval_device'])
        self._mark_queued()

    def _mark_queued(self):
        for key, due_step in self.pending.items():
            record = self.manifest['evaluation_schedule'][key]
            if record['status'] != 'running':
                record['status'] = 'pending'
            record['queued'] = True
            record['queued_step'] = due_step
            record['training_paused'] = False
            record['reason'] = 'worker_busy'

    def queue_due(self):
        """Queue due metrics and report whether a snapshot can start at this boundary.

        A due metric that finds the evaluator busy stays pending and runs on the
        first boundary after the evaluator frees up, so a short cadence cannot
        starve a longer one. Repeated due points of a still-pending metric are
        coalesced into one evaluation and counted as skipped_busy.
        """
        step = self.manifest['steps']
        keys = list(self.specs)
        if not keys:
            return False
        self.poll()
        for key in keys:
            spec = self.specs[key]
            record = self.manifest['evaluation_schedule'][key]
            if key in self.disabled or step % spec['every_steps']:
                continue
            record['next_step'] = step + spec['every_steps']
            if key in self.pending:
                record['skipped_busy'] += 1
                record.update(last_skipped_step=step, reason='worker_busy')
                self._event(key, 'skipped', step, reason='worker_busy')
            else:
                self.pending[key] = step
        if self.worker.busy:
            self._mark_queued()
        return bool(self.pending and not self.worker.busy)

    def _abort_active_for_stop(self):
        source = self.worker.source
        key = source['metric_id']
        try:
            receipt = self.worker.abort(preserve_outcome=True)
            if receipt['status'] == 'failed':
                raise RuntimeError(receipt['result']['error'])
        except CPUServiceCancelled:
            self._cancelled(key, source)
        except Exception as error:
            if self.worker.busy:
                raise
            self._failure(key, source, error)
        else:
            if receipt['status'] == 'cancelled':
                self._cancelled(key, source)
            else:
                self._complete(key, source, receipt)

    def wait_while_paused(self, *, stop_requested=lambda: False, on_tick=None):
        """Block training updates while a pause-mode evaluation executes, staying stop-responsive."""
        while self.worker.busy and self._active_paused:
            if self.worker.future is not None and self.worker.future.done():
                self.poll()
                if not self.worker.busy and self.pending:
                    self.submit_pending()
                continue
            if stop_requested():
                self._abort_active_for_stop()
                break
            self.poll()
            if not self.worker.busy:
                if self.pending:
                    self.submit_pending()
                continue
            changed = self.sync_progress()
            if on_tick is not None:
                on_tick(progress_changed=changed)
            if self.worker.busy and self._active_paused:
                time.sleep(0.05)

    def _cancelled(self, key, source):
        self._active_paused = False
        self._progress_mtime = None
        record = self.manifest['evaluation_schedule'][key]
        self._clear_live_fields(record)
        record.update(status='cancelled', reason='attempt_stopped')
        self._event(key, 'cancelled', source['source_step'], evaluation_id=source['evaluation_id'])

    def close(self, *, cancel=False, stop_requested=lambda: False):
        while self.worker.busy:
            # A completed result or actual failure keeps its meaning even when
            # a signal arrived before the training loop collected the future.
            if self.worker.future.done():
                self.poll()
                continue
            if cancel or stop_requested():
                self._abort_active_for_stop()
                break
            self.poll()
            if self.worker.busy:
                time.sleep(.01)
        _recover_abandoned(self.root, self.manifest['run_id'])


def _clean_abandoned_snapshots(root):
    """Only the run-lock owner may reclaim these reserved transport directories."""
    parents = [root]
    attempts = root / 'attempts'
    if attempts.is_dir():
        parents.extend(path for path in attempts.iterdir() if path.is_dir() and not path.is_symlink())
    for parent in parents:
        for path in parent.glob('.evaluation-*'):
            if path.is_symlink() or not path.is_dir():
                raise ValueError('Abandoned evaluation transport must be an ordinary directory')
            children = list(path.iterdir())
            if any(child.name != 'snapshot.pt' or child.is_symlink() or not child.is_file() for child in children):
                raise ValueError('Abandoned evaluation transport contains unexpected files')
            for child in children:
                child.unlink()
            path.rmdir()
