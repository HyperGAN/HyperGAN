"""Internal torch-free parent adapter for fixed-topology CPU or CUDA worker execution.

Use from a Python main guard. These wrappers are not public train/resume CLI
profiles. The shared controller owns the run lock and every visible lifecycle
record. Workers prepare snapshots; only this parent publishes checkpoints.

Multi-node execution is experimental. Node 0 runs the shared controller; every
follower node (node_rank > 0) runs ``run_follower``, whose ranks mirror node 0's
command stream, so previews, evaluations, requests and stops are node 0's alone.
"""
from collections.abc import Mapping
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import tempfile
import time
import uuid
import warnings

from .bounded_observer import AsyncBoundedObserver, BoundedObserver, _create_callback
from .config import config_values, fingerprint, load_config, resolve_config, resume_compatible
from .engine import resolve_engine
from .metrics import validate_trainer_update_scalars, validate_update_scalars
from .cpu_worker_service import CPUWorkerService, _json
from .distributed_commit import CheckpointCommitAuthority
from .execution_preflight import _resolve_profile
from .execution_profiles import experimental_features, load_execution_profile, validate_checkpoint_cadence
from .run_controller import ArtifactResult, CompletedUpdate, ExecutionInfo, FatalExecutionError, ObserverError, PreviewResult, Restored

MAX_SAMPLE_COUNT = 1024
_FED_SHM_MIN_FREE_BYTES = 512 * 1024 * 1024


def _select_shm_fed_ipc_dir(candidate: Path) -> Path | None:
    shm_root = Path('/dev/shm')
    try:
        if not shm_root.is_dir() or shm_root.is_symlink():
            return None
        if not os.access(shm_root, os.W_OK | os.X_OK):
            return None
        if shutil.disk_usage(shm_root).free < _FED_SHM_MIN_FREE_BYTES:
            return None
        candidate.mkdir(mode=0o700, parents=False, exist_ok=True)
        if candidate.is_symlink() or not candidate.is_dir():
            return None
        return candidate.resolve()
    except OSError:
        return None


def _deliver_replicated_callback(state, operation, payload):
    """Run an isolated progress callback and propagate early-stop signals back to parent."""
    if operation != 'deliver' or payload is not None:
        raise ValueError('Invalid progress callback operation')
    callback, event = state
    try:
        res = callback(event)
    except BaseException as exc:
        if type(exc).__name__ == 'StopTraining' and exc.__class__.__module__ == 'hypergan.api':
            return {'stop': True, 'kind': 'exception', 'reason': str(exc) or 'early_stop'}
        raise
    if res is False:
        return {'stop': True, 'kind': 'false', 'reason': 'early_stop'}
    return None


class _StopAwareBoundedObserver(BoundedObserver):
    """BoundedObserver variant that preserves return-False / StopTraining early-stop signals."""

    def __init__(self, callback, **options):
        self.last_stop = None
        super().__init__(callback, **options)

    def _service(self, encoded):
        return CPUWorkerService(
            _create_callback,
            _deliver_replicated_callback,
            args=(self.reference, encoded),
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            world_size=1,
            initialize_process_group=False,
            startup_timeout=self.timeout,
            command_timeout=self.timeout,
            collective_timeout=self.timeout,
            total_timeout=self.timeout,
            cancellation_event=self._cancellation_event,
        )

    def deliver(self, event):
        if not self._delivery_lock.acquire(blocking=False):
            raise RuntimeError('Only one progress callback delivery can be outstanding')
        try:
            if self._closed:
                raise RuntimeError('Progress observer is closed')
            if self._disabled:
                return False
            if type(event) is not dict:
                raise ValueError('Progress event must be a JSON object')
            encoded = _json(event)
            service = self._service(encoded)
            self.last_stop = None
            try:
                with service:
                    self.broker_pid, self.worker_pids = service.broker_pid, list(service.worker_pids)
                    response = service.command('deliver')
                results = response.get('results') if isinstance(response, dict) else None
                if isinstance(results, list) and results and isinstance(results[0], dict) and results[0].get('stop') is True:
                    self.last_stop = dict(results[0])
                return True
            except BaseException as error:
                self.broker_pid = service.broker_pid
                self.worker_pids = list(service.worker_pids)
                self._disabled = True
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    raise
                raise ObserverError(f'Progress callback {self.reference} failed and was disabled: {error}') from error
        finally:
            self._delivery_lock.release()


class _StopAwareAsyncObserver(AsyncBoundedObserver):
    """AsyncBoundedObserver that forwards early-stop signals from isolated worker callbacks."""

    def __init__(self, callback, **options):
        super().__init__(callback, **options)
        self._observer = _StopAwareBoundedObserver(callback, cancellation_event=self._cancel, **options)
        self._stop_signals = queue.Queue()

    def _dispatch(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
            encoded, deadline = job
            error = None
            try:
                self._observer.timeout = max(1e-9, deadline - time.monotonic())
                self._observer.deliver(json.loads(encoded))
                if self._observer.last_stop is not None:
                    self._stop_signals.put_nowait(self._observer.last_stop)
            except BaseException as exc:
                error = exc
            self._results.put_nowait((json.loads(encoded).get('step'), error))

    def pop_stop(self):
        self.poll()
        try:
            return self._stop_signals.get_nowait()
        except queue.Empty:
            return None


def _normalize_runner_config(config):
    """Normalize raw config paths, raw config dicts, and already-resolved configs."""
    if isinstance(config, (str, Path)):
        return load_config(config)
    if isinstance(config, Mapping):
        if ({'components', 'training', 'optimizer'} <= set(config.keys())
                and isinstance(config.get('training'), Mapping)
                and 'initialization' in config.get('training', {})):
            return dict(config)
        return load_config(config)
    return load_config(config)


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _create_worker(*args):
    from .replicated_worker import create_worker
    return create_worker(*args)


def _handle_command(*args):
    from .replicated_worker import handle_command
    return handle_command(*args)


def _profile(value, config):
    resolved = load_execution_profile(value, config) if isinstance(value, (str, Path)) else _resolve_profile(value, config)
    if resolved['execution']['name'] not in ('cpu-replicated-gloo', 'cuda-replicated-nccl'):
        raise ValueError('Replicated execution requires cpu-replicated-gloo or cuda-replicated-nccl')
    return resolved


def _warn_experimental(profile):
    features = experimental_features(profile)
    if features:
        warnings.warn(', '.join(features) + ' is experimental: numerics and recovery are only qualified for '
                      'single-node gradient_allreduce', RuntimeWarning, stacklevel=3)


def _policy(profile, values):
    defaults = {'startup_timeout': profile['preflight']['timeout'],
                'command_timeout': profile['preflight']['timeout'],
                'collective_timeout': profile['preflight']['collective_timeout'],
                'total_timeout': None,
                'observer_timeout': 5.0, 'preview_timeout': 60.0}
    if values is not None:
        if not isinstance(values, dict) or set(values) - defaults.keys():
            raise ValueError('Unknown replicated service_policy field')
        defaults.update(values)
    for key, value in defaults.items():
        if key == 'total_timeout' and (value is None or (isinstance(value, (int, float)) and math.isinf(value))):
            defaults[key] = None
            continue
        try:
            valid = type(value) in (int, float) and math.isfinite(value) and value > 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f'service_policy.{key} must be finite positive seconds')
        defaults[key] = float(value)
    if defaults['collective_timeout'] > min(defaults['startup_timeout'], defaults['command_timeout']):
        raise ValueError('collective_timeout must not exceed startup_timeout or command_timeout')
    return defaults


class ReplicatedExecutionFactory:
    def __init__(self, profile, *, service_policy=None, init_spec=None):
        self.profile, self.service_policy, self.init_spec = profile, service_policy, init_spec

    def __call__(self, config):
        return ReplicatedExecution(config, self.profile, service_policy=self.service_policy, init_spec=self.init_spec)


class ReplicatedExecution:
    supports_elastic_resume = True

    def environment(self):
        # Actual installed runtime/source is supplied by supervised workers in
        # ExecutionInfo, never inferred from a torch-free parent's environment.
        cuda = self.profile['execution']['name'] == 'cuda-replicated-nccl'
        return {'runtime': {'device': 'cuda' if cuda else 'cpu', 'backend': 'nccl' if cuda else 'gloo', 'runtime_checked': False},
                'source': {'runtime_checked': False}}

    def __init__(self, config, profile, *, service_policy=None, init_spec=None):
        self.config = config
        self.init_spec = dict(init_spec) if init_spec is not None else None
        if config['sampling']['count'] > MAX_SAMPLE_COUNT:
            raise ValueError(f'Replicated final inference sample count exceeds {MAX_SAMPLE_COUNT}; no samples were truncated')
        self.profile = _profile(profile, config)
        self.policy = _policy(self.profile, service_policy)
        self.context = self.service = self.authority = self.information = None
        self.step, self._inference_available = 0, False
        self._closed = self._poisoned = False
        self.observer = None
        self._observation_stop_requested = None
        self._previews = None
        self._fed_ipc_dir = None

    def configure_attempt(self, context, *, preview_every, on_event):
        if self.context is not None:
            raise ValueError('Replicated execution attempt identity is immutable')
        if on_event is not None:
            from .bounded_cli_output import CLIProgress

            # Only the concrete CLI sink performs bounded parent delivery.
            # Ordinary user callbacks retain their isolated worker contract.
            self.observer = (on_event if type(on_event) is CLIProgress else
                _StopAwareAsyncObserver(on_event, timeout=self.policy['observer_timeout'],
                    run_id=context.run_id, attempt_id=context.attempt_id))
            if isinstance(self.observer, AsyncBoundedObserver):
                self.observer.start()
        self.context = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(context).items()}
        self.context['fed_ipc_dir'] = str(Path('/dev/shm') / f'hypergan-fed-ipc-{os.getpid()}-{uuid.uuid4().hex[:10]}')
        return {'execution': self.profile['execution'], 'service_policy': self.policy}

    def _cleanup_fed_ipc_dir(self):
        ipc_dir = self._fed_ipc_dir
        self._fed_ipc_dir = None
        if ipc_dir is not None:
            shutil.rmtree(ipc_dir, ignore_errors=True)

    def _fail(self, error):
        self._poisoned = True
        self._cleanup_fed_ipc_dir()
        if self.service is not None:
            self.service._abort_preserving(error)
        if isinstance(error, (KeyboardInterrupt, SystemExit, FatalExecutionError)):
            raise error
        raise FatalExecutionError(f'Replicated execution failed: {type(error).__name__}: {error}') from error

    def _command(self, operation, payload=None):
        if self._closed or self._poisoned or self.service is None:
            raise FatalExecutionError('Replicated execution is closed or poisoned')
        try:
            return self.service.command(operation, payload)
        except BaseException as error:
            self._fail(error)

    def _results(self, response, *, expected_step=None):
        try:
            results = response['results']
            expected_count = self.profile['execution'].get('ranks_per_node', self.profile['execution']['world_size'])
            if type(results) is not list or len(results) != expected_count:
                raise ValueError('Complete-boundary results require exactly one result per rank')
            for rank, item in enumerate(results):
                if (not isinstance(item, dict) or type(item.get('step')) is not int or item['step'] < 0
                        or item.get('ready') is not True or type(item.get('inference_available')) is not bool):
                    raise ValueError(f'Invalid complete-boundary result from rank {rank}')
                if expected_step is not None and item['step'] != expected_step:
                    raise ValueError(f'Rank {rank} returned step {item["step"]}, expected {expected_step}')
                if item['step'] != results[0]['step'] or item['inference_available'] != results[0]['inference_available']:
                    raise ValueError('Ranks disagree on completed step or inference availability')
            return results
        except BaseException as error:
            self._fail(error)

    def _open(self, *, follow=False):
        if self._closed or self._poisoned:
            raise FatalExecutionError('Replicated execution is closed or poisoned')
        if self.context is None:
            raise ValueError('Configure an immutable attempt before starting replicated execution')
        if (self.profile['execution'].get('node_rank', 0) > 0) != follow:
            raise ValueError('Follower nodes only mirror node 0; node 0 alone drives replicated execution')
        if self.service is not None:
            return
        try:
            exec_cfg = self.profile['execution']
            nodes = exec_cfg.get('nodes', 1)
            node_rank = exec_cfg.get('node_rank', 0)
            ranks_per_node = exec_cfg.get('ranks_per_node', exec_cfg['world_size'] // nodes)
            rendezvous = exec_cfg.get('rendezvous')
            self.service = CPUWorkerService(_create_worker, _handle_command,
                args=(config_values(self.config), self.profile['execution'], self.context),
                run_id=self.context['run_id'], attempt_id=self.context['attempt_id'],
                world_size=exec_cfg['world_size'],
                node_rank=node_rank,
                nodes=nodes,
                ranks_per_node=ranks_per_node,
                rendezvous=rendezvous,
                backend='nccl' if exec_cfg['name'] == 'cuda-replicated-nccl' else 'gloo',
                **{key: self.policy[key] for key in ('startup_timeout', 'command_timeout', 'collective_timeout', 'total_timeout')})
            self.service.start()
            if follow:
                return  # Node 0 issues describe; followers answer it while following.
            results = self._results(self._command('describe'), expected_step=0)
            info = results[0]['information']
            digest = hashlib.sha256(_encoded(info)).hexdigest()
            if any(item.get('identity_sha256') != digest for item in results):
                raise ValueError('Ranks disagree on execution identity acknowledgement')
            self.information = info
            if not info['recovery_reasons']:
                self.authority = CheckpointCommitAuthority(self.context['run_dir'], run_id=self.context['run_id'],
                    attempt_id=self.context['attempt_id'], identity=info['identity'])
        except BaseException as error:
            self._fail(error)

    def start(self):
        self._open()
        info = self.information
        init_receipt = None
        if self.init_spec is not None:
            attempt_dir = Path(self.context['attempt_dir']).resolve()
            attempt_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.init-transfer-', dir=attempt_dir) as tmp:
                receipt_path = Path(tmp) / 'receipt.json'
                payload = {
                    'checkpoint_path': self.init_spec['checkpoint_path'],
                    'optimizer_mode': self.init_spec['optimizer_mode'],
                    'ema_mode': self.init_spec['ema_mode'],
                    'min_similarity': self.init_spec.get('min_similarity', 0.45),
                    'strict_ambiguous': bool(self.init_spec.get('strict_ambiguous', False)),
                    'receipt_path': str(receipt_path),
                }
                results = self._results(self._command('init-transfer', payload), expected_step=0)
                try:
                    shared_sha = results[0].get('shared_sha256')
                    receipt_sha = results[0].get('receipt_sha256')
                    if not isinstance(shared_sha, str) or not isinstance(receipt_sha, str):
                        raise ValueError('Invalid init-transfer result digests from workers')
                    if any(
                        item.get('shared_sha256') != shared_sha or item.get('receipt_sha256') != receipt_sha
                        for item in results
                    ):
                        raise ValueError('Ranks disagree on shared state or receipt after --init-from weight transfer')
                    self.service.assert_healthy()
                    if not receipt_path.is_file():
                        raise ValueError('Rank 0 did not write init-transfer receipt')
                    init_receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
                    if hashlib.sha256(_encoded(init_receipt)).hexdigest() != receipt_sha:
                        raise ValueError('Init-transfer receipt digest mismatch')
                except BaseException as error:
                    self._fail(error)
        return ExecutionInfo(step=self.step, data_identity=info['data_identity'],
            recovery_reasons=info['recovery_reasons'], checkpoint_metadata={}, environment=info['environment'],
            init_transfer=init_receipt)

    def restore(self, run_dir, checkpoint, run_id, config_sha256, *, allow_dependency_change=False):
        if str(Path(run_dir).resolve()) != self.context['run_dir'] or run_id != self.context['run_id']:
            raise ValueError('Restore run differs from the configured attempt')
        if fingerprint(self.config) != config_sha256:
            manifest = json.loads((Path(run_dir) / 'manifest.json').read_text())
            original = manifest.get('config')
            if (
                not resume_compatible(
                    self.config, original, allow_device_change=True, allow_batch_size_change=True
                )
                or fingerprint(original) != config_sha256
            ):
                raise ValueError('Resume configuration differs from the original run')
        self._open()
        if self.information['recovery_reasons']:
            raise ValueError('Recovery unsupported: ' + '; '.join(self.information['recovery_reasons']))
        restore_payload = {'checkpoint': str(checkpoint) if checkpoint is not None else None}
        if allow_dependency_change:
            restore_payload['allow_dependency_change'] = True
        results = self._results(self._command('restore', restore_payload))
        try:
            if any(_encoded(item) != _encoded(results[0]) for item in results):
                raise ValueError('Ranks disagree on restored checkpoint')
            result = results[0]
            if result['saved_step'] != result['step']:
                raise ValueError('Restored step differs from saved checkpoint step')
            self.step, self._inference_available = result['step'], result['inference_available']
            restore_warnings = tuple(result.get('warnings') or ())
            if restore_warnings:
                from .checkpoint_compatibility import HyperGANHardwareWarning
                for msg in restore_warnings:
                    warnings.warn(msg, HyperGANHardwareWarning, stacklevel=2)
            return Restored(checkpoint_path=Path(result['checkpoint_path']), step=self.step, warnings=restore_warnings)
        except BaseException as error:
            self._fail(error)

    def update(self):
        results = self._results(self._command('update'), expected_step=self.step + 1)
        try:
            if any(_encoded(item) != _encoded(results[0]) for item in results):
                raise ValueError('Ranks disagree on global training metrics')
            metrics = results[0]['metrics']
            expected = {'event': 'train', 'step': self.step + 1,
                **{key: self.profile['execution'][key] for key in ('global_batch_size', 'local_batch_size', 'world_size')}}
            if self.profile['execution']['accumulation_steps'] > 1:
                expected.update({key: self.profile['execution'][key] for key in ('accumulation_steps', 'microbatch_size')})
            if any(type(metrics.get(key)) is not type(value) or metrics[key] != value for key, value in expected.items()):
                raise ValueError('Training metrics differ from completed step/global batch profile')
            validate_trainer_update_scalars(
                None, resolve_engine(self.config), metrics, len(self.config['objectives'])
            )
            self.step += 1
            self._inference_available = results[0]['inference_available']
            return CompletedUpdate(step=self.step, metrics=metrics, estimated_flops=results[0].get('estimated_flops'))
        except BaseException as error:
            self._fail(error)

    def follow(self):
        """Mirror node 0's commands until it shuts the group down (follower nodes only)."""
        self._open(follow=True)
        try:
            results = self.service.follow()
            if any(not isinstance(item, dict) or type(item.get('commands')) is not int for item in results):
                raise ValueError('Invalid follower result')
            return results[0]['commands']
        except BaseException as error:
            self._fail(error)

    def checkpoint(self, run_dir, metadata):
        try:
            if self.authority is None or str(Path(run_dir).resolve()) != self.context['run_dir']:
                raise ValueError('No checkpoint authority for this run')
            sequence = self.service.next_sequence
            response = self._command('prepare', {'metadata': metadata,
                'command_sequence': sequence, 'controller_id': self.authority.controller_id})
            if type(response.get('sequence')) is not int or response['sequence'] != sequence:
                raise ValueError('Checkpoint command acknowledgement has the wrong sequence')
            results = self._results(response, expected_step=self.step)
            receipt = results[0]['receipt']
            digest = hashlib.sha256(_encoded(receipt)).hexdigest()
            if any(item.get('receipt_sha256') != digest for item in results):
                raise ValueError('Ranks disagree on complete checkpoint preparation')
            self.service.assert_healthy()
            return self.authority.commit(receipt, expected_command_sequence=sequence,
                                         expected_event_boundary=metadata.get('event_boundary'))
        except BaseException as error:
            self._fail(error)

    def _fed_attempt_dir(self):
        if self.context is None:
            raise ValueError('Configure an immutable attempt before running federated operations')
        raw_ipc = self.context.get('fed_ipc_dir')
        if isinstance(raw_ipc, str) and raw_ipc:
            if self._fed_ipc_dir is not None and self._fed_ipc_dir.is_dir() and not self._fed_ipc_dir.is_symlink():
                try:
                    if shutil.disk_usage(self._fed_ipc_dir).free >= _FED_SHM_MIN_FREE_BYTES:
                        return self._fed_ipc_dir
                except OSError:
                    pass
            selected = _select_shm_fed_ipc_dir(Path(raw_ipc))
            if selected is not None:
                self._fed_ipc_dir = selected
                return selected
        attempt_dir = Path(self.context['attempt_dir']).resolve()
        attempt_dir.mkdir(parents=True, exist_ok=True)
        return attempt_dir

    def fed_info(self):
        """Query federated handshake digests, accounting stats, and state spec from rank 0."""
        attempt_dir = self._fed_attempt_dir()
        with tempfile.TemporaryDirectory(prefix='.fed-info-', dir=attempt_dir) as tmp:
            spec_path = Path(tmp) / 'spec.json'
            results = self._results(self._command('fed-info', {'spec_path': str(spec_path)}), expected_step=self.step)
            try:
                self.service.assert_healthy()
                info = dict(results[0]['fed_info'])
                spec_dict = json.loads(spec_path.read_text(encoding='utf-8')) if spec_path.is_file() else None
                return info, spec_dict
            except BaseException as error:
                self._fail(error)

    def fed_extract(self, *, base_buffers=None, include_optimizer=True, include_ema=False):
        """Extract strictly trainable state from rank 0 via zero-pickle attempt-local file."""
        from .federated.island import read_payload_file, write_payload_file
        attempt_dir = self._fed_attempt_dir()
        with tempfile.TemporaryDirectory(prefix='.fed-extract-', dir=attempt_dir) as tmp:
            out_path = Path(tmp) / 'state.hgfd'
            payload = {
                'path': str(out_path),
                'include_optimizer': bool(include_optimizer),
                'include_ema': bool(include_ema),
                'base_buffers_path': None,
            }
            if base_buffers is not None:
                bb_path = Path(tmp) / 'base_buffers.hgfd'
                write_payload_file(bb_path, base_buffers)
                payload['base_buffers_path'] = str(bb_path)
            results = self._results(self._command('fed-extract', payload), expected_step=self.step)
            try:
                self.service.assert_healthy()
                if results[0].get('path') != str(out_path) or not out_path.is_file():
                    raise ValueError('Replicated federated extract did not produce expected payload file')
                return read_payload_file(out_path)
            except BaseException as error:
                self._fail(error)

    def fed_apply(
        self,
        state_wire_dict,
        *,
        sync_step=None,
        sync_optimizer_mode='merge',
        apply_ema=False,
        ema_update_decay=None,
        engine_sync_role='worker',
    ):
        """Apply a TrainableState wire dict on rank 0 and broadcast bit-identically across island ranks."""
        from .federated.island import write_payload_file
        attempt_dir = self._fed_attempt_dir()
        expected_step = int(sync_step) if sync_step is not None else self.step
        with tempfile.TemporaryDirectory(prefix='.fed-apply-', dir=attempt_dir) as tmp:
            in_path = Path(tmp) / 'state.hgfd'
            write_payload_file(in_path, state_wire_dict)
            results = self._results(
                self._command('fed-apply', {
                    'path': str(in_path),
                    'sync_step': None if sync_step is None else int(sync_step),
                    'sync_optimizer_mode': str(sync_optimizer_mode),
                    'apply_ema': bool(apply_ema),
                    'ema_update_decay': None if ema_update_decay is None else float(ema_update_decay),
                    'engine_sync_role': engine_sync_role,
                }),
                expected_step=expected_step,
            )
            try:
                self.service.assert_healthy()
                self.step = int(results[0]['step'])
            except BaseException as error:
                self._fail(error)

    def fed_extract_engine_state(self):
        """Extract optional engine sync state from rank 0 via zero-pickle attempt-local file."""
        from .federated.island import read_payload_file
        attempt_dir = self._fed_attempt_dir()
        with tempfile.TemporaryDirectory(prefix='.fed-engine-extract-', dir=attempt_dir) as tmp:
            out_path = Path(tmp) / 'engine_state.hgfd'
            results = self._results(
                self._command('fed-engine-extract', {'path': str(out_path)}),
                expected_step=self.step,
            )
            try:
                self.service.assert_healthy()
                if not results[0].get('has_state'):
                    return None
                if results[0].get('path') != str(out_path) or not out_path.is_file():
                    raise ValueError('Replicated federated engine extract did not produce expected payload file')
                return read_payload_file(out_path)
            except BaseException as error:
                self._fail(error)

    def fed_apply_engine_state(self, engine_state, *, role='master', weight=1.0):
        """Apply optional engine sync state across all island ranks."""
        from .federated.island import write_payload_file
        attempt_dir = self._fed_attempt_dir()
        with tempfile.TemporaryDirectory(prefix='.fed-engine-apply-', dir=attempt_dir) as tmp:
            in_path = Path(tmp) / 'engine_state.hgfd'
            write_payload_file(in_path, engine_state)
            self._results(
                self._command('fed-engine-apply', {
                    'path': str(in_path),
                    'role': str(role),
                    'weight': float(weight),
                }),
                expected_step=self.step,
            )
            try:
                self.service.assert_healthy()
            except BaseException as error:
                self._fail(error)

    def fed_reverse_apply(
        self,
        master_wire_dict,
        snap_params,
        *,
        snap_buffers=None,
        alpha=1.0,
        sync_step=None,
        sync_optimizer_mode='local',
        apply_ema=True,
    ):
        """Compute GPU-direct reverse-merge on rank 0 and broadcast bit-identically across island ranks."""
        from .federated.island import write_payload_file
        attempt_dir = self._fed_attempt_dir()
        expected_step = int(sync_step) if sync_step is not None else self.step
        with tempfile.TemporaryDirectory(prefix='.fed-reverse-apply-', dir=attempt_dir) as tmp:
            in_path = Path(tmp) / 'reverse_apply.hgfd'
            write_payload_file(
                in_path,
                {
                    'master': master_wire_dict,
                    'snap_params': dict(snap_params),
                    'snap_buffers': {} if snap_buffers is None else dict(snap_buffers),
                    'alpha': float(alpha),
                    'sync_optimizer_mode': str(sync_optimizer_mode),
                    'apply_ema': bool(apply_ema),
                },
            )
            results = self._results(
                self._command('fed-reverse-apply', {
                    'path': str(in_path),
                    'alpha': float(alpha),
                    'sync_step': None if sync_step is None else int(sync_step),
                    'sync_optimizer_mode': str(sync_optimizer_mode),
                    'apply_ema': bool(apply_ema),
                }),
                expected_step=expected_step,
            )
            try:
                self.service.assert_healthy()
                self.step = int(results[0]['step'])
            except BaseException as error:
                self._fail(error)

    def fed_seed(self, worker_id, *, stream_epoch=0):
        """Deterministically seed all island ranks for federated ``worker_id``."""
        if type(worker_id) is not int or worker_id < 0:
            raise ValueError(f'worker_id must be a non-negative integer, got {worker_id!r}')
        if type(stream_epoch) is not int or stream_epoch < 0:
            raise ValueError(f'stream_epoch must be a non-negative integer, got {stream_epoch!r}')
        self._results(
            self._command('fed-seed', {'worker_id': int(worker_id), 'stream_epoch': int(stream_epoch)}),
            expected_step=self.step,
        )
        try:
            self.service.assert_healthy()
        except BaseException as error:
            self._fail(error)

    @property
    def inference_available(self):
        return self._inference_available

    def inference(self, bundle_dir, identity):
        results = self._results(self._command('inference', {'bundle_dir': str(bundle_dir), 'identity': identity}), expected_step=self.step)
        try:
            self.service.assert_healthy()
            result = results[0]
            directory = Path(bundle_dir).resolve()
            bundle, sample = Path(result['bundle_path']), Path(result['sample_path'])
            if bundle != directory / 'model.pt' or sample.parent != directory or not bundle.is_file() or not sample.is_file():
                raise ValueError('Invalid completed inference artifact paths')
            return ArtifactResult(bundle_path=bundle, sample_path=sample)
        except BaseException as error:
            self._fail(error)

    def preview(self, run_dir, identity, *, keep):
        from .preview_worker import PreviewWorker
        temporary, error = None, None
        try:
            self.service.assert_healthy()
            if self.preview_busy:
                raise RuntimeError('Preview worker is busy; skip before reserving or capturing another preview')
            if str(Path(run_dir).resolve()) != self.context['run_dir']:
                raise ValueError('Preview run differs from configured attempt')
            if self._previews is None:
                self._previews = PreviewWorker(timeout=self.policy['preview_timeout'])
            temporary = tempfile.TemporaryDirectory(prefix='.preview-', dir=self.context['attempt_dir'])
            snapshot = Path(temporary.name) / 'snapshot.pt'
            results = self._results(self._command('preview-snapshot', {'path': str(snapshot), 'identity': identity}),
                                    expected_step=self.step)
            try:
                descriptor = results[0]['snapshot']
            except BaseException as failure:
                self._fail(failure)
            self._previews.submit(temporary, descriptor, dict(identity), self.step, run_dir, keep)
            temporary = None  # The worker now owns the immutable snapshot directory.
        except BaseException as failure:
            error = failure
        finally:
            if temporary is not None:
                try:
                    temporary.cleanup()
                except BaseException as cleanup:
                    if error is None:
                        error = cleanup
                    elif hasattr(error, 'add_note'):
                        error.add_note(f'Preview cleanup also failed: {cleanup}')
            # Cover capture, rendering, publication AND temporary cleanup. Optional
            # observer failures cannot hide a dead/poisoned training group, and
            # cleanup must never replace an original fatal error or interrupt.
            try:
                if self._poisoned:
                    raise FatalExecutionError('Training group was poisoned during preview capture')
                self.service.assert_healthy()
            except BaseException as health:
                self._fail(error if isinstance(error, (FatalExecutionError, KeyboardInterrupt, SystemExit)) else health)
        if error is not None:
            raise error

    def evaluation_snapshot(self, run_dir, identity):
        """Capture an immutable rank-zero EMA snapshot at a complete boundary.

        The evaluation scheduler owns the returned temporary directory. Failure
        before handoff always cleans it; rank failure poisons the training group.
        """
        temporary = None
        try:
            if (self.context is None or str(Path(run_dir).resolve()) != self.context['run_dir']
                    or not isinstance(identity, dict)
                    or any(type(identity.get(key)) is not type(self.context[key])
                           or identity.get(key) != self.context[key]
                           for key in ('run_id', 'attempt_id', 'attempt_index'))
                    or not isinstance(identity.get('evaluation_id'), str) or not identity['evaluation_id']):
                raise ValueError('Evaluation snapshot run or identity differs from configured attempt')
            if self._closed or self._poisoned or self.service is None:
                raise FatalExecutionError('Replicated execution is closed or poisoned')
            self.service.assert_healthy()
            temporary = tempfile.TemporaryDirectory(prefix='.evaluation-', dir=self.context['attempt_dir'])
            path = Path(temporary.name) / 'snapshot.pt'
            results = self._results(self._command('evaluation-snapshot',
                {'path': str(path), 'identity': dict(identity)}), expected_step=self.step)
            try:
                descriptor = results[0]['snapshot']
                if (not isinstance(descriptor, dict) or set(descriptor) != {'bytes', 'sha256'}
                        or type(descriptor['bytes']) is not int or descriptor['bytes'] <= 0
                        or not isinstance(descriptor['sha256'], str) or len(descriptor['sha256']) != 64
                        or any(char not in '0123456789abcdef' for char in descriptor['sha256'])
                        or path.is_symlink() or not path.is_file() or path.stat().st_size != descriptor['bytes']):
                    raise ValueError('Invalid evaluation snapshot descriptor or file')
                self.service.assert_healthy()
            except BaseException as failure:
                self._fail(failure)
            result = {'temporary': temporary, 'descriptor': dict(descriptor)}
            temporary = None
            return result
        except BaseException as error:
            if temporary is not None:
                try:
                    temporary.cleanup()
                except BaseException as cleanup:
                    if hasattr(error, 'add_note'):
                        error.add_note(f'Evaluation snapshot cleanup also failed: {cleanup}')
            # Optional evaluation errors cannot hide a dead numerical group.
            if self.service is not None and not self._closed:
                try:
                    self.service.assert_healthy()
                except BaseException as health:
                    self._fail(error if isinstance(error, (FatalExecutionError, KeyboardInterrupt, SystemExit)) else health)
            raise

    @property
    def preview_busy(self):
        return self._previews is not None and self._previews.busy

    def poll_preview(self, *, wait=False):
        completed, primary = False, None
        try:
            result = self._previews.poll(wait=wait) if self._previews is not None else None
            completed = result is not None
            return PreviewResult(**result) if result is not None else None
        except BaseException as error:
            completed = True
            primary = error
            raise
        finally:
            # A poll with no completed observation must not add a synchronous
            # broker health roundtrip to every training update.
            if completed and self.service is not None and not self._closed:
                try:
                    self.service.assert_healthy()
                except BaseException as health:
                    self._fail(primary if isinstance(primary, (FatalExecutionError, KeyboardInterrupt, SystemExit)) else health)

    def close_previews(self):
        return self.poll_preview(wait=True)

    def abort_previews(self):
        return self._previews.abort() if self._previews is not None else False

    def set_observation_stop(self, stop_requested):
        self._observation_stop_requested = stop_requested

    def observe(self, callback, event):
        # The controller's local warning wrapper is intentionally not sent to a
        # child. Configure validated the original importable callback once.
        if self.observer is None:
            return
        from .bounded_cli_output import CLIProgress
        if type(self.observer) is CLIProgress:
            # Numerical commands already validate worker health. Delivering
            # bounded text does not require another synchronous broker request.
            self.observer.deliver(event)
            return
        if isinstance(self.observer, AsyncBoundedObserver):
            # Numerical commands already detect rank failure. A background
            # observer does not justify another synchronous health roundtrip.
            if event['event'] in ('complete', 'stopped', 'failed', 'interrupted'):
                self.observer.finish(event, stop_requested=self._observation_stop_requested)
                return None
            self.observer.deliver(event)
            stop_sig = self.observer.pop_stop() if hasattr(self.observer, 'pop_stop') else None
            if stop_sig is not None:
                if stop_sig.get('kind') == 'exception':
                    from .api import StopTraining
                    raise StopTraining(stop_sig.get('reason') or 'early_stop')
                return False
            return None
        primary = None
        try:
            self.observer.deliver(event)
            stop_sig = getattr(self.observer, 'last_stop', None)
            if stop_sig is not None and event.get('event') not in ('complete', 'stopped', 'failed', 'interrupted'):
                if stop_sig.get('kind') == 'exception':
                    from .api import StopTraining
                    raise StopTraining(stop_sig.get('reason') or 'early_stop')
                return False
        except BaseException as error:
            primary = error
            raise
        finally:
            # Terminal callbacks run after numerical shutdown. During training,
            # even a failed optional callback must not hide a failed rank.
            if self.service is not None and not self._closed:
                try:
                    self.service.assert_healthy()
                except BaseException as error:
                    self._fail(primary if isinstance(primary, (KeyboardInterrupt, SystemExit, FatalExecutionError)) else error)

    def observation_status(self):
        if isinstance(self.observer, AsyncBoundedObserver):
            return self.observer.statistics()

    def close_observers(self):
        if isinstance(self.observer, AsyncBoundedObserver):
            self.observer.close()

    def shutdown(self):
        if self._closed:
            return
        try:
            self.abort_previews()
        finally:
            self._shutdown_training()

    def _shutdown_training(self):
        self._closed = True
        try:
            if self.service is not None:
                if self._poisoned:
                    self.service.abort()
                else:
                    self.service.close()
        finally:
            self._cleanup_fed_ipc_dir()
            if self.authority is not None:
                self.authority.close()


def run_train(config_path, run_dir, steps=None, *, profile, service_policy=None,
              checkpoint_every=1000, max_seconds=None, stop_after_steps=None,
              on_event=None, preview_every='auto', preview_keep=None, preview_keep_source=None,
              preview_name=None, init_spec=None, mirror=None):
    """Internal shared-controller training; numerical imports remain in workers."""
    config = _normalize_runner_config(config_path)
    resolved_profile = _resolve_profile(profile, config)
    if resolved_profile['execution'].get('node_rank', 0) > 0:
        return run_follower(config, run_dir, steps, profile=resolved_profile, service_policy=service_policy)
    validate_checkpoint_cadence(resolved_profile, checkpoint_every)
    _warn_experimental(resolved_profile)
    from .run_controller import run_train as controller_train
    from .previews import sample_name
    mirror_kw = {'mirror': mirror} if mirror is not None else {}
    return controller_train(config, run_dir, steps, checkpoint_every=checkpoint_every,
        max_seconds=max_seconds, stop_after_steps=stop_after_steps, on_event=on_event,
        preview_every=preview_every, preview_keep=preview_keep,
        preview_keep_source=preview_keep_source,
        preview_name=sample_name(preview_name),
        init_spec=init_spec,
        execution_factory=ReplicatedExecutionFactory(resolved_profile, service_policy=service_policy, init_spec=init_spec),
        **mirror_kw)


def run_follower(config, run_dir, steps=None, *, profile, service_policy=None,
                 checkpoint=None, checkpoint_every=None, max_seconds=None, stop_after_steps=None):
    """Experimental follower node: mirror node 0's commands without a schedule of its own.

    Node 0 alone owns the run lock, metadata, checkpoint publication, previews,
    evaluations, requests, time limits and resume selection; controls such as
    ``checkpoint_every``, ``max_seconds`` or ``checkpoint`` are accepted for
    command-line symmetry and ignored here. ``steps`` must match node 0, whose
    workers agree on the configuration fingerprint. Every node needs the same
    run directory path (a shared filesystem) for distributed checkpoints.
    """
    from .run_controller import AttemptContext
    config = _normalize_runner_config(config)
    if steps is not None and config['training']['steps'] != steps:
        raw = config_values(config)
        raw['training']['steps'] = steps
        config = resolve_config(raw)
    profile = _resolve_profile(profile, config)
    node_rank = profile['execution']['node_rank']
    if node_rank < 1:
        raise ValueError('run_follower requires a follower node profile (execution.node_rank > 0)')
    _warn_experimental(profile)
    execution = ReplicatedExecution(config, profile, service_policy=service_policy)
    run_dir = Path(run_dir).resolve()
    # Local service identity only; workers adopt node 0's run_id when they start.
    attempt_id = f"attempt-follower-node{node_rank}"
    context = AttemptContext('follower', attempt_id, 1, run_dir, run_dir / '.follower')
    execution.configure_attempt(context, preview_every=0, on_event=None)
    try:
        commands = execution.follow()
    finally:
        execution.shutdown()
    return {'status': 'completed', 'node_rank': node_rank, 'commands': commands}


def run_resume(run_dir, checkpoint=None, config_path=None, *, profile=None, service_policy=None,
               checkpoint_every=None, max_seconds=None, stop_after_steps=None,
               on_event=None, preview_every=None, preview_keep=None, preview_keep_source=None,
               preview_name=None, steps=None, require_same_config=False,
               allow_device_change=False, allow_batch_size_change=False,
               allow_dependency_change=False, mirror=None):
    """Internal replicated resume supporting fixed-topology and elastic cross-topology migration."""
    manifest = json.loads((Path(run_dir) / 'manifest.json').read_text()) if (Path(run_dir) / 'manifest.json').exists() else {}
    if profile is None:
        execution = manifest.get('execution', {})
        if execution.get('name') not in ('cpu-replicated-gloo', 'cuda-replicated-nccl'):
            raise ValueError('Run has no supported replicated execution identity')
        from .execution_profiles import profile_from_execution
        profile = profile_from_execution(execution)
    config = load_config(config_path) if config_path is not None else resolve_config(manifest.get('config', {}))
    resolved_profile = _resolve_profile(profile, config)
    if resolved_profile['execution'].get('node_rank', 0) > 0:
        return run_follower(config, run_dir, steps, profile=resolved_profile, service_policy=service_policy)
    validate_checkpoint_cadence(resolved_profile, manifest.get('checkpoint_every', 1000) if checkpoint_every is None else checkpoint_every)
    _warn_experimental(resolved_profile)
    from .run_controller import run_resume as controller_resume
    mirror_kw = {'mirror': mirror} if mirror is not None else {}
    return controller_resume(run_dir, checkpoint, config_path, checkpoint_every=checkpoint_every,
        max_seconds=max_seconds, stop_after_steps=stop_after_steps, on_event=on_event,
        preview_every=preview_every, preview_keep=preview_keep,
        preview_keep_source=preview_keep_source, preview_name=preview_name,
        steps=steps, require_same_config=require_same_config,
        allow_device_change=allow_device_change, allow_batch_size_change=allow_batch_size_change,
        allow_dependency_change=allow_dependency_change,
        execution_factory=ReplicatedExecutionFactory(resolved_profile, service_policy=service_policy),
        **mirror_kw)
