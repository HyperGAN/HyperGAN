"""Synchronous native CPU/CUDA adapter; numerical state stays on this side."""
from pathlib import Path
import copy
from types import SimpleNamespace

import torch

from .checkpoints import (
    capture_rng,
    read_checkpoint,
    resolve_resume_checkpoint_dir,
    restore_rng,
    restore_trainer,
    restore_trainer_cross_topology,
    write_checkpoint,
)
from .checkpoint_compatibility import (
    CURRENT_VERSION,
    format_topology_change_warning,
    validate_implementation,
    validate_runtime,
)
from .config import config_values, fingerprint, resume_compatible
from .engine import resolve_engine
from .metrics import validate_trainer_update_scalars
from .main_guard import require_main_guard
from .run_controller import ArtifactResult, CompletedUpdate, ExecutionInfo, FatalExecutionError, PreviewResult, Restored
from .training_flops import TrainingFlopEstimate
from .training import ReferenceTrainer, _implementation, _recovery_contract, apply_backend_policy, runtime_info, source_info
from .recipes import execution_device


class SingleProcessExecution:
    supports_elastic_resume = True

    def __init__(self, config, *, init_spec=None):
        self._config = config
        self._init_spec = dict(init_spec) if init_spec is not None else None
        apply_backend_policy(config)
        self._device = execution_device(config['training']['device'])
        self._engine = None
        self._trainer = None
        self._last_batch = None
        self._flops = TrainingFlopEstimate()
        self._previous_threads = None
        self._previous_device = None
        self._ready = False
        self._closed = False
        self._previews = None

    def environment(self):
        # Runtime metadata records the thread count training runs with.
        self._pin_threads()
        return {'runtime': runtime_info(self._device), 'source': source_info(self._config)}

    def _pin_threads(self):
        # Shutdown restores the caller's thread count; never pin again after it.
        if self._previous_threads is None and not self._closed:
            self._previous_threads = torch.get_num_threads()
            torch.set_num_threads(1)

    def _open(self):
        if self._closed:
            raise RuntimeError('Execution has already shut down')
        self._pin_threads()
        if self._trainer is None:
            device = self._device
            if device.type == 'cuda':
                self._previous_device = torch.cuda.current_device()
                torch.cuda.set_device(device)
            self._engine = resolve_engine(self._config)
            self._trainer = self._engine.create_trainer(self._config)
            self._ready = True

    def _boundary(self):
        if self._closed or not self._ready:
            raise RuntimeError('Execution is not at a complete update boundary')

    def start(self):
        self._open()
        rng = capture_rng()
        streams = {name: value.get_state() for name, value in self._trainer.streams.items()}
        init_receipt = None
        try:
            if self._init_spec is not None:
                from .weight_transfer import apply_init_transfer, resolve_init_source
                source = resolve_init_source(self._init_spec['checkpoint_path'])
                init_receipt = apply_init_transfer(
                    self._trainer,
                    source,
                    optimizer_mode=self._init_spec['optimizer_mode'],
                    ema_mode=self._init_spec['ema_mode'],
                    min_similarity=self._init_spec.get('min_similarity', 0.45),
                    strict_ambiguous=bool(self._init_spec.get('strict_ambiguous', False)),
                )
                if self._device.type == 'cuda':
                    torch.cuda.synchronize(self._device)
            contract, reasons = _recovery_contract(self._trainer)
            metadata = {'config': config_values(self._config), 'config_sha256': fingerprint(self._config),
                        'runtime': runtime_info(self._trainer.device), 'data_contract': contract,
                        'implementation': _implementation(self._trainer),
                        'hypergan_checkpoint_version': CURRENT_VERSION, 'source': source_info(self._config)}
        finally:
            restore_rng(rng)
            for name, state in streams.items():
                self._trainer.streams[name].set_state(state)
        return ExecutionInfo(step=self._trainer.step, data_identity=contract['identity'],
                             recovery_reasons=reasons, checkpoint_metadata=metadata,
                             environment={'runtime': runtime_info(self._trainer.device), 'source': source_info(self._config)},
                             model=self._model_description(), init_transfer=init_receipt)

    def _model_description(self):
        from .model_description import record_networks
        try:
            return record_networks(self._trainer.graph, fingerprint(self._config))
        except Exception as exc:  # advisory viewer detail; never fail the attempt for it
            import warnings
            warnings.warn(f'Network description unavailable: {exc}', RuntimeWarning)
            return None

    def restore(self, run_dir, checkpoint, run_id, config_sha256, *, allow_dependency_change=False):
        import json
        manifest_path = Path(run_dir) / 'manifest.json'
        run_manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
        target, pointer = resolve_resume_checkpoint_dir(run_dir, checkpoint, run_manifest=run_manifest)
        ckpt_manifest = target / 'manifest.json'
        ckpt_info = json.loads(ckpt_manifest.read_text(encoding='utf-8')) if ckpt_manifest.is_file() else {}
        is_distributed = (
            target.parent.name == 'distributed-checkpoints'
            or (isinstance(ckpt_info, dict) and ckpt_info.get('kind') == 'hypergan-distributed-training-checkpoint')
        )
        if is_distributed:
            from .distributed_checkpoints import read_distributed_checkpoint_for_elastic
            target, info, identity, state = read_distributed_checkpoint_for_elastic(run_dir, target, run_id)
            if pointer is not None and pointer.get('step') != info['step']:
                raise ValueError('Checkpoint pointer step differs from generation')
            saved_topology = identity.get('topology')
        else:
            target, info, state = read_checkpoint(run_dir, target)
            if pointer is not None and pointer.get('step') != info['step']:
                raise ValueError('Checkpoint pointer step differs from generation')
            if info['run_id'] != run_id:
                raise ValueError('Checkpoint belongs to a different run')
            identity = info
            saved_topology = None

        if fingerprint(self._config) != config_sha256:
            saved = json.loads((Path(run_dir) / 'manifest.json').read_text())['config']
            compat = resume_compatible(
                self._config, saved, allow_device_change=True, allow_batch_size_change=True
            )
            if not compat or fingerprint(saved) != config_sha256:
                diffs = getattr(compat, 'differences', ())
                hint = (
                    f' To warm-start a modified architecture from this run\'s weights, run: '
                    f'hypergan train <new.toml> --init-from {run_dir}'
                    if any(d == 'components' or d.startswith('components.') for d in diffs)
                    else ''
                )
                raise ValueError('Resume configuration differs from the run manifest' + hint)
        if fingerprint(self._config) != identity['config_sha256']:
            compat = resume_compatible(
                self._config, identity['config'], allow_device_change=True, allow_batch_size_change=True
            )
            if not compat or fingerprint(identity['config']) != identity['config_sha256']:
                diffs = getattr(compat, 'differences', ())
                hint = (
                    f' To warm-start a modified architecture from this run\'s weights, run: '
                    f'hypergan train <new.toml> --init-from {run_dir}'
                    if any(d == 'components' or d.startswith('components.') for d in diffs)
                    else ''
                )
                raise ValueError('Resume configuration differs from checkpoint; only an increased '
                                 'training.steps with unchanged constant learning rate (lr_floor=1), or enabling '
                                 'pinned training-image skipping, or changing its pixel cache, is allowed' + hint)
        apply_backend_policy(self._config)
        self._pin_threads()
        # Warns on stderr as it is detected; the controller also records them on
        # the run so the owner can read them after the attempt has scrolled past.
        current_runtime = runtime_info(self._config['training']['device'])
        saved_device = identity['config']['training']['device']
        current_device = self._config['training']['device']
        device_type_changed = saved_device.split(':')[0] != current_device.split(':')[0]
        batch_size_changed = identity['config']['training']['batch_size'] != self._config['training']['batch_size']
        is_cross_topology = is_distributed or device_type_changed or batch_size_changed

        migration = {}
        if (isinstance(identity['runtime'], dict)
                and (identity['runtime'].get('particlegan'), current_runtime.get('particlegan')) == ('0.5.0', '0.6.0')):
            self._open()
            migration = {'saved_implementation': identity['implementation'],
                         'current_implementation': _implementation(self._trainer)}
        runtime_warnings = list(
            validate_runtime(
                identity['runtime'],
                current_runtime,
                elastic_topology=is_cross_topology,
                allow_dependency_change=allow_dependency_change,
                **migration,
            )
            or ()
        )
        self._open()
        contract, reasons = _recovery_contract(self._trainer)
        if reasons:
            raise ValueError('Recovery unsupported: ' + '; '.join(reasons))
        if contract != identity['data_contract']:
            from .data import identity_change_hint
            saved = identity['data_contract'] if isinstance(identity['data_contract'], dict) else {}
            raise ValueError('Resume data identity or state protocol differs from checkpoint'
                             + identity_change_hint(saved.get('identity'), contract['identity']))
        if allow_dependency_change:
            runtime_warnings.extend(
                validate_implementation(
                    identity['implementation'],
                    _implementation(self._trainer),
                    allow_dependency_change=True,
                )
                or ()
            )
        else:
            validate_implementation(identity['implementation'], _implementation(self._trainer))
        self._ready = False
        if is_cross_topology:
            self._last_batch = restore_trainer_cross_topology(self._trainer, state, rank=0, world_size=1)
            topo_warning = format_topology_change_warning(
                saved_topology,
                None,
                saved_device=saved_device,
                current_device=current_device,
                step=self._trainer.step,
                emit=True,
            )
            runtime_warnings.append(topo_warning)
        else:
            self._last_batch = restore_trainer(self._trainer, state)
        if self._device.type == 'cuda':
            torch.cuda.synchronize(self._device)
        self._ready = True
        return Restored(checkpoint_path=target, step=self._trainer.step,
                        warnings=tuple(runtime_warnings))

    def update(self):
        self._boundary()
        self._ready = False
        row, self._last_batch = self._flops.update(self._trainer)
        validate_trainer_update_scalars(self._trainer, self._engine, row, len(self._config["objectives"]))
        self._ready = True
        return CompletedUpdate(step=self._trainer.step, metrics=row, estimated_flops=self._flops.per_update)

    def checkpoint(self, run_dir, metadata):
        self._boundary()
        if self._trainer.device.type == 'cuda':
            torch.cuda.synchronize(self._trainer.device)
        return write_checkpoint(run_dir, self._trainer, self._last_batch, metadata)

    def preview(self, run_dir, identity, *, keep):
        from .preview_snapshot import capture_snapshot_state
        from .preview_worker import PreviewWorker
        self._boundary()
        if self.preview_busy:
            raise RuntimeError('Preview worker is busy; skip before reserving or capturing another preview')
        if self._previews is None:
            require_main_guard('Previews')
            self._previews = PreviewWorker()
        snapshot = capture_snapshot_state(self._trainer, self._last_batch, identity)
        self._previews.submit(None, None, dict(identity), self._trainer.step, run_dir, keep,
                              snapshot_state=snapshot)

    def evaluation_snapshot(self, run_dir, identity):
        from .evaluation_snapshot import capture_evaluation_state
        self._boundary()
        require_main_guard('Interval evaluations')
        return {'state': capture_evaluation_state(self._trainer, identity)}

    def release_evaluation_memory(self):
        """Return unused cached CUDA blocks before a paused same-GPU evaluator starts."""
        if self._device.type == 'cuda' and torch.cuda.is_initialized():
            torch.cuda.synchronize(self._device)
            torch.cuda.empty_cache()

    @property
    def preview_busy(self):
        return self._previews is not None and self._previews.busy

    def poll_preview(self, *, wait=False):
        result = self._previews.poll(wait=wait) if self._previews is not None else None
        return PreviewResult(**result) if result is not None else None

    def close_previews(self):
        return self.poll_preview(wait=True)

    def abort_previews(self):
        return self._previews.abort() if self._previews is not None else False

    @property
    def inference_available(self):
        return self._last_batch is not None

    def inference(self, bundle_dir, identity):
        from .artifacts import save_bundle, sample
        self._boundary()
        rng = capture_rng()
        streams = {name: value.get_state() for name, value in self._trainer.streams.items()}
        try:
            snapshot = SimpleNamespace(config=copy.deepcopy(self._config), step=self._trainer.step,
                ema_graph=copy.deepcopy(self._trainer.ema_graph), ema_prior=copy.deepcopy(self._trainer.ema_prior),
                artifact_identity=copy.deepcopy(identity))
            save_bundle(bundle_dir, snapshot, copy.deepcopy(self._last_batch))
            sample_path = sample(bundle_dir, count=self._config['sampling']['count'], seed=self._config['sampling']['seed'])
        finally:
            restore_rng(rng)
            for name, state in streams.items():
                self._trainer.streams[name].set_state(state)
        return ArtifactResult(bundle_path=Path(bundle_dir) / 'model.pt', sample_path=sample_path)

    def observe(self, callback, event):
        from .bounded_cli_output import CLIProgress
        # The internal sink only submits bounded text and refreshes console
        # policy. It cannot touch numerical state, so avoid copying/restoring
        # Python, NumPy and every visible CUDA RNG on each progress event.
        if type(callback) is CLIProgress:
            callback(event)
            return
        rng, threads = capture_rng(), torch.get_num_threads()
        device = torch.cuda.current_device() if torch.cuda.is_initialized() else None
        try:
            callback(event)
        finally:
            restore_rng(rng)
            if device is not None:
                torch.cuda.set_device(device)
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)

    def shutdown(self):
        if self._closed:
            return
        try:
            self.abort_previews()
        finally:
            self._shutdown_training()

    def _shutdown_training(self):
        self._closed = True
        self._ready = False
        if self._trainer is not None:
            close = getattr(self._trainer.data, 'close', None)
            if callable(close):
                close()
        if self._previous_device is not None:
            torch.cuda.set_device(self._previous_device)
            self._previous_device = None
        if self._previous_threads is not None:
            torch.set_num_threads(self._previous_threads)
            self._previous_threads = None
