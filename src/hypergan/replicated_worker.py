"""Numerical side of the internal replicated execution adapter.

Only the supervised rank imports this module. No handler publishes a canonical
training checkpoint; the parent owns that authority and the run lock.

On follower nodes of an experimental multi-node group, ranks receive node 0's
commands and payloads unchanged. They take part in every collective but never
validate or write node 0's attempt-local preview, evaluation or inference paths.

Inference has a command deadline and post-write file size checks, not a sandbox
or an allocation bound for custom Python. Rank zero retains its numerical process group;
collective-dependent inference fails the job rather than involving idle peers.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch

from .checkpoints import capture_rng, restore_rng
from .config import resolve_config
from .distributed_checkpoints import (distributed_checkpoint_identity, distributed_runtime_info,
    prepare_distributed_checkpoint, restore_distributed_checkpoint)
from .engine import resolve_engine
from .training_flops import TrainingFlopEstimate
from .training import _recovery_contract, source_info
from .replicated_execution import MAX_SAMPLE_COUNT

MAX_INFORMATION_BYTES = 192 * 1024
MAX_BUNDLE_BYTES = 1024 * 1024 * 1024
MAX_SAMPLE_BYTES = 64 * 1024 * 1024



def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _ready(state):
    trainer = state['trainer']
    if not trainer.checkpoint_ready or trainer._poisoned:
        raise RuntimeError('Replicated execution is not at a complete update boundary')
    if torch.get_num_threads() != 1 or torch.get_default_dtype() != torch.float32:
        raise ValueError('Replicated execution requires one CPU thread and float32 default dtype')
    if trainer.device.type == 'cuda':
        local_rank = trainer.rank % trainer.ranks_per_node
        if torch.cuda.current_device() != local_rank:
            raise ValueError('Replicated CUDA worker no longer owns its assigned current device')
        torch.cuda.synchronize(trainer.device)
    return {'step': trainer.step, 'ready': True, 'inference_available': state['batch'] is not None}


def _node_0_context(trainer, context):
    """Followers adopt node 0's run identity."""
    leader = trainer._exchange('multi-node run identity',
                               {'run_id': context.get('run_id'), 'run_dir': context.get('run_dir')})[0]
    return context if leader.get('run_id') == context.get('run_id') else dict(context, run_id=leader.get('run_id'))


def _maybe_record_model(state):
    """Rank 0 on Node 0 records <run_dir>/model.json for Web Observatory visualization."""
    if state.get('follower') or state.get('rank', -1) != 0:
        return
    run_dir = state.get('context', {}).get('run_dir')
    if not run_dir:
        return
    model_path = Path(run_dir) / 'model.json'
    if model_path.is_file():
        return
    try:
        from .model_description import record_networks
        from .config import fingerprint
        from .run_state import atomic_json
        trainer = state['trainer']
        model_doc = record_networks(trainer.graph, fingerprint(trainer.config))
        atomic_json(model_path, model_doc)
    except Exception as exc:
        import warnings
        warnings.warn(f'Network description was not recorded: {exc}', RuntimeWarning)


def create_worker(rank, world_size, config, execution, context):
    resolved = resolve_config(config)
    engine = resolve_engine(resolved)
    trainer = engine.create_replicated_trainer(
        resolved,
        world_size=world_size,
        accumulation_steps=execution['accumulation_steps'],
        execution=execution,
    )
    if any(trainer.strategy_info.get(key) != value for key, value in execution.items()):
        raise ValueError('Actual replicated strategy differs from resolved execution profile')
    if execution.get('nodes', 1) > 1:
        context = _node_0_context(trainer, context)
    state = {'rank': rank, 'trainer': trainer, 'batch': None, 'context': context, 'execution': execution,
             'follower': execution.get('node_rank', 0) > 0, 'flops': TrainingFlopEstimate()}
    _maybe_record_model(state)
    return state


def _information(state):
    trainer = state['trainer']
    rng = capture_rng()
    streams = {name: stream.get_state() for name, stream in trainer.streams.items()}
    try:
        contract, reasons = _recovery_contract(trainer)
        identity = distributed_checkpoint_identity(trainer) if not reasons else None
        runtime = distributed_runtime_info(trainer)
        info = {'data_identity': contract['identity'], 'recovery_reasons': reasons,
                'identity': identity, 'environment': {'runtime': runtime, 'source': source_info(trainer.config)}}
        if len(_encoded(info)) > MAX_INFORMATION_BYTES:
            raise ValueError(f'Replicated execution identity exceeds the {MAX_INFORMATION_BYTES}-byte command information limit')
        _ready(state)
        return info
    finally:
        restore_rng(rng)
        for name, value in streams.items():
            trainer.streams[name].set_state(value)


def _inference(state, payload):
    trainer = state['trainer']
    context = state['context']
    if state.get('follower'):
        return _ready(state)  # Only global rank zero renders, inside node 0's attempt.
    directory = Path(context['attempt_dir']) / 'inference'
    if payload['bundle_dir'] != str(directory) or payload['identity']['run_id'] != context['run_id'] or payload['identity']['attempt_id'] != context['attempt_id']:
        raise ValueError('Inference destination or identity differs from the current attempt')
    if state['batch'] is None:
        raise ValueError('Inference requires a completed training batch')
    if trainer.config['sampling']['count'] > MAX_SAMPLE_COUNT:
        raise ValueError(f'Replicated final inference sample count exceeds {MAX_SAMPLE_COUNT}; no samples were truncated')
    if state['rank']:
        return _ready(state)  # Peers wait outside collectives while rank zero renders.
    from .artifacts import save_bundle, sample
    rng, threads = capture_rng(), torch.get_num_threads()
    streams = {name: stream.get_state() for name, stream in trainer.streams.items()}
    try:
        # Module singleton dependencies are not mutable owned numerical state.
        memo = {id(module): module for module in list(sys.modules.values()) if isinstance(module, ModuleType)}
        snapshot = SimpleNamespace(config=copy.deepcopy(trainer.config), step=trainer.step,
            ema_graph=copy.deepcopy(trainer.ema_graph, memo), ema_prior=copy.deepcopy(trainer.ema_prior, memo),
            artifact_identity=copy.deepcopy(payload['identity']))
        batch = copy.deepcopy(state['batch'])
        save_bundle(directory, snapshot, batch)
        if (directory / 'model.pt').stat().st_size > MAX_BUNDLE_BYTES:
            raise ValueError(f'Replicated inference bundle exceeds {MAX_BUNDLE_BYTES} bytes')
        path = sample(directory, count=trainer.config['sampling']['count'], seed=trainer.config['sampling']['seed'])
        if path.stat().st_size > MAX_SAMPLE_BYTES:
            raise ValueError(f'Replicated inference sample exceeds {MAX_SAMPLE_BYTES} bytes')
        return {**_ready(state), 'bundle_path': str(directory / 'model.pt'), 'sample_path': str(path)}
    finally:
        restore_rng(rng)
        for name, value in streams.items():
            trainer.streams[name].set_state(value)
        torch.set_num_threads(threads)


def _validate_fed_attempt_path(context, raw_path, *, must_exist=False):
    path = Path(raw_path)
    allowed_roots = [Path(context['attempt_dir']).resolve()]
    raw_ipc = context.get('fed_ipc_dir')
    if isinstance(raw_ipc, str) and raw_ipc:
        ipc_root = Path(raw_ipc)
        if ipc_root.is_absolute() and not ipc_root.is_symlink() and ipc_root.is_dir():
            allowed_roots.append(ipc_root.resolve())
    if (not path.is_absolute() or path != path.resolve()
            or path.parent.parent not in allowed_roots
            or not path.parent.name.startswith('.fed-')
            or not path.parent.is_dir() or path.parent.is_symlink()
            or path.is_symlink()):
        raise ValueError('Federated payload path differs from the current attempt')
    if must_exist:
        if not path.is_file():
            raise ValueError('Federated payload file is missing')
    elif path.exists():
        raise ValueError('Federated payload destination already exists')
    return path


def handle_command(state, operation, payload):
    trainer, context = state['trainer'], state['context']
    _ready(state)
    if operation == 'describe':
        _maybe_record_model(state)
        info = trainer._phase('execution identity', lambda: _information(state), force=True)
        digest = hashlib.sha256(_encoded(info)).hexdigest()
        peers = trainer._exchange('execution identity digest', digest)
        if any(peer != digest for peer in peers):
            raise ValueError('Ranks disagree on execution runtime/source/data identity')
        ranks_per_node = getattr(trainer, 'ranks_per_node', trainer.world_size)
        return {**_ready(state), 'identity_sha256': digest, **({'information': info} if trainer.rank % ranks_per_node == 0 else {})}
    if operation == 'update':
        metrics, state['batch'] = state['flops'].update(trainer)
        return {**_ready(state), 'metrics': metrics, 'estimated_flops': state['flops'].per_update}
    if operation == 'restore':
        path, info, state['batch'], restore_warnings = restore_distributed_checkpoint(
            context['run_dir'],
            trainer,
            {'run_id': context['run_id']},
            checkpoint=payload['checkpoint'],
            allow_elastic=True,
            return_warnings=True,
            allow_dependency_change=bool(payload.get('allow_dependency_change', False)),
        )
        return {
            **_ready(state),
            'checkpoint_path': str(path),
            'saved_step': info['step'],
            'warnings': list(restore_warnings),
        }
    if operation == 'prepare':
        metadata = payload['metadata']
        if not state.get('follower') and any(metadata[key] != context[key] for key in ('run_id', 'attempt_id')):
            raise ValueError('Checkpoint lineage differs from the immutable worker attempt')
        receipt = prepare_distributed_checkpoint(context['run_dir'], trainer, state['batch'], metadata,
            command_sequence=payload['command_sequence'], controller_id=payload['controller_id'])
        digest = hashlib.sha256(_encoded(receipt)).hexdigest()
        return {**_ready(state), 'receipt_sha256': digest, **({'receipt': receipt} if state['rank'] == 0 else {})}
    if operation == 'inference':
        return _inference(state, payload)
    if operation == 'evaluation-snapshot':
        def validate():
            if state.get('follower'):
                return  # Node 0 validates its own attempt paths.
            identity, path = payload['identity'], Path(payload['path'])
            if (not isinstance(identity, dict)
                    or any(type(identity.get(key)) is not type(context[key])
                           or identity.get(key) != context[key]
                           for key in ('run_id', 'attempt_id', 'attempt_index'))
                    or not isinstance(identity.get('evaluation_id'), str) or not identity['evaluation_id']
                    or not path.is_absolute() or path != path.resolve()
                    or path.name != 'snapshot.pt' or path.parent.parent != Path(context['attempt_dir'])
                    or not path.parent.name.startswith('.evaluation-') or not path.parent.is_dir()
                    or path.parent.is_symlink() or path.exists() or path.is_symlink()):
                raise ValueError('Evaluation snapshot destination or identity differs from the current attempt')

        def capture():
            if state['rank']:
                return None
            from .evaluation_snapshot import capture_evaluation_state
            from .preview_snapshot import write_snapshot
            return write_snapshot(capture_evaluation_state(trainer, payload['identity']), payload['path'])
        try:
            trainer._phase('evaluation snapshot validation', validate, force=True)
            descriptor = trainer._phase('evaluation snapshot', capture, force=True)
            return {**_ready(state), **({'snapshot': descriptor} if state['rank'] == 0 else {})}
        except BaseException:
            trainer._poisoned = True
            trainer.checkpoint_ready = False
            raise
    if operation == 'preview-snapshot':
        def validate():
            if state.get('follower'):
                return  # Node 0 validates its own attempt paths.
            identity, path = payload['identity'], Path(payload['path'])
            if (not isinstance(identity, dict)
                    or any(type(identity.get(key)) is not type(context[key])
                           or identity.get(key) != context[key]
                           for key in ('run_id', 'attempt_id', 'attempt_index'))
                    or ('sample_sequence' in identity
                        and (type(identity['sample_sequence']) is not int or identity['sample_sequence'] < 1))
                    or ('name' in identity
                        and (not isinstance(identity['name'], str) or not identity['name']))
                    or not path.is_absolute() or path != path.resolve()
                    or path.name != 'snapshot.pt' or path.parent.parent != Path(context['attempt_dir'])
                    or not path.parent.name.startswith('.preview-') or not path.parent.is_dir()
                    or path.parent.is_symlink() or path.exists() or path.is_symlink()):
                raise ValueError('Preview snapshot destination or identity differs from the current attempt')
            if state['batch'] is None and trainer.step != 0:
                raise ValueError('Preview capture requires a completed batch after step zero')

        def capture():
            if state.get('follower') or state['rank']:
                return None
            from .preview_snapshot import capture_snapshot
            return capture_snapshot(trainer, state['batch'], payload['identity'], payload['path'])

        try:
            trainer._phase('preview snapshot validation', validate, force=True)
            descriptor = trainer._phase('preview snapshot', capture, force=True)
            return {**_ready(state), **({'snapshot': descriptor} if (not state.get('follower') and state['rank'] == 0) else {})}
        except BaseException:
            trainer._poisoned = True
            trainer.checkpoint_ready = False
            raise
    if operation == 'fed-info':
        from .federated.island import serialize_state_spec, trainer_federated_info
        from .federated.state import FederatedStateSpec
        from .run_state import atomic_json

        def gather_info():
            spec = state.get('fed_spec')
            if spec is None:
                spec = FederatedStateSpec.from_trainer(trainer)
                state['fed_spec'] = spec
            info = trainer_federated_info(trainer, spec)
            if not state.get('follower') and state['rank'] == 0:
                spec_path = payload.get('spec_path') if isinstance(payload, dict) else None
                if spec_path is not None:
                    dest = _validate_fed_attempt_path(context, spec_path, must_exist=False)
                    atomic_json(dest, serialize_state_spec(spec))
            return info

        info = trainer._phase('federated info', gather_info, force=True)
        trainer._agree('federated identity', (info['config_sha256'], info['frozen_sha256']), force=True)
        return {**_ready(state), **({'fed_info': info} if (not state.get('follower') and state['rank'] == 0) else {})}
    if operation == 'fed-extract':
        from .federated.island import read_payload_file, write_payload_file
        from .federated.state import FederatedStateSpec, PinnedHostBufferPool, extract_trainable_state

        trainer.synchronize_replicas()

        def extract():
            spec = state.get('fed_spec')
            if spec is None:
                spec = FederatedStateSpec.from_trainer(trainer)
                state['fed_spec'] = spec
            if state.get('follower') or state['rank'] != 0:
                return None
            pinned_pool = state.get('fed_pinned_pool')
            if pinned_pool is None:
                pinned_pool = PinnedHostBufferPool()
                state['fed_pinned_pool'] = pinned_pool
            dest = _validate_fed_attempt_path(context, payload['path'], must_exist=False)
            base_buffers = None
            bb_path = payload.get('base_buffers_path')
            if bb_path is not None:
                bb_file = _validate_fed_attempt_path(context, bb_path, must_exist=True)
                base_buffers = read_payload_file(bb_file)
            ts = extract_trainable_state(
                trainer,
                spec,
                base_buffers=base_buffers,
                include_optimizer=bool(payload.get('include_optimizer', True)),
                include_ema=bool(payload.get('include_ema', False)),
                pinned_pool=pinned_pool,
            )
            write_payload_file(dest, ts.to_wire_dict())
            return {'path': str(dest), 'stats': ts.stats}

        extracted = trainer._phase('federated extract', extract, force=True)
        return {**_ready(state), **(extracted if extracted is not None else {})}
    if operation == 'fed-apply':
        from .federated.island import apply_replicated_broadcast_state, read_payload_file
        from .federated.state import FederatedStateSpec, TrainableState

        sync_step = payload.get('sync_step')
        sync_optimizer_mode = str(payload.get('sync_optimizer_mode', 'merge'))
        apply_ema = bool(payload.get('apply_ema', False))
        raw_ema_decay = payload.get('ema_update_decay')
        ema_update_decay = None if raw_ema_decay is None else float(raw_ema_decay)
        engine_sync_role = payload.get('engine_sync_role', 'worker')
        trainer._agree(
            'federated apply args',
            (sync_step, sync_optimizer_mode, apply_ema, ema_update_decay, engine_sync_role),
            force=True,
        )

        def load_rank0():
            spec = state.get('fed_spec')
            if spec is None:
                spec = FederatedStateSpec.from_trainer(trainer)
                state['fed_spec'] = spec
            if state.get('follower') or state['rank'] != 0:
                return None
            src = _validate_fed_attempt_path(context, payload['path'], must_exist=True)
            return TrainableState.from_wire_dict(read_payload_file(src))

        # If replicas diverged during an interrupted local-SGD round (e.g. reconnect
        # before sync_every_steps), synchronize local optimizer/EMA/regularizer state
        # first so opt_sync="local" / apply_ema=False still passes strict replica checks.
        if sync_optimizer_mode == 'local' or not apply_ema:
            trainer.synchronize_replicas()

        trainer.checkpoint_ready = False
        try:
            loaded_state = trainer._phase('federated apply load', load_rank0, force=True)
            apply_replicated_broadcast_state(
                trainer,
                state['fed_spec'],
                loaded_state,
                sync_step=sync_step,
                sync_optimizer_mode=sync_optimizer_mode,
                apply_ema=apply_ema,
                ema_update_decay=ema_update_decay,
                engine_sync_role=engine_sync_role,
            )
            trainer.checkpoint_ready = True
            return _ready(state)
        except BaseException:
            trainer._poisoned = True
            trainer.checkpoint_ready = False
            raise
    if operation == 'fed-reverse-apply':
        from .federated.island import apply_replicated_broadcast_state, read_payload_file
        from .federated.state import FederatedStateSpec, TrainableState

        sync_step = payload.get('sync_step')
        alpha = float(payload.get('alpha', 1.0))
        sync_optimizer_mode = str(payload.get('sync_optimizer_mode', 'local'))
        apply_ema = bool(payload.get('apply_ema', True))
        trainer._agree(
            'federated reverse-apply args',
            (sync_step, alpha, sync_optimizer_mode, apply_ema),
            force=True,
        )

        def load_rank0_reverse():
            spec = state.get('fed_spec')
            if spec is None:
                spec = FederatedStateSpec.from_trainer(trainer)
                state['fed_spec'] = spec
            if state.get('follower') or state['rank'] != 0:
                return None, None
            src = _validate_fed_attempt_path(context, payload['path'], must_exist=True)
            bundle = read_payload_file(src)
            if not isinstance(bundle, dict) or 'master' not in bundle or 'snap_params' not in bundle:
                raise ValueError('Invalid fed-reverse-apply payload structure')
            master_state = TrainableState.from_wire_dict(bundle['master'])
            raw_snap_buffers = bundle.get('snap_buffers')
            snap_buffers = dict(raw_snap_buffers) if isinstance(raw_snap_buffers, dict) else {}
            snap_state = TrainableState(params=dict(bundle['snap_params']), buffers=snap_buffers)
            return master_state, snap_state

        # Synchronize intra-island replicas FIRST so local-SGD overlap work is
        # averaged across ranks before GPU-direct reverse-merge on rank 0, and
        # local optimizer/EMA state stays bitwise-identical across ranks.
        if sync_optimizer_mode == 'local' or not apply_ema or alpha > 0.0:
            trainer.synchronize_replicas()

        trainer.checkpoint_ready = False
        try:
            master_state, snap_state = trainer._phase('federated reverse-apply load', load_rank0_reverse, force=True)
            apply_replicated_broadcast_state(
                trainer,
                state['fed_spec'],
                master_state,
                snap_state=snap_state,
                reverse_merge_alpha=alpha,
                sync_step=sync_step,
                sync_optimizer_mode=sync_optimizer_mode,
                apply_ema=apply_ema,
            )
            trainer.checkpoint_ready = True
            return _ready(state)
        except BaseException:
            trainer._poisoned = True
            trainer.checkpoint_ready = False
            raise
    if operation == 'fed-engine-extract':
        from .federated.island import write_payload_file
        from .federated.state import _to_cpu_clone

        trainer.synchronize_replicas()

        def extract_engine():
            if state.get('follower') or state['rank'] != 0:
                return None
            hook = getattr(trainer, 'extract_engine_sync_state', None)
            if not callable(hook):
                return {'has_state': False, 'path': None}
            sync_state = hook()
            if sync_state is None:
                return {'has_state': False, 'path': None}
            if not isinstance(sync_state, dict):
                raise ValueError('trainer.extract_engine_sync_state() must return a dict or None')
            dest = _validate_fed_attempt_path(context, payload['path'], must_exist=False)
            write_payload_file(dest, _to_cpu_clone(sync_state))
            return {'has_state': True, 'path': str(dest)}

        extracted = trainer._phase('federated engine extract', extract_engine, force=True)
        return {**_ready(state), **(extracted if extracted is not None else {})}
    if operation == 'fed-engine-apply':
        import torch.distributed as dist
        from .federated.island import read_payload_file

        role = str(payload.get('role', 'master'))
        weight = float(payload.get('weight', 1.0))
        trainer._agree('federated engine apply args', (role, weight), force=True)

        def load_engine_rank0():
            if state.get('follower') or state['rank'] != 0:
                return None
            src = _validate_fed_attempt_path(context, payload['path'], must_exist=True)
            loaded = read_payload_file(src)
            if not isinstance(loaded, dict):
                raise ValueError('Federated engine sync payload must be a dict')
            return loaded

        trainer.checkpoint_ready = False
        try:
            engine_box = [trainer._phase('federated engine apply load', load_engine_rank0, force=True)]
            dist.broadcast_object_list(engine_box, src=0)
            hook = getattr(trainer, 'apply_engine_sync_state', None)
            if callable(hook) and engine_box[0] is not None:
                hook(copy.deepcopy(engine_box[0]), role=role, weight=weight)
            trainer._synchronize(force=True)
            trainer.checkpoint_ready = True
            return _ready(state)
        except BaseException:
            trainer._poisoned = True
            trainer.checkpoint_ready = False
            raise
    if operation == 'fed-seed':
        from .federated.island import seed_trainer_streams

        worker_id = payload.get('worker_id') if isinstance(payload, dict) else None
        if type(worker_id) is not int or worker_id < 0:
            raise ValueError(f'fed-seed requires a non-negative integer worker_id, got {worker_id!r}')
        stream_epoch = payload.get('stream_epoch', 0) if isinstance(payload, dict) else 0
        if type(stream_epoch) is not int or stream_epoch < 0:
            raise ValueError(f'fed-seed requires a non-negative integer stream_epoch, got {stream_epoch!r}')
        trainer._agree('federated seed worker_id', (worker_id, stream_epoch), force=True)
        trainer._phase(
            'federated seed',
            lambda: seed_trainer_streams(trainer, worker_id, rank=int(trainer.rank), stream_epoch=stream_epoch),
            force=True,
        )
        return _ready(state)
    if operation == 'init-transfer':
        def validate():
            if state.get('follower') or state['rank'] != 0:
                return
            path = Path(payload['receipt_path'])
            attempt_dir = Path(context['attempt_dir']).resolve()
            if (not path.is_absolute() or path != path.resolve()
                    or path.name != 'receipt.json'
                    or path.parent.parent != attempt_dir
                    or not path.parent.name.startswith('.init-transfer-')
                    or not path.parent.is_dir() or path.parent.is_symlink()
                    or path.exists() or path.is_symlink()):
                raise ValueError('Init-transfer receipt path differs from the current attempt')

        def apply():
            from .distributed_checkpoints import _rank_state, _shared_digest
            from .run_state import atomic_json
            from .weight_transfer import apply_init_transfer, resolve_init_source

            if trainer.step != 0:
                raise ValueError('Weight transfer is only supported at step 0')
            rng = capture_rng()
            streams = {name: stream.get_state() for name, stream in trainer.streams.items()}
            try:
                source = resolve_init_source(payload['checkpoint_path'])
                receipt = apply_init_transfer(
                    trainer,
                    source,
                    optimizer_mode=payload['optimizer_mode'],
                    ema_mode=payload['ema_mode'],
                    min_similarity=payload.get('min_similarity', 0.45),
                    strict_ambiguous=bool(payload.get('strict_ambiguous', False)),
                )
                strategy = getattr(trainer, 'aggregation_strategy', None)
                if strategy is not None and callable(getattr(strategy, 'initialize', None)):
                    strategy.initialize()
                if trainer.device.type == 'cuda':
                    torch.cuda.synchronize(trainer.device)
                shared_sha = _shared_digest(_rank_state(trainer, state['batch']))
                receipt_sha = hashlib.sha256(_encoded(receipt)).hexdigest()
                if not state.get('follower') and state['rank'] == 0:
                    atomic_json(Path(payload['receipt_path']), receipt)
                return shared_sha, receipt_sha
            finally:
                restore_rng(rng)
                for name, value in streams.items():
                    trainer.streams[name].set_state(value)

        trainer.checkpoint_ready = False
        try:
            trainer._phase('init-transfer validation', validate, force=True)
            shared_sha, receipt_sha = trainer._phase('init-transfer', apply, force=True)
            peer_digests = trainer._exchange('init-transfer agreement', {'shared': shared_sha, 'receipt': receipt_sha})
            if any(peer != {'shared': shared_sha, 'receipt': receipt_sha} for peer in peer_digests):
                raise ValueError('Ranks disagree on shared numerical state or receipt after --init-from weight transfer')
            trainer.checkpoint_ready = True
            return {**_ready(state), 'shared_sha256': shared_sha, 'receipt_sha256': receipt_sha}
        except BaseException:
            trainer._poisoned = True
            trainer.checkpoint_ready = False
            raise
    raise ValueError(f'Unknown replicated execution operation: {operation}')
