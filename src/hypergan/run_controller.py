"""Shared run policy, independent of numerical trainers and tensor state.

The execution interface is internal. Public training commands remain separate
from adapters that configure a fenced attempt before constructing workers.
"""
from contextlib import nullcontext
import copy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Protocol
import uuid
import warnings

from .config import config_values, fingerprint, load_config, resolve_config, observation_fingerprint, resume_compatible
from .metrics import DEFAULT_METRICS, digest, metric_catalog, publish_catalog, select_metrics, select_preview_metrics, Throughput
from .stream_cadence import (
    AdaptiveMetricCadence,
    DEFAULT_METRIC_MAX_POINTS,
    DEFAULT_METRIC_TARGET_FPS,
    DEFAULT_SUMMARY_MIN_INTERVAL,
    PreviewCadence,
    resolve_metric_cadence_mode,
)
from .previews import DEFAULT_KEEP, DEFAULT_NAME, KEEP_ALL, sample_name
from .metric_plugins import prepare_custom, ScalarMetrics
from ._file_lock import retry_lock
from .run_state import atomic_json, run_lock, sync_directory, validate_event_boundary
from .observation_io import ObservationIO
from .background_poll import BackgroundPoll
from .run_signals import GracefulStop
from .summary import write_summary_json

# How many published preview records the run manifest repeats. Preview
# retention holds far more than this (DEFAULT_KEEP, thinned); the manifest
# carries only a recent tail plus `preview_count` and stays small.
MANIFEST_PREVIEWS = 16


@dataclass(frozen=True)
class ExecutionInfo:
    step: int
    data_identity: dict
    recovery_reasons: list
    checkpoint_metadata: dict
    environment: dict | None = None
    # Advisory per-layer network description (model_description.record_networks),
    # written as <run>/model.json for the viewer; None when the adapter has none.
    model: dict | None = None
    # Full audit receipt when the run was warm-started via --init-from.
    init_transfer: dict | None = None


@dataclass(frozen=True)
class AttemptContext:
    run_id: str
    attempt_id: str
    attempt_index: int
    run_dir: Path
    attempt_dir: Path


class FatalExecutionError(RuntimeError):
    """The execution group is unusable; optional observation must not swallow it."""


class ObserverError(RuntimeError):
    """Optional delivery failed while the execution adapter remains usable."""


@dataclass(frozen=True)
class Restored:
    checkpoint_path: Path
    step: int
    # Qualified-but-accepted resume conditions, already warned where detected.
    warnings: tuple = ()


@dataclass(frozen=True)
class CompletedUpdate:
    step: int
    metrics: dict
    estimated_flops: int | None = None
    extra_events: tuple[dict, ...] = ()


@dataclass(frozen=True)
class PreviewResult:
    record: dict
    index: dict
    errors: list


@dataclass(frozen=True)
class ArtifactResult:
    bundle_path: Path
    sample_path: Path


class Execution(Protocol):
    def environment(self) -> dict: ...
    def start(self) -> ExecutionInfo: ...
    def restore(self, run_dir, checkpoint, run_id, config_sha256) -> Restored: ...
    def update(self) -> CompletedUpdate: ...
    def checkpoint(self, run_dir, metadata) -> Path: ...
    def preview(self, run_dir, identity, *, keep) -> PreviewResult | None: ...
    @property
    def inference_available(self) -> bool: ...
    def inference(self, bundle_dir, identity) -> ArtifactResult: ...
    def observe(self, callback, event) -> None: ...
    def shutdown(self) -> None: ...


PREVIEW_KEEP_EXPLICIT = 'explicit'
PREVIEW_KEEP_DEFAULT = 'default'


def resolve_preview_keep(manifest, preview_keep=None, preview_keep_source=None):
    """Resolve an attempt's preview bound and record how it was chosen.

    A bound the caller passed is explicit. Otherwise a bound an earlier attempt
    stored is inherited only when that attempt marked it explicit: a manifest
    written before this marker existed recorded whatever the default was at the
    time, so it resumes into the current `DEFAULT_KEEP` instead of pinning the
    run to a stale default forever. `hypergan train` on an existing run
    directory and `hypergan resume` both go through this one helper.
    """
    if preview_keep is not None:
        source = (preview_keep_source if preview_keep_source == PREVIEW_KEEP_DEFAULT
                  else PREVIEW_KEEP_EXPLICIT)
        return preview_keep, source
    stored = manifest.get('preview_keep')
    if type(stored) is int and manifest.get('preview_keep_source') == PREVIEW_KEEP_EXPLICIT:
        return stored, PREVIEW_KEEP_EXPLICIT
    return DEFAULT_KEEP, PREVIEW_KEEP_DEFAULT


def _controls(checkpoint_every, max_seconds, stop_after_steps, preview_every=0,
              preview_keep=DEFAULT_KEEP, preview_name=DEFAULT_NAME):
    if preview_every != 'auto' and (type(preview_every) is not int or preview_every < 0):
        raise ValueError("preview_every must be 'auto' or a nonnegative integer (zero disables periodic previews)")
    if type(preview_keep) is not int or preview_keep < KEEP_ALL:
        raise ValueError("preview_keep must be a positive integer, "
                         f"or {KEEP_ALL} to keep every preview")
    sample_name(preview_name)
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError('checkpoint_every must be a positive integer')
    if max_seconds is not None and (type(max_seconds) not in (int, float) or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('max_seconds must be a finite positive number')
    if stop_after_steps is not None and (type(stop_after_steps) is not int or stop_after_steps < 1):
        raise ValueError('stop_after_steps must be a positive integer')


def _with_steps(config, steps):
    """The configuration with an overridden step budget, or unchanged when steps is None.

    Re-resolving through load_config keeps the retention, launch and source
    tables; resolving config_values alone would drop the launch tables.
    """
    if steps is None:
        return config
    return load_config({**config, 'training': {**config['training'], 'steps': steps}})


def _candidate_attempt(run_dir, run_id):
    """Choose identity without writes; existing runs require the caller's lock.

    The index also numbers this attempt's ``launch/NNNN.json`` record, including
    one a re-executing parent already wrote for it.
    """
    from .provenance import determine_attempt
    index = determine_attempt(run_dir)
    identity = f'{index:04d}-{uuid.uuid4().hex}'
    return AttemptContext(run_id, identity, index, run_dir, run_dir / 'attempts' / identity)


def _persist_attempt(context):
    root = context.run_dir / 'attempts'
    root.mkdir(exist_ok=True)
    context.attempt_dir.mkdir()
    sync_directory(root)


def _json_value(value):
    try:
        return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Execution descriptor must contain finite JSON values') from exc


def _preserve_initial_source(run_dir, manifest):
    if 'initial_source' in manifest:
        return
    # Older runs recorded source on each immutable attempt. Check the first
    # historical attempt; missing/invalid history is explicitly a fallback, never
    # evidence that the most recently recorded release started the run.
    root = run_dir / 'attempts'
    candidates = (path for path in root.iterdir()
                  if path.is_dir() and not path.is_symlink()
                  and path.name.split('-')[0].isdigit()) if root.is_dir() else ()
    first = min(candidates, key=lambda path: (int(path.name.split('-')[0]), path.name), default=None)
    if first is not None:
        path = first / 'manifest.json'
        try:
            if path.is_symlink():
                raise ValueError('Attempt manifest must be an ordinary file')
            with path.open('rb') as stream:
                payload = stream.read(16 * 1024 * 1024 + 1)
            if len(payload) > 16 * 1024 * 1024:
                raise ValueError('Attempt manifest exceeds its byte bound')
            original = json.loads(payload)
            if (isinstance(original, dict) and original.get('run_id') == manifest['run_id']
                    and isinstance(original.get('source'), dict)):
                manifest['initial_source'] = _json_value(original['source'])
                manifest['initial_source_origin'] = path.relative_to(run_dir).as_posix()
                return
        except (OSError, ValueError, RecursionError):
            pass
    manifest['initial_source'] = _json_value(manifest.get('source', {}))
    manifest['initial_source_origin'] = 'previous-run-manifest; original attempt unavailable'


def _configure_attempt(execution, context, preview_every, on_event):
    """Optional lightweight hook: no workers, model construction or writes here."""
    hook = getattr(execution, 'configure_attempt', None)
    if hook is None:
        return None
    value = hook(context, preview_every=preview_every, on_event=on_event)
    if (not isinstance(value, dict) or set(value) != {'execution', 'service_policy'}
            or not isinstance(value['execution'], dict) or not isinstance(value['service_policy'], dict)):
        raise ValueError('Attempt configuration requires execution and service_policy dictionaries')
    return _json_value(value)


def _canonical_execution_topology(exec_dict):
    if not isinstance(exec_dict, dict):
        return None
    return {k: v for k, v in exec_dict.items() if k not in ('node_rank', 'rendezvous')}


def _apply_execution(manifest, descriptor, config=None):
    if descriptor is not None:
        manifest.update(descriptor)
        if descriptor['execution'].get('name') != 'cpu-single':
            manifest['qualification']['status'] = 'unqualified'
            # The native stream summary cannot describe rank-specific streams.
            manifest.pop('rng_streams', None)
    else:
        manifest.pop('execution', None)
        manifest.pop('service_policy', None)
        if config is not None and 'rng_streams' not in manifest:
            manifest['rng_streams'] = {
                name: config['training']['seed'] + offset
                for name, offset in [
                    ('data', config['training']['data_seed_offset']),
                    ('prior', config['training']['prior_seed_offset']),
                    ('penalty', 3),
                    ('noise', 5),
                ]
            }
            manifest['rng_streams']['sampling'] = config['sampling']['seed']


def _cleanup_validation_failure(execution):
    try:
        execution.shutdown()
    except BaseException:
        pass  # Preserve the validation/restore error; no attempt is published.
    finally:
        cleanup = getattr(execution, 'close_observers', None)
        if cleanup is not None:
            try:
                cleanup()
            except BaseException:
                pass


def _resume_point_is_current(manifest):
    """Whether the restored checkpoint is already the run's default recovery point.

    True only when `latest.json` names the restored checkpoint and that
    checkpoint was written for the configuration and topology this attempt runs.
    Anything unreadable answers False, so the caller writes a fresh checkpoint.
    """
    try:
        restored = Path(manifest['resumed_from'])
        if restored.parent.name in ('checkpoints', 'distributed-checkpoints'):
            if not manifest.get('execution') and restored.parent.name != 'checkpoints':
                return False
        pointer = json.loads((restored.parent / 'latest.json').read_text(encoding='utf-8'))
        saved = json.loads((restored / 'manifest.json').read_text(encoding='utf-8'))
        if not (isinstance(pointer, dict) and pointer.get('checkpoint') == restored.name and isinstance(saved, dict)):
            return False
        expected_kind = (
            'hypergan-distributed-training-checkpoint'
            if manifest.get('execution')
            else 'hypergan-training-checkpoint'
        )
        if saved.get('kind') is not None and saved.get('kind') != expected_kind:
            return False
        saved_sha = saved.get('config_sha256')
        if saved_sha is None and isinstance(saved.get('identity'), dict):
            saved_sha = saved['identity'].get('config_sha256')
            saved_topo = saved['identity'].get('topology')
            curr_exec = manifest.get('execution')
            if isinstance(saved_topo, dict) and isinstance(curr_exec, dict):
                if (
                    saved_topo.get('world_size') != curr_exec.get('world_size')
                    or saved_topo.get('name') != curr_exec.get('name')
                ):
                    return False
        return saved_sha == manifest['config_sha256']
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _record_model(run_dir, model):
    """Network detail is advisory: a failure to record it never stops training."""
    if model is None:
        return
    try:
        from .model_description import MODEL_FILE
        atomic_json(Path(run_dir) / MODEL_FILE, model)
    except (OSError, TypeError, ValueError) as exc:
        warnings.warn(f'Network description was not recorded: {exc}', RuntimeWarning)


def _record_launch(run_dir, attempt, config, config_path):
    """Write ``launch/NNNN.json`` for this attempt unless a re-executing parent already did.

    Launch provenance is advisory and never stops training. The re-exec markers
    are consumed only after the attempt number that one of them carries was read.
    """
    try:
        from .provenance import write_launch_provenance
        if not (run_dir / 'launch' / f'{attempt:04d}.json').is_file():
            meta = {'run': config.get('run', {})}
            src_p = config.get('_source_path') or (config_path if isinstance(config_path, (str, Path)) else None)
            if src_p and Path(src_p).is_file():
                from .workspace import find_workspace, load_workspace
                ws_p = find_workspace(Path(src_p).resolve())
                if ws_p:
                    try:
                        ws_d = load_workspace(ws_p)
                        r_env = config.get('run', {}).get('env')
                        if isinstance(r_env, str) and r_env in ws_d.get('envs', {}):
                            e_conf = ws_d['envs'][r_env]
                            wt = e_conf.get('worktree') or e_conf.get('src')
                            if wt:
                                ws_root = ws_p.parent
                                if isinstance(wt, str):
                                    wt_p = Path(wt)
                                    meta['worktree'] = str(wt_p if wt_p.is_absolute() else (ws_root / wt_p).resolve())
                                elif isinstance(wt, (list, tuple)):
                                    meta['worktree'] = [
                                        str(Path(item) if Path(item).is_absolute() else (ws_root / item).resolve())
                                        for item in wt
                                    ]
                                else:
                                    meta['worktree'] = wt
                    except Exception:
                        pass
            write_launch_provenance(run_dir, attempt=attempt, metadata=meta)
    except Exception:
        pass
    if os.environ.get('_HYPERGAN_REEXEC') == '1':
        os.environ.pop('_HYPERGAN_REEXEC', None)
    os.environ.pop('_HYPERGAN_REEXEC_ATTEMPT', None)


def _resolve_mirror_config(mirror, *, execution=None, node_rank=0):
    """Validate and resolve optional Master mirror configuration (never active on followers/workers)."""
    if mirror is None:
        return None
    if node_rank and int(node_rank) > 0:
        return None
    if execution is not None:
        if getattr(execution, 'role', None) == 'worker':
            return None
        fed_cfg = getattr(execution, 'federated_config', None) or getattr(execution, '_federated_config', None)
        if getattr(fed_cfg, 'role', None) == 'worker':
            return None
    from .mirror.protocol import MirrorConfig, resolve_mirror_token

    if isinstance(mirror, str):
        cfg = MirrorConfig(url=mirror)
    elif isinstance(mirror, MirrorConfig):
        cfg = mirror
    else:
        raise TypeError(f'mirror must be a MirrorConfig, URL string, or None, got {type(mirror).__name__}')
    validated = cfg.validate(require_url=True, resolve_env=True)
    # Fail fast on malformed token files/env before launching training; runtime network errors stay isolated.
    resolve_mirror_token(token=validated.token, token_file=validated.token_file)
    return validated


def run_train(config_path, run_dir, steps=None, *, checkpoint_every=1000, max_seconds=None,
          stop_after_steps=None, on_event=None, preview_every='auto', preview_keep=None,
          preview_keep_source=None, preview_name=DEFAULT_NAME, init_spec=None,
          execution_factory=None, mirror=None):
    """Create a run; budgets stop only at complete D/G/EMA update boundaries."""
    if execution_factory is None:
        raise TypeError('run_train requires an execution_factory')
    preview_keep, preview_keep_source = resolve_preview_keep({}, preview_keep, preview_keep_source)
    _controls(checkpoint_every, max_seconds, stop_after_steps, preview_every, preview_keep, preview_name)
    src_p = (config_path.get('_source_path') if isinstance(config_path, dict) else None) or (config_path if isinstance(config_path, (str, Path)) else None)
    config = _with_steps(load_config(config_path), steps)
    if src_p and '_source_path' not in config:
        config['_source_path'] = str(src_p)
    factory_node_rank = execution_factory.profile['execution'].get('node_rank', 0) if hasattr(execution_factory, 'profile') else 0
    mirror_cfg = _resolve_mirror_config(mirror, node_rank=factory_node_rank)
    run_dir = Path(run_dir).resolve()
    if (run_dir / 'manifest.json').exists():
        raise FileExistsError(f'Run directory already exists: {run_dir}')
    prepare_custom(config)
    qualification = dict(config['qualification'])
    qualification['status'] = 'reference-only' if qualification['recipe_match'] else 'unqualified'
    qualification['runtime_qualification'] = 'not-certified; run numerical parity CI for this exact runtime'
    run_id = uuid.uuid4().hex
    context = _candidate_attempt(run_dir, run_id)
    execution = execution_factory(config)
    managed = False
    try:
        descriptor = _configure_attempt(execution, context, preview_every, on_event)
        environment = execution.environment()
        run_dir.mkdir(parents=True, exist_ok=True)
        sync_directory(run_dir.parent)
        node_rank = execution.profile['execution'].get('node_rank', 0) if hasattr(execution, 'profile') else 0
        lock_ctx = retry_lock(lambda: run_lock(run_dir)) if node_rank == 0 else nullcontext()
        with lock_ctx:
            # The check above is only an early answer; another train may have
            # created this run while this one was being prepared.
            if node_rank == 0 and (run_dir / 'manifest.json').exists():
                raise FileExistsError(f'Run directory already exists: {run_dir}')
            managed = True
            _record_launch(run_dir, context.attempt_index, config, config_path)
            try:
                from .provenance import snapshot_config_sources
                from .model_file import collect_source_files
                from .workspace import find_workspace

                src_p = config.get('_source_path') or (config_path if isinstance(config_path, (str, Path)) else None)
                if src_p and Path(src_p).is_file():
                    cfg_p = Path(src_p).resolve()
                    ws_p = find_workspace(cfg_p)
                    sources = collect_source_files(cfg_p, ws_p.parent if ws_p else None)
                    snapshot_config_sources(run_dir, sources, entry_file=cfg_p)
            except Exception:
                pass
            from .registry import extract_or_derive_slug, reserve_run_slug
            # Assigned once, unique in the registry; readers never re-derive it.
            slug = reserve_run_slug(run_dir, run_id) if node_rank == 0 else extract_or_derive_slug(run_id, run_dir_name=run_dir.name)
            manifest = {'schema_version': 1, 'status': 'initializing', 'run_id': run_id, 'slug': slug,
                    'run_dir': str(run_dir), 'config': config_values(config), 'config_sha256': fingerprint(config),
                    'runtime': environment['runtime'], 'source': environment['source'], 'qualification': qualification,
                    'warnings': list(config['warnings']), 'steps': 0, 'total_steps': config['training']['steps'],
                    'global_batch_size': config['training']['batch_size'], 'estimated_training_flops': 0,
                    'training_precision': config['training']['precision'], 'resume_supported': False,
                    'last_durable_step': None, 'checkpoint_path': None, 'next_sample_sequence': 1,
                    'preview_every': preview_every, 'preview_keep': preview_keep,
                    'preview_keep_source': preview_keep_source,
                    'preview_name': sample_name(preview_name), 'previews': [], 'observation_errors': [],
                    'rng_streams': {name: config['training']['seed'] + offset for name, offset in [
                        ('data', config['training']['data_seed_offset']),
                        ('prior', config['training']['prior_seed_offset']), ('penalty', 3), ('noise', 5)]}}
            manifest['rng_streams']['sampling'] = config['sampling']['seed']
            if init_spec is not None:
                from .weight_transfer import canonical_init_provenance
                manifest['init_from'] = canonical_init_provenance(init_spec)
            _apply_execution(manifest, descriptor)
            return execute_run(config, run_dir, manifest, checkpoint_every, max_seconds, stop_after_steps, on_event,
                               execution=execution, context=context,
                               mirror=mirror_cfg if node_rank == 0 else None)
    except BaseException:
        if not managed:
            _cleanup_validation_failure(execution)
        raise


def run_resume(run_dir, checkpoint=None, config_path=None, *, checkpoint_every=None,
               max_seconds=None, stop_after_steps=None, on_event=None, preview_every=None,
               preview_keep=None, preview_keep_source=None, preview_name=None,
               execution_factory=None, steps=None, require_same_config=False,
               allow_device_change=False, allow_batch_size_change=False,
               allow_dependency_change=False, mirror=None):
    """Bind an in-memory candidate, then restore before publishing that attempt."""
    if execution_factory is None:
        raise TypeError('run_resume requires an execution_factory')
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise ValueError(f'Run directory does not exist: {run_dir}')
    node_rank = execution_factory.profile['execution'].get('node_rank', 0) if hasattr(execution_factory, 'profile') else 0
    mirror_cfg = _resolve_mirror_config(mirror, node_rank=node_rank)
    lock_ctx = retry_lock(lambda: run_lock(run_dir)) if node_rank == 0 else nullcontext()
    with lock_ctx:
        manifest = json.loads((run_dir / 'manifest.json').read_text())
        required = {'schema_version', 'run_id', 'config', 'config_sha256', 'next_sample_sequence'}
        if not isinstance(manifest, dict) or not required.issubset(manifest) or manifest['schema_version'] != 1:
            raise ValueError('Run manifest has no supported full recovery contract')
        if 'execution' in manifest and not isinstance(manifest['execution'], dict):
            raise ValueError('Run manifest execution identity must be a dictionary')
        checkpoint_every = manifest.get('checkpoint_every', 1000) if checkpoint_every is None else checkpoint_every
        preview_every = manifest.get('preview_every', 'auto') if preview_every is None else preview_every
        preview_keep, preview_keep_source = resolve_preview_keep(manifest, preview_keep, preview_keep_source)
        preview_name = manifest.get('preview_name') if preview_name is None else preview_name
        preview_name = sample_name(preview_name)
        _controls(checkpoint_every, max_seconds, stop_after_steps, preview_every, preview_keep, preview_name)
        config = load_config(config_path) if config_path is not None else resolve_config(manifest['config'])
        if steps is not None:
            if config_path is None:
                raise ValueError('A training step override requires an explicit configuration')
            config = _with_steps(config, steps)
        if require_same_config:
            original = resolve_config(manifest['config'])
            if not resume_compatible(
                config,
                original,
                include_observation=True,
                allow_device_change=allow_device_change,
                allow_batch_size_change=allow_batch_size_change,
            ):
                raise ValueError('Training configuration differs from the original run; use a new run directory for a different configuration')
        if fingerprint(config) != manifest['config_sha256']:
            compat = resume_compatible(
                config,
                manifest['config'],
                allow_device_change=allow_device_change,
                allow_batch_size_change=allow_batch_size_change,
            )
            if (
                not compat
                or fingerprint(manifest['config']) != manifest['config_sha256']
            ):
                diffs = getattr(compat, 'differences', ())
                hint = (
                    f" To warm-start a modified architecture from this run's weights, run: "
                    f"hypergan train <new.toml> --init-from {run_dir}"
                    if any(d == 'components' or d.startswith('components.') for d in diffs)
                    else ""
                )
                raise ValueError('Resume configuration differs from the original run; only an increased '
                                 'training.steps with unchanged constant learning rate (lr_floor=1), or enabling '
                                 'pinned training-image skipping, or changing its pixel cache, is allowed' + hint)
        prepare_custom(config)
        context = _candidate_attempt(run_dir, manifest['run_id'])
        execution = execution_factory(config)
        try:
            descriptor = _configure_attempt(execution, context, preview_every, on_event)
            requested = descriptor['execution'] if descriptor is not None else None
            # node_rank and rendezvous say where this launch joins, not what it computes.
            requested_num, saved_num = ({k: v for k, v in value.items() if k not in ('node_rank', 'rendezvous')}
                                        if isinstance(value, dict) else value for value in (requested, manifest.get('execution')))
            if isinstance(requested_num, dict) and isinstance(saved_num, dict):
                if (requested_num.get('accumulation_steps') or 1) != (saved_num.get('accumulation_steps') or 1):
                    raise ValueError('Resume numerical execution identity differs from the run manifest')
                if requested_num.get('name') != saved_num.get('name'):
                    raise ValueError('Resume numerical execution identity differs from the run manifest')
            if (
                not (getattr(execution, 'supports_elastic_resume', False) is True)
                and json.dumps(requested_num, sort_keys=True, allow_nan=False)
                != json.dumps(saved_num, sort_keys=True, allow_nan=False)
            ):
                raise ValueError('Resume numerical execution identity differs from the run manifest')
            if allow_dependency_change:
                restored = execution.restore(
                    run_dir,
                    checkpoint,
                    manifest['run_id'],
                    manifest['config_sha256'],
                    allow_dependency_change=True,
                )
            else:
                restored = execution.restore(run_dir, checkpoint, manifest['run_id'], manifest['config_sha256'])
            previous_execution = copy.deepcopy(manifest.get('execution'))
            previous_device = manifest.get('config', {}).get('training', {}).get('device')
            if (
                _canonical_execution_topology(previous_execution) != _canonical_execution_topology(requested)
                or (previous_device or '').split(':')[0] != config['training']['device'].split(':')[0]
            ):
                manifest.setdefault('topology_history', []).append({
                    'step': restored.step,
                    'attempt_id': context.attempt_id,
                    'from_execution': previous_execution,
                    'to_execution': copy.deepcopy(requested),
                    'from_device': previous_device,
                    'to_device': config['training']['device'],
                })
                manifest.setdefault('qualification', {})['status'] = 'unqualified'
            _apply_execution(manifest, descriptor, config=config)
            # A resume condition the adapter qualified rather than rejected. The
            # adapter already warned; keep it durable on the run as well.
            recorded = manifest.setdefault('warnings', [])
            manifest['resume_warnings'] = list(restored.warnings)
            for warning in restored.warnings:
                if warning not in recorded:
                    recorded.append(warning)
            checkpoint_info = json.loads((Path(restored.checkpoint_path) / 'manifest.json').read_text())
            if checkpoint_info.get('event_boundary') is None:
                raise ValueError('Controller checkpoint requires a durable event boundary')
            validate_event_boundary(run_dir, checkpoint_info)
            manifest['recovery_parent'] = {
                'attempt_id': checkpoint_info['attempt_id'], 'step': restored.step,
                'checkpoint_id': Path(restored.checkpoint_path).name,
                'checkpoint_sha256': digest(checkpoint_info),
            }
            manifest['config'] = config_values(config)
            manifest['config_sha256'] = fingerprint(config)
            manifest['total_steps'] = config['training']['steps']
            manifest['global_batch_size'] = config['training']['batch_size']
            manifest['training_precision'] = config['training']['precision']
            _preserve_initial_source(run_dir, manifest)
            manifest.update(preview_every=preview_every, preview_keep=preview_keep,
                            preview_keep_source=preview_keep_source, preview_name=preview_name,
                            durable_event_boundary=checkpoint_info.get('event_boundary'),
                            checkpoint_path=str(restored.checkpoint_path), last_durable_step=restored.step,
                            resumed_from=str(restored.checkpoint_path), steps=restored.step)
            _record_launch(run_dir, context.attempt_index, config, config_path)
        except BaseException:
            _cleanup_validation_failure(execution)
            raise
        return execute_run(config, run_dir, manifest, checkpoint_every, max_seconds,
                           stop_after_steps, on_event, execution=execution, context=context,
                           mirror=mirror_cfg if node_rank == 0 else None)


def execute_run(config, run_dir, manifest, checkpoint_every, max_seconds, stop_after_steps,
                on_event, *, execution, context=None, mirror=None):
    """Hold one adapter for an attempt; cleanup also covers early persistence errors."""
    shutdown_attempted = False
    primary_error = None
    def shutdown():
        nonlocal shutdown_attempted
        if not shutdown_attempted:
            shutdown_attempted = True
            execution.shutdown()
    try:
        with GracefulStop() as stop:
            observe_stop = getattr(execution, 'set_observation_stop', None)
            if observe_stop is not None:
                observe_stop(lambda: bool(stop.reason))
            return _execute_run(config, run_dir, manifest, checkpoint_every, max_seconds,
                            stop_after_steps, on_event, execution=execution, shutdown=shutdown,
                            context=context, stop=stop, mirror=mirror)
    except BaseException as error:
        primary_error = error
        try:
            shutdown()
        except BaseException:
            pass
        raise
    finally:
        cleanup = getattr(execution, 'close_observers', None)
        if cleanup is not None:
            try:
                cleanup()
            except BaseException as error:
                if primary_error is None:
                    raise
                if hasattr(primary_error, 'add_note'):
                    primary_error.add_note(f'Progress worker cleanup also failed: {error}')


def _execute_run(config, run_dir, manifest, checkpoint_every, max_seconds, stop_after_steps,
             on_event, *, execution, shutdown, context=None, stop=None, mirror=None):
    started = time.monotonic()
    context = context or _candidate_attempt(run_dir, manifest['run_id'])
    from .provenance import hypergan_source
    manifest['source'] = dict(hypergan_source(), runtime_checked=False)
    _persist_attempt(context)
    index, attempt_id, attempt_dir = context.attempt_index, context.attempt_id, context.attempt_dir
    custom_metrics = ScalarMetrics(config)
    catalog_config = config
    if not catalog_config.get('federated') and callable(getattr(execution, 'federated_manifest_summary', None)):
        catalog_config = dict(config, federated={'role': 'master'})
    catalog = metric_catalog(catalog_config)
    catalog_revision = publish_catalog(run_dir, catalog_config)
    has_train_metrics = any(
        not d['source'].startswith(('custom:', 'preview:'))
        for d in catalog['metrics'].values()
    )
    metrics_cfg = config['metrics']
    cadence_mode = resolve_metric_cadence_mode(metrics_cfg, default_every_steps=DEFAULT_METRICS['every_steps'])
    prev_cadence = manifest.get('metric_cadence') if isinstance(manifest.get('metric_cadence'), dict) else {}
    prev_published = prev_cadence.get('published_count', 0)
    if type(prev_published) is not int or prev_published < 0:
        prev_published = 0
    metric_cadence = AdaptiveMetricCadence(
        mode=cadence_mode,
        every_steps=metrics_cfg['every_steps'],
        target_fps=(
            metrics_cfg['target_fps']
            if metrics_cfg.get('target_fps') is not None
            else DEFAULT_METRIC_TARGET_FPS
        ),
        max_points=(
            metrics_cfg['max_points']
            if 'max_points' in metrics_cfg
            else DEFAULT_METRIC_MAX_POINTS
        ),
        initial_published_count=prev_published,
    )
    prev_seq = manifest.get('next_sample_sequence', 1)
    initial_previews = max(0, prev_seq - 1) if type(prev_seq) is int else 0
    preview_cadence = PreviewCadence(manifest['preview_every'], initial_published=initial_previews)
    throughput = Throughput()
    global_batch_size = config['training']['batch_size']
    # Cumulative training time continues across attempts; only the wall clock
    # inside an attempt is added, so idle time between attempts never counts.
    training_baseline = manifest.get('training_seconds', 0.0)
    if type(training_baseline) not in (int, float) or not math.isfinite(training_baseline) or training_baseline < 0:
        raise ValueError('Run manifest training_seconds must be a finite, nonnegative number of seconds')
    training_baseline = float(training_baseline)

    def training_seconds(now=None):
        return training_baseline + max(0.0, (time.monotonic() if now is None else now) - started)

    manifest.update(metrics_catalog=catalog_revision, observation_sha256=observation_fingerprint(config))
    manifest.update(attempt_id=attempt_id, attempt_index=index, attempt_dir=str(attempt_dir),
                    pid=os.getpid(), status='initializing', checkpoint_every=checkpoint_every, stop_reason=None,
                    possible_lost_steps=0, training_seconds=training_baseline,
                    global_batch_size=global_batch_size,
                    samples_seen=manifest['steps'] * global_batch_size,
                    metric_cadence=metric_cadence.snapshot())
    for key in ('error', 'shutdown_error', 'metric_shutdown_error', 'progress_observation',
                'sample_path', 'bundle_path', 'steps_per_second'):
        manifest.pop(key, None)
    if 'exported_bundle_path' in manifest and not Path(manifest['exported_bundle_path']).is_file():
        manifest.pop('exported_bundle_path', None)
    atomic_json(run_dir / 'manifest.json', manifest)
    exec_node_rank = 0
    if hasattr(execution, 'profile') and isinstance(execution.profile, dict):
        exec_node_rank = execution.profile.get('execution', {}).get('node_rank', 0) or 0
    elif isinstance(manifest.get('execution'), dict):
        exec_node_rank = manifest['execution'].get('node_rank', 0) or 0
    mirror_cfg = _resolve_mirror_config(mirror, execution=execution, node_rank=exec_node_rank)
    publisher = None
    if mirror_cfg is not None:
        from .mirror.publisher import MirrorPublisher
        publisher = MirrorPublisher(run_dir, mirror_cfg, run_id=manifest['run_id'])
        publisher.start()
    notify_mirror = publisher.notify if publisher is not None else (lambda: None)
    try:
        return _execute_run_with_publisher(
            config, run_dir, manifest, checkpoint_every, max_seconds, stop_after_steps,
            on_event, execution=execution, shutdown=shutdown, context=context, stop=stop,
            started=started, index=index, attempt_id=attempt_id, attempt_dir=attempt_dir,
            custom_metrics=custom_metrics, catalog=catalog, catalog_revision=catalog_revision,
            has_train_metrics=has_train_metrics, metric_cadence=metric_cadence,
            preview_cadence=preview_cadence, throughput=throughput,
            global_batch_size=global_batch_size, training_seconds=training_seconds,
            publisher=publisher, notify_mirror=notify_mirror,
        )
    finally:
        if publisher is not None:
            try:
                publisher.close(
                    final_status=str(manifest.get('status') or 'complete'),
                    reason=manifest.get('stop_reason') or manifest.get('error'),
                )
            except Exception:
                pass


def _execute_run_with_publisher(
    config, run_dir, manifest, checkpoint_every, max_seconds, stop_after_steps,
    on_event, *, execution, shutdown, context, stop, started, index, attempt_id,
    attempt_dir, custom_metrics, catalog, catalog_revision, has_train_metrics,
    metric_cadence, preview_cadence, throughput, global_batch_size,
    training_seconds, publisher, notify_mirror,
):
    journal = (
        ObservationIO(run_dir, attempt_dir, on_write=publisher.notify)
        if publisher is not None
        else ObservationIO(run_dir, attempt_dir)
    )
    sequence = 0
    dropped = None
    last_published = 0.0
    last_event_step = None
    custom_publications = 0
    checkpoint_custom_publications = 0
    preview_publications = 0
    checkpoint_preview_publications = 0
    last_preview_record = None
    control_stop_requested = False

    def emit(event, *, _observe=True, _step=None, **values):
        nonlocal sequence, dropped, last_event_step, control_stop_requested
        row = dict(values, schema_version=2, event=event, run_id=manifest['run_id'],
                   stream_id='training', stream_generation=manifest['run_id'], catalog=catalog_revision,
                   attempt_id=attempt_id, sequence=sequence + 1,
                   step=manifest['steps'] if _step is None else _step, seconds=time.monotonic() - started)
        if dropped is not None:
            row['observation_gap'] = dict(dropped)
        boundary_event = event in {'start', 'resume', 'checkpoint', 'checkpoint_request',
                                   'sample_request', 'stop_request',
                                   'checkpoint_boundary', 'observation_gap', 'complete',
                                   'stopped', 'failed', 'interrupted'}
        if not journal.append(row, wait=boundary_event):
            if dropped is None:
                dropped = {'dropped_train_events': 0, 'by_event': {},
                           'first_step': row['step'], 'last_step': row['step']}
            dropped['by_event'][event] = dropped['by_event'].get(event, 0) + 1
            dropped['first_step'] = min(dropped['first_step'], row['step'])
            dropped['last_step'] = max(dropped['last_step'], row['step'])
            totals = manifest.setdefault('dropped_observation_events', {})
            totals[event] = totals.get(event, 0) + 1
            if event == 'train':
                dropped['dropped_train_events'] += 1
                manifest['dropped_train_events'] = manifest.get('dropped_train_events', 0) + 1
            return None
        dropped = None
        sequence += 1
        last_event_step = row['step']
        if on_event is not None and _observe:
            def notify(value):
                nonlocal control_stop_requested
                try:
                    from .api import StopTraining
                except ImportError:
                    StopTraining = None

                try:
                    res = on_event(value)
                    if res is False:
                        control_stop_requested = True
                        manifest['stop_reason'] = manifest.get('stop_reason') or 'early_stop'
                except FatalExecutionError:
                    raise
                except Exception as exc:
                    if StopTraining is not None and isinstance(exc, StopTraining):
                        control_stop_requested = True
                        manifest['stop_reason'] = str(exc) or 'early_stop'
                    else:
                        try:
                            warnings.warn(f'Run event observer failed: {exc}', RuntimeWarning)
                        except Warning:
                            pass
            try:
                from .api import StopTraining
            except ImportError:
                StopTraining = None
            try:
                from .bounded_cli_output import CLIProgress
                obs_res = execution.observe(on_event if type(on_event) is CLIProgress else notify, dict(row))
                if obs_res is False:
                    control_stop_requested = True
                    manifest['stop_reason'] = manifest.get('stop_reason') or 'early_stop'
            except FatalExecutionError:
                raise
            except ObserverError as exc:
                # A supervised adapter delivers its configured callback outside
                # this process. Its failure must remain observable without
                # recursively invoking that same failed observer.
                source_step = getattr(exc, 'observation_step', manifest['steps'])
                record = {'source': 'progress', 'step': source_step,
                          'attempt_id': attempt_id,
                          'error': f'{type(exc).__name__}: {exc}'[:1000]}
                manifest['observation_errors'] = [*manifest.get('observation_errors', []), record][-16:]
                publish(wait=False)
                emit('observer_error', _observe=False, _step=source_step,
                     source='progress', error=record['error'])
            except Exception as exc:
                if StopTraining is not None and isinstance(exc, StopTraining):
                    control_stop_requested = True
                    manifest['stop_reason'] = str(exc) or 'early_stop'
                elif type(on_event) is not CLIProgress:
                    raise
                else:
                    try:
                        warnings.warn(f'Run event observer failed: {exc}', RuntimeWarning)
                    except Warning:
                        pass
            finally:
                if event in ('complete', 'stopped', 'failed', 'interrupted'):
                    status = getattr(execution, 'observation_status', lambda: None)()
                    if status is not None:
                        manifest['progress_observation'] = status
                        if stop is not None and stop.reason:
                            manifest['stop_reason'] = stop.reason
                        # Terminal callback results must outlive the API return;
                        # the live-status throttle may suppress this final update.
                        publish()
                        emit('observer_status', _observe=False, source='progress', delivery=status)
        return row

    def publish(*, wait=True):
        nonlocal last_published
        now = time.monotonic()
        if not wait and now - last_published < 0.25:
            journal.check()
            return
        manifest['seconds'] = now - started
        manifest['training_seconds'] = training_seconds(now)
        fed_summary_fn = getattr(execution, 'federated_manifest_summary', None)
        if callable(fed_summary_fn):
            fed_summary = fed_summary_fn()
            if fed_summary is not None:
                manifest['federated'] = _json_value(fed_summary)
        journal.publish(manifest, wait=wait)
        last_published = now

    request_reader = None
    evaluations = None

    def publish_custom(outcomes):
        nonlocal custom_publications
        for outcome in outcomes:
            custom_publications += 1
            emit('metric', _step=outcome['context']['step'],
                 metrics=outcome['metrics'], measurement_status=outcome['measurement_status'],
                 metric_publication='sampled' if outcome['metrics'] else 'failed')

    def collect_custom(*, final=False):
        try:
            outcomes = custom_metrics.close(drain=True,
                stop_requested=lambda: stop is not None and bool(stop.reason)) if final else custom_metrics.poll()
        except Exception as error:
            publish_custom(getattr(error, 'metric_outcomes', []))
            raise
        publish_custom(outcomes)

    try:
        info = execution.start()
        if info.environment is not None:
            environment = _json_value(info.environment)
            if (not isinstance(environment, dict) or set(environment) != {'runtime', 'source'}
                    or any(not isinstance(value, dict) for value in environment.values())):
                raise ValueError('Execution environment requires runtime and source dictionaries')
            manifest.update(environment)
        manifest.setdefault('initial_source', _json_value(manifest.get('source', {})))
        manifest.setdefault('initial_source_origin', 'run-start')
        _record_model(run_dir, info.model)
        notify_mirror()
        init_transfer_summary = None
        if getattr(info, 'init_transfer', None) is not None:
            from .weight_transfer import INIT_TRANSFER_FILENAME, compact_init_summary
            receipt_data = _json_value(info.init_transfer)
            atomic_json(run_dir / INIT_TRANSFER_FILENAME, receipt_data)
            notify_mirror()
            init_transfer_summary = compact_init_summary(receipt_data)
            src_info = receipt_data.get('source') or {}
            opt_info = receipt_data.get('options') or {}
            existing_init = manifest.get('init_from') if isinstance(manifest.get('init_from'), dict) else {}
            manifest['init_from'] = {
                'checkpoint_path': existing_init.get('checkpoint_path', src_info.get('checkpoint_path')),
                'source_kind': existing_init.get('source_kind', src_info.get('source_kind')),
                'source_run_id': existing_init.get('source_run_id', src_info.get('source_run_id')),
                'source_slug': existing_init.get('source_slug', src_info.get('source_slug')),
                'source_step': existing_init.get('source_step', src_info.get('source_step')),
                'source_state_sha256': existing_init.get('source_state_sha256', src_info.get('source_state_sha256')),
                'optimizer_mode': existing_init.get('optimizer_mode', opt_info.get('optimizer_mode')),
                'ema_mode': existing_init.get('ema_mode', opt_info.get('ema_mode')),
                'strict_ambiguous': bool(existing_init.get('strict_ambiguous', opt_info.get('strict_ambiguous', False))),
                'receipt_path': INIT_TRANSFER_FILENAME,
                'summary': init_transfer_summary,
            }
            for warn_msg in receipt_data.get('warnings') or ():
                if warn_msg not in manifest['warnings']:
                    manifest['warnings'].append(warn_msg)
        from .interval_evaluation import IntervalEvaluations
        def evaluation_event(event, **values):
            nonlocal custom_publications
            custom_publications += 1
            if event == 'evaluation_complete':
                publish(wait=False)
            result = emit(event, **values)
            notify_mirror()
            return result
        manifest['steps'] = info.step
        evaluations = IntervalEvaluations(config, run_dir, manifest, execution, evaluation_event)
        evaluations.start()
        reasons = info.recovery_reasons
        manifest.update(resume_supported=not reasons, resume_unsupported_reasons=reasons,
                        data_identity=info.data_identity, status='running')
        manifest['qualification']['resume'] = False
        manifest['qualification']['recovery_scope'] = 'Full-state protocol on the recorded execution device; custom hidden state is author responsibility'
        for reason in reasons:
            if reason not in manifest['warnings']:
                manifest['warnings'].append(reason)
            warnings.warn(reason, RuntimeWarning)
        metadata = dict(info.checkpoint_metadata, run_id=manifest['run_id'], attempt_id=attempt_id,
                        next_sample_sequence=manifest['next_sample_sequence'],
                        source=_json_value(manifest.get('source', {})),
                        initial_source=_json_value(manifest['initial_source']))

        def observer_error(source, error, *, step=None):
            source_step = manifest['steps'] if step is None else step
            record = {'source': source, 'step': source_step, 'attempt_id': attempt_id,
                      'error': f'{type(error).__name__}: {error}'[:1000]}
            manifest['observation_errors'] = [*manifest.get('observation_errors', []), record][-16:]
            publish(wait=False)
            emit('observer_error', _step=source_step,
                 **{key: value for key, value in record.items() if key not in ('step', 'attempt_id')})

        def checkpoint_now(request_ids=None, observer=False):
            nonlocal checkpoint_custom_publications, checkpoint_preview_publications
            if not manifest['resume_supported']:
                return
            metadata['next_sample_sequence'] = manifest['next_sample_sequence']
            metadata['request_ids'] = list(request_ids or [])
            try:
                if dropped is not None or last_event_step != manifest['steps']:
                    emit('checkpoint_boundary', _observe=False)
                metadata['event_boundary'] = journal.commit_boundary()
                path = execution.checkpoint(run_dir, metadata)
            except FatalExecutionError:
                raise
            except Exception as exc:
                if observer:
                    return None, exc
                raise
            checkpoint_custom_publications = custom_publications
            checkpoint_preview_publications = preview_publications
            manifest.update(checkpoint_path=str(path), last_durable_step=manifest['steps'],
                            durable_event_boundary=metadata['event_boundary'],
                            possible_lost_steps=0)
            publish()
            emit('checkpoint', checkpoint_path=str(path), request_ids=list(request_ids or []))
            notify_mirror()
            retention_policy = config.get('checkpoints')
            if (isinstance(retention_policy, dict)
                    and retention_policy.get('export_bundle') == 'on_checkpoint'
                    and execution.inference_available):
                try:
                    if 'torch' in sys.modules:
                        from .checkpoints import export_checkpoint_bundle
                        export_checkpoint_bundle(path, run_dir)
                    else:
                        subprocess.run(
                            [
                                sys.executable,
                                '-c',
                                'import sys; from hypergan.checkpoints import export_checkpoint_bundle; '
                                'export_checkpoint_bundle(sys.argv[1], sys.argv[2])',
                                str(path),
                                str(run_dir),
                            ],
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                            check=True,
                            capture_output=True,
                            text=True,
                            timeout=120,
                        )
                    manifest['exported_bundle_path'] = str(run_dir / 'model.pt')
                    publish()
                    notify_mirror()
                except Exception as exc:
                    observer_error('export_bundle', exc)
            try:
                # This attempt already holds the run lock.
                from .checkpoints import _prune_run_checkpoints
                prune_kwargs = {'policy': retention_policy, 'dry_run': False, 'manifest': manifest}
                if publisher is not None:
                    prune_kwargs['extra_pinned'] = publisher.pinned_checkpoints
                pruned = _prune_run_checkpoints(run_dir, **prune_kwargs)
                for item in pruned['failed']:
                    message = f"Automatic checkpoint pruning could not delete {item['name']}: {item['error']}"
                    if (retention_policy or {}).get('latest_only'):
                        raise OSError(message)
                    warnings.warn(message, RuntimeWarning)
            except Exception as exc:
                if (retention_policy or {}).get('latest_only'):
                    raise
                warnings.warn(f'Automatic checkpoint pruning failed: {exc}', RuntimeWarning)
            write_summary_json(run_dir, manifest)
            notify_mirror()
            return path, None

        def commit_events():
            """Make events published after the last checkpoint durable without saving state again.

            The trainer state is unchanged since that checkpoint, so only the
            run's durable event frontier moves. The checkpoint keeps its own
            boundary, which resume validates as a committed prefix of the log.
            """
            nonlocal checkpoint_custom_publications, checkpoint_preview_publications
            if not manifest['resume_supported']:
                return
            if dropped is not None or last_event_step != manifest['steps']:
                emit('checkpoint_boundary', _observe=False)
            manifest['durable_event_boundary'] = journal.commit_boundary()
            checkpoint_custom_publications = custom_publications
            checkpoint_preview_publications = preview_publications
            publish()

        def publish_preview_result(preview):
            nonlocal preview_publications, last_preview_record
            if preview is None:
                return
            record, preview_index, errors = preview.record, preview.index, preview.errors
            last_preview_record = record
            # The manifest is rewritten and fsynced on every publication, so it
            # carries a recent tail; previews/index.json is the whole history.
            manifest['previews'] = preview_index['previews'][-MANIFEST_PREVIEWS:]
            manifest['preview_count'] = len(preview_index['previews'])
            manifest['preview_path'] = record['path']
            preview_publications += 1
            publish(wait=False)
            emit('preview', _step=record['step'], preview=record)
            notify_mirror()
            metrics, statuses = select_preview_metrics(catalog, record)
            if metrics or statuses:
                emit('metric', _step=record['step'], metrics=metrics, measurement_status=statuses,
                     source='preview', preview_identity=record['identity'])
            for error in errors:
                observer_error('preview_retention', RuntimeError(error), step=record['step'])

        def collect_preview(*, final=False):
            """Publish a finished preview; return why an outstanding one did not publish.

            Failures stay optional observations here. The return value lets a
            caller waiting on one particular preview report that failure too.
            """
            hook = getattr(execution, 'close_previews' if final else 'poll_preview', None)
            if hook is None:
                return None
            try:
                if final and hasattr(execution, 'preview_busy'):
                    while execution.preview_busy:
                        publish_preview_result(execution.poll_preview())
                        if stop is not None and stop.reason:
                            if execution.abort_previews():
                                manifest['cancelled_previews'] = manifest.get('cancelled_previews', 0) + 1
                                emit('preview_cancelled', reason=stop.reason)
                                return RuntimeError(f'Preview cancelled: {stop.reason}')
                            return None
                        if execution.preview_busy:
                            # Only terminal draining waits. Poll so a signal
                            # received during that wait can cancel immediately.
                            time.sleep(.01)
                    return None
                publish_preview_result(hook())
            except FatalExecutionError:
                raise
            except Exception as exc:
                observer_error('preview', exc, step=getattr(exc, 'preview_context', {}).get('step'))
                return exc
            return None

        def preview_now():
            if getattr(execution, 'preview_busy', False):
                manifest['skipped_previews_busy'] = manifest.get('skipped_previews_busy', 0) + 1
                emit('preview_skipped', reason='worker_busy')
                return
            identity = {'run_id': manifest['run_id'], 'attempt_id': attempt_id,
                        'attempt_index': index, 'sample_sequence': manifest['next_sample_sequence'],
                        'name': sample_name(manifest.get('preview_name'))}
            manifest['next_sample_sequence'] += 1
            publish()  # Reserve before rendering: failed or killed attempts never reuse a sequence.
            try:
                publish_preview_result(execution.preview(run_dir, identity, keep=manifest['preview_keep']))
            except FatalExecutionError:
                raise
            except Exception as exc:
                observer_error('preview', exc)
                return

        def sample_now():
            """Render one preview for a sample request; return (path, error).

            Success names only the preview published for the sequence reserved
            here, never an earlier periodic preview.
            """
            try:
                if getattr(execution, 'preview_busy', False):
                    collect_preview(final=True)
                if getattr(execution, 'preview_busy', False):
                    return None, RuntimeError('Preview worker is busy')
                sequence = manifest['next_sample_sequence']
                identity = {'run_id': manifest['run_id'], 'attempt_id': attempt_id,
                            'attempt_index': index, 'sample_sequence': sequence,
                            'name': sample_name(manifest.get('preview_name'))}
                manifest['next_sample_sequence'] += 1
                publish()
                failure = None
                preview_res = execution.preview(run_dir, identity, keep=manifest['preview_keep'])
                if preview_res is not None:
                    publish_preview_result(preview_res)
                elif getattr(execution, 'preview_busy', False):
                    failure = collect_preview(final=True)
                record = last_preview_record
                if (record is None or not isinstance(record.get('identity'), dict)
                        or record['identity'].get('attempt_id') != attempt_id
                        or record['identity'].get('sample_sequence') != sequence):
                    if failure is not None:
                        return None, failure
                    return None, RuntimeError(f'Preview for sample sequence {sequence} was not published')
                if not record.get('path'):
                    return None, RuntimeError('Preview generation produced no artifact path')
                return record['path'], None
            except FatalExecutionError:
                raise
            except Exception as exc:
                return None, exc

        from .run_requests import pending_requests, acknowledge_request
        request_reader = BackgroundPoll(lambda: pending_requests(run_dir))

        def is_stopping():
            return bool(control_stop_requested or (stop is not None and stop.reason))

        def poll_requests(*, force=False):
            nonlocal control_stop_requested
            try:
                if force:
                    pending = request_reader.read_now()
                else:
                    ready, pending = request_reader.poll()
                    if not ready:
                        return
            except RuntimeError:
                return  # A producer holds the short queue lock; retry next boundary.
            except Exception as exc:
                observer_error('control_requests', exc)
                return
            matching = []
            matching_sample = []
            matching_stop = []

            def acknowledge(request, status, path=None, error=None, saved_step=None, *, sample_path=None):
                action = request.get('action', 'checkpoint')
                event_name = (
                    'sample_request' if action == 'sample'
                    else 'stop_request' if action == 'stop'
                    else 'checkpoint_request'
                )
                step_val = (manifest['steps'] if saved_step is None else saved_step) if status == 'succeeded' else None
                try:
                    receipt = acknowledge_request(
                        run_dir,
                        request['request_id'],
                        status=status,
                        attempt_id=attempt_id,
                        checkpoint_path=str(path) if path else None,
                        artifact_path=str(sample_path) if sample_path else None,
                        preview_path=str(sample_path) if sample_path else None,
                        step=step_val,
                        error=error,
                    )
                except Exception as exc:
                    observer_error('control_acknowledgement', exc)
                    return
                emit(event_name, receipt=receipt)
                notify_mirror()

            for request in pending:
                action = request.get('action', 'checkpoint')
                if request['run_id'] != manifest['run_id'] or request['attempt_id'] != attempt_id:
                    acknowledge(request, 'rejected', error='Request targets a different run or attempt; it cannot be applied after resume')
                elif action == 'checkpoint':
                    if not manifest['resume_supported']:
                        acknowledge(request, 'rejected', error='Full training checkpoints are unsupported for this configuration')
                    else:
                        matching.append(request)
                elif action == 'sample':
                    matching_sample.append(request)
                elif action == 'stop':
                    matching_stop.append(request)
            if matching and manifest.get('checkpoint_path'):
                # A lost acknowledgement must not repeat a still-identifiable save.
                try:
                    saved_path = Path(manifest['checkpoint_path'])
                    saved = json.loads((saved_path / 'manifest.json').read_text(encoding='utf-8'))
                    completed_ids = set(saved.get('request_ids', [])) if saved.get('attempt_id') == attempt_id else set()
                except Exception as exc:
                    observer_error('checkpoint_request_reconciliation', exc)
                    matching = []
                else:
                    remaining = []
                    for request in matching:
                        if request['request_id'] in completed_ids:
                            acknowledge(request, 'succeeded', path=saved_path, saved_step=saved['step'])
                        else:
                            remaining.append(request)
                    matching = remaining
            if matching:
                path, error = checkpoint_now([request['request_id'] for request in matching], observer=True)
                for request in matching:
                    acknowledge(request, 'succeeded' if path else 'rejected', path=path,
                                error=f'{type(error).__name__}: {error}'[:1000] if error else None)
                if error:
                    observer_error('manual_checkpoint', error)
            if matching_sample:
                sample_path, sample_err = sample_now()
                for request in matching_sample:
                    acknowledge(
                        request,
                        'succeeded' if sample_path else 'rejected',
                        sample_path=sample_path,
                        error=f'{type(sample_err).__name__}: {sample_err}'[:1000] if sample_err else None,
                    )
                if sample_err:
                    observer_error('manual_sample', sample_err)
            if matching_stop:
                control_stop_requested = True
                if not manifest.get('stop_reason'):
                    manifest['stop_reason'] = 'stop_request'
                stop_path, stop_err = None, None
                if manifest['resume_supported']:
                    if manifest['last_durable_step'] != manifest['steps'] or not manifest.get('checkpoint_path'):
                        stop_path, stop_err = checkpoint_now([r['request_id'] for r in matching_stop], observer=True)
                    else:
                        stop_path = manifest.get('checkpoint_path')
                for request in matching_stop:
                    acknowledge(
                        request,
                        'succeeded' if stop_err is None else 'rejected',
                        path=stop_path if stop_err is None else None,
                        error=f'{type(stop_err).__name__}: {stop_err}'[:1000] if stop_err else None,
                    )
                if stop_err:
                    observer_error('manual_stop', stop_err)

        def wait_for_observations(*, preview, metrics=()):
            def pending():
                return ((preview and getattr(execution, 'preview_busy', False))
                        or custom_metrics.has_pending(metrics))

            # Keep stop requests responsive while this boundary's observations finish.
            while pending():
                if is_stopping() or (max_seconds is not None and time.monotonic() - started >= max_seconds):
                    return False
                if collect_preview() is not None and getattr(execution, 'preview_busy', False):
                    execution.abort_previews()
                collect_custom()
                poll_requests()
                if pending():
                    time.sleep(.01)
            return not is_stopping()

        publish()  # A start/resume observer can immediately submit an attempt-bound request.
        parent = manifest.get('recovery_parent')
        start_extra = {'init_transfer': init_transfer_summary} if (not parent and init_transfer_summary is not None) else {}
        emit('resume' if parent else 'start', config_sha256=fingerprint(config),
             observation_sha256=manifest['observation_sha256'],
             warnings=list(manifest.get('resume_warnings', [])),
             parent_attempt_id=parent['attempt_id'] if parent else None,
             restored_step=parent['step'] if parent else 0,
             checkpoint_id=parent['checkpoint_id'] if parent else None,
             checkpoint_sha256=parent['checkpoint_sha256'] if parent else None,
             **start_extra)
        if manifest['last_durable_step'] is None or (
                manifest.get('resumed_from') and not _resume_point_is_current(manifest)):
            # Accepting an older recovery point must also move the default pointer,
            # even if this attempt stops before another update. Resuming the
            # checkpoint the pointer already names, with its configuration,
            # would only write an identical copy.
            checkpoint_now()
        publish()
        if manifest['steps'] == 0 and not any(p['step'] == 0 for p in manifest.get('previews', [])):
            preview_now()
        poll_requests(force=True)
        custom_metrics.start()
        write_summary_json(run_dir, manifest)
        notify_mirror()
        attempt_steps = 0
        last_summary_write = 0.0
        pending_summary_metrics = None
        while manifest['steps'] < config['training']['steps']:
            if getattr(execution, 'training_complete', False):
                break
            if stop is not None and stop.reason:
                manifest['stop_reason'] = stop.reason
                break
            if control_stop_requested:
                manifest['stop_reason'] = manifest.get('stop_reason') or 'stop_request'
                break
            if max_seconds is not None and time.monotonic() - started >= max_seconds:
                manifest['stop_reason'] = 'max_seconds'
                break
            if stop_after_steps is not None and attempt_steps >= stop_after_steps:
                manifest['stop_reason'] = 'stop_after_steps'
                break
            collect_custom()
            collect_preview()
            evaluations.poll()
            update_started = time.monotonic()
            completed = execution.update()
            step_seconds = time.monotonic() - update_started
            row = completed.metrics
            attempt_steps += 1
            # Count work performed, including replay after an older checkpoint.
            # A missing attempt estimate leaves the lifetime total unknown.
            if completed.estimated_flops is None:
                manifest.pop('estimated_training_flops', None)
            elif 'estimated_training_flops' in manifest:
                manifest['estimated_training_flops'] += completed.estimated_flops
            manifest['steps'] = completed.step
            durable = manifest['last_durable_step']
            manifest['possible_lost_steps'] = manifest['steps'] - durable if durable is not None else manifest['steps']
            # One completed update consumes exactly one global batch; accumulation
            # and world size split that batch without changing how many real
            # examples the step drew.
            batch = row['global_batch_size'] if type(row.get('global_batch_size')) is int and row['global_batch_size'] > 0 else global_batch_size
            progress = {'samples_seen': completed.step * batch, 'training_seconds': training_seconds()}
            rate = throughput.observe(step_seconds)
            if rate is not None:
                progress['steps_per_second'] = rate
                manifest['steps_per_second'] = rate
            manifest.update(samples_seen=progress['samples_seen'], training_seconds=progress['training_seconds'])
            is_attempt_final = (
                completed.step >= config['training']['steps']
                or bool(getattr(execution, 'training_complete', False))
                or (stop_after_steps is not None and attempt_steps >= stop_after_steps)
            )
            decision = metric_cadence.observe_and_decide(
                completed.step,
                step_seconds,
                total_steps=config['training']['steps'],
                attempt_step=attempt_steps,
                force=is_attempt_final,
                has_train_metrics=has_train_metrics,
            )
            manifest['metric_cadence'] = metric_cadence.snapshot()
            metrics, statuses, publication = select_metrics(
                config, catalog, row, completed.step, step_seconds, progress,
                publish_now=decision.publish_metrics,
            )
            custom_values, custom_statuses = custom_metrics.evaluate(dict(row, step=completed.step, step_seconds=step_seconds),
                {'run_id': manifest['run_id'], 'attempt_id': attempt_id, 'step': completed.step})
            metrics.update(custom_values)
            statuses.update(custom_statuses)
            if custom_values:
                publication = 'sampled'
            loss_kwargs = {"d_loss": row.get("d_loss"), "g_loss": row.get("g_loss")} if publication != "disabled" else {}
            should_emit_train = decision.emit_train_event or bool(custom_values) or bool(custom_statuses)
            if should_emit_train:
                emit('train', metrics=metrics, measurement_status=statuses, metric_publication=publication,
                     total_steps=config['training']['steps'],
                     **loss_kwargs,
                     **progress,
                     **{key: row[key] for key in ('global_batch_size', 'local_batch_size', 'world_size',
                                                 'accumulation_steps', 'microbatch_size') if key in row})
            elif on_event is not None:
                from .bounded_cli_output import CLIProgress
                if type(on_event) is CLIProgress:
                    on_event.output.policy.refresh(on_event.output.stderr)
                    if completed.step % on_event.output.policy.every == 0:
                        cli_row = dict(
                            schema_version=2, event='train', run_id=manifest['run_id'],
                            stream_id='training', stream_generation=manifest['run_id'],
                            catalog=catalog_revision, attempt_id=attempt_id,
                            sequence=sequence, step=completed.step,
                            seconds=time.monotonic() - started,
                            metrics=metrics, measurement_status=statuses,
                            metric_publication=publication,
                            total_steps=config['training']['steps'],
                            **loss_kwargs, **progress,
                        )
                        try:
                            execution.observe(on_event, cli_row)
                        except FatalExecutionError:
                            raise
                        except Exception as exc:
                            try:
                                warnings.warn(f'Run event observer failed: {exc}', RuntimeWarning)
                            except Warning:
                                pass
            for extra_item in getattr(completed, 'extra_events', ()) or ():
                if not isinstance(extra_item, dict):
                    continue
                extra_event_name = extra_item.get('event')
                if not isinstance(extra_event_name, str) or not extra_event_name:
                    continue
                extra_step = extra_item.get('step')
                extra_step = extra_step if type(extra_step) is int and extra_step >= 0 else None
                extra_payload = {
                    k: v
                    for k, v in extra_item.items()
                    if k not in (
                        'event', 'step', 'schema_version', 'run_id', 'stream_id',
                        'stream_generation', 'catalog', 'attempt_id', 'sequence', 'seconds',
                    )
                }
                emit(extra_event_name, _step=extra_step, **extra_payload)
            if publication == 'sampled':
                now_summary = time.monotonic()
                if (
                    last_summary_write == 0.0
                    or is_attempt_final
                    or (now_summary - last_summary_write) >= DEFAULT_SUMMARY_MIN_INTERVAL
                ):
                    write_summary_json(run_dir, manifest, metrics=metrics)
                    notify_mirror()
                    last_summary_write = now_summary
                    pending_summary_metrics = None
                else:
                    pending_summary_metrics = dict(metrics)
            periodic_checkpoint = manifest['steps'] % checkpoint_every == 0
            if periodic_checkpoint:
                checkpoint_now()
            poll_requests(force=periodic_checkpoint)
            if not is_stopping():
                evaluation_ready = evaluations.queue_due()
                preview_due = preview_cadence.due(completed.step, step_seconds)
                if preview_due and (not evaluation_ready or wait_for_observations(preview=True)):
                    preview_now()
                if evaluation_ready:
                    queued = [name for name, status in custom_statuses.items() if status['status'] == 'queued']
                    if wait_for_observations(preview=preview_due, metrics=queued):
                        if pending_summary_metrics is not None:
                            write_summary_json(run_dir, manifest, metrics=pending_summary_metrics)
                            notify_mirror()
                            pending_summary_metrics = None
                            last_summary_write = time.monotonic()
                        publish()
                        evaluations.submit_pending()
                if evaluations.training_paused:
                    publish()
                    def _pause_tick(*, progress_changed=False):
                        poll_requests()
                        publish(wait=False)
                    evaluations.wait_while_paused(
                        stop_requested=lambda: is_stopping() or (max_seconds is not None and time.monotonic() - started >= max_seconds),
                        on_tick=_pause_tick,
                    )
                    publish(wait=False)
            publish(wait=False)
        evaluations.close(stop_requested=is_stopping)
        collect_custom(final=True)
        collect_preview(final=True)
        poll_requests(force=True)
        # Reconcile one transient lost acknowledgement before ending the attempt.
        # Saved request IDs identify the existing checkpoint and avoid a second save.
        poll_requests(force=True)
        if manifest['last_durable_step'] != manifest['steps']:
            checkpoint_now()
        elif (custom_publications != checkpoint_custom_publications
                or preview_publications != checkpoint_preview_publications):
            commit_events()
        if stop is not None and stop.reason:
            manifest['stop_reason'] = stop.reason
        elif control_stop_requested and not manifest.get('stop_reason'):
            manifest['stop_reason'] = 'stop_request'
        if execution.inference_available and not is_stopping():
            bundle_dir = attempt_dir / 'inference'
            bundle_dir.mkdir()
            sync_directory(attempt_dir)
            identity = {'run_id': manifest['run_id'], 'attempt_id': attempt_id,
                                         'attempt_index': index, 'sample_sequence': manifest['next_sample_sequence'],
                                         'name': sample_name(manifest.get('preview_name'))}
            manifest['next_sample_sequence'] += 1
            publish()
            artifacts = execution.inference(bundle_dir, identity)
            manifest.update(bundle_path=str(artifacts.bundle_path), sample_path=str(artifacts.sample_path))
        shutdown()
        completed_training = (
            manifest['steps'] == config['training']['steps']
            or (bool(getattr(execution, 'training_complete', False))
                and not is_stopping()
                and not manifest.get('stop_reason'))
        )
        manifest['status'] = 'complete' if completed_training else 'stopped'
        publish()
        emit(manifest['status'], stop_reason=manifest['stop_reason'], checkpoint_path=manifest['checkpoint_path'])
        write_summary_json(run_dir, manifest, metrics=pending_summary_metrics, status=manifest['status'])
        request_reader.close(wait=True)
        journal.close()
        notify_mirror()
        return manifest
    except BaseException as exc:
        # Execution may contain a half update: NEVER checkpoint in this handler.
        if request_reader is not None:
            request_reader.close()
        if stop is not None and stop.reason:
            manifest['stop_reason'] = stop.reason
        try:
            if evaluations is not None:
                evaluations.close(cancel=True)
        except BaseException as cleanup_error:
            manifest['evaluation_shutdown_error'] = f'{type(cleanup_error).__name__}: {cleanup_error}'[:1000]
        try:
            custom_metrics.close(drain=False)
        except BaseException as cleanup_error:
            manifest['metric_shutdown_error'] = f'{type(cleanup_error).__name__}: {cleanup_error}'[:1000]
        try:
            shutdown()
        except BaseException as cleanup_error:
            manifest['shutdown_error'] = f'{type(cleanup_error).__name__}: {cleanup_error}'[:1000]
        manifest.update(status='interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed',
                        error=f'{type(exc).__name__}: {exc}')
        manifest.setdefault('initial_source', _json_value(manifest.get('source', {})))
        manifest.setdefault('initial_source_origin', 'run-start')
        try:
            if not journal.failed:
                publish()
                emit(manifest['status'], error=manifest['error'], checkpoint_path=manifest['checkpoint_path'])
            else:
                # The writer has stopped on failure; preserve failure visibility
                # without asking that failed worker to publish again.
                atomic_json(run_dir / 'manifest.json', manifest)
                atomic_json(attempt_dir / 'manifest.json', manifest)
            write_summary_json(run_dir, manifest, status=manifest['status'])
        finally:
            journal.close()
        raise
