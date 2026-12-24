"""Numerical snapshot evaluator, imported only inside its bounded worker."""
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import socket
import time

import numpy as np
import torch

from .artifacts import _restore_buffers
from .config import resolve_inference_config
from .data import EvaluationDataExhausted
from .metric_plugins import _factory, check_evaluation_data, finite_json, scalar_values
from .recipes import ComponentGraph, construct, detach, execution_device, make_prior, move_tensors

MAX_BATCH_ELEMENTS = 16 * 1024 * 1024
# Non-tensor metadata (strings, bytes, per-sample dicts) stays bounded per batch.
MAX_BATCH_METADATA_BYTES = 64 * 1024 * 1024
MAX_BATCH_DEPTH = 32
# The protocol, and so the whole result, must fit the 64 KiB plugin budget.
MAX_DATA_IDENTITY_BYTES = 16 * 1024
MAX_IDENTITY_FIELD_BYTES = 1024


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _bounded_identity(identity):
    """Protocol-sized data identity: oversized fields become their SHA-256 and size.

    An image_folder identity lists every file, so a few hundred images would
    exceed the plugin budget. The digests still pin the content exactly.
    """
    encoded = _canonical(identity)
    if len(encoded) <= MAX_DATA_IDENTITY_BYTES:
        return json.loads(encoded)
    result = {'identity_sha256': hashlib.sha256(encoded).hexdigest()}
    if isinstance(identity, dict):
        for key, value in identity.items():
            field = _canonical(value)
            result[key] = json.loads(field) if len(field) <= MAX_IDENTITY_FIELD_BYTES else {
                'sha256': hashlib.sha256(field).hexdigest(), 'bytes': len(field),
                **({'items': len(value)} if isinstance(value, (list, dict)) else {})}
    if len(_canonical(result)) > MAX_DATA_IDENTITY_BYTES:
        result = {'identity_sha256': result['identity_sha256']}
    return result


def _draw(data, size, generator, count, sample_count):
    # A StopIteration raised inside the batches() generator would otherwise
    # surface as PEP 479's bare "generator raised StopIteration".
    try:
        return data(size, generator=generator)
    except StopIteration:
        raise EvaluationDataExhausted(
            f'Evaluation data ran out after {count} of {sample_count} samples; lower the '
            f'evaluation sample count or use evaluation data with at least {sample_count} items') from None


def _inspect_batch_value(value, size, path, stats, *, inside_sample=False, depth=0):
    """Validate batch alignment and accumulate tensor-element / metadata budgets."""
    if depth > MAX_BATCH_DEPTH:
        raise ValueError(f'Evaluation batch field {path!r} exceeds maximum nesting depth ({MAX_BATCH_DEPTH})')
    if isinstance(value, torch.Tensor):
        if not inside_sample and (value.ndim < 1 or len(value) != size):
            raise ValueError(
                f'Evaluation batch field {path!r} tensor must have batch length {size}, '
                f'got shape {tuple(value.shape)}'
            )
        stats['elements'] += value.numel()
        return
    if isinstance(value, np.ndarray):
        if not inside_sample and (value.ndim < 1 or len(value) != size):
            raise ValueError(
                f'Evaluation batch field {path!r} array must have batch length {size}, '
                f'got shape {value.shape}'
            )
        stats['elements'] += int(value.size)
        return
    if isinstance(value, Mapping):
        if inside_sample:
            stats['items'] += 1
            for subkey, subval in value.items():
                if isinstance(subkey, str):
                    stats['bytes'] += len(subkey.encode('utf-8'))
                _inspect_batch_value(subval, size, f'{path}.{subkey}', stats, inside_sample=True, depth=depth + 1)
        else:
            if not value:
                raise ValueError(f'Evaluation batch field {path!r} mapping must be non-empty')
            for subkey, subval in value.items():
                _inspect_batch_value(subval, size, f'{path}.{subkey}', stats, inside_sample=False, depth=depth + 1)
        return
    if isinstance(value, (list, tuple)):
        if inside_sample:
            stats['items'] += 1
            for idx, item in enumerate(value):
                _inspect_batch_value(item, size, f'{path}.{idx}', stats, inside_sample=True, depth=depth + 1)
            return
        # Outside a sample, a list/tuple is either a collated struct-of-arrays
        # (every child is itself a batched field of length ``size``) or a
        # per-sample sequence of length ``size`` (strings, ints, metadata dicts,
        # ragged per-sample tensors, etc.).
        if value and all(isinstance(item, (torch.Tensor, np.ndarray, Mapping, list, tuple)) for item in value):
            probe = {'elements': 0, 'items': 0, 'bytes': 0}
            try:
                for idx, item in enumerate(value):
                    _inspect_batch_value(item, size, f'{path}.{idx}', probe, inside_sample=False, depth=depth + 1)
            except ValueError:
                pass
            else:
                stats['elements'] += probe['elements']
                stats['items'] += probe['items']
                stats['bytes'] += probe['bytes']
                return
        if len(value) != size:
            raise ValueError(
                f'Evaluation batch field {path!r} sequence must have batch length {size}, '
                f'got length {len(value)}'
            )
        for idx, item in enumerate(value):
            _inspect_batch_value(item, size, f'{path}.{idx}', stats, inside_sample=True, depth=depth + 1)
        return
    if not inside_sample:
        raise ValueError(
            f'Evaluation batch field {path!r} must be a batched tensor, array, mapping, or sequence '
            f'of length {size}, got {type(value).__name__}'
        )
    stats['items'] += 1
    if isinstance(value, str):
        stats['bytes'] += len(value.encode('utf-8'))
    elif isinstance(value, (bytes, bytearray)):
        stats['bytes'] += len(value)


def _validate_batch(batch, size, *, needs_real):
    if not isinstance(batch, dict):
        raise ValueError('Evaluation data must return a batched real tensor' if needs_real
                         else 'Evaluation data must return a batch dictionary')
    if 'real' in batch:
        real = batch['real']
        if not isinstance(real, torch.Tensor) or real.ndim < 1 or len(real) != size:
            raise ValueError('Evaluation data must return a batched real tensor')
    elif needs_real:
        raise ValueError('Evaluation data must return a batched real tensor')
    elif not batch:
        raise ValueError('Evaluation data must return a non-empty batch dictionary')
    stats = {'elements': 0, 'items': 0, 'bytes': 0}
    for key, value in batch.items():
        _inspect_batch_value(value, size, f'batch.{key}', stats, inside_sample=False)
    if stats['elements'] > MAX_BATCH_ELEMENTS or stats['items'] > MAX_BATCH_ELEMENTS:
        raise ValueError('Evaluation input batch exceeds element budget')
    if stats['bytes'] > MAX_BATCH_METADATA_BYTES:
        raise ValueError('Evaluation input batch exceeds metadata byte budget')


def _resolve_batch_binding(batch, path, size, *, input_name):
    parts = path.split('.')
    if parts[0] != 'batch' or len(parts) < 2 or any(not part or any(ch.isspace() for ch in part) for part in parts):
        raise ValueError(
            f'Evaluation input {input_name!r} has malformed batch binding {path!r}; '
            'expected "batch.<field>" with non-empty dot-separated path segments'
        )
    cur = batch
    traversed = 'batch'
    for part in parts[1:]:
        if isinstance(cur, Mapping):
            if part not in cur:
                available = sorted(str(k) for k in cur.keys())
                if traversed == 'batch':
                    raise ValueError(
                        f'Evaluation input {input_name!r} bound to {path!r} not found in evaluation batch '
                        f'(missing key {part!r}; available batch keys: {available})'
                    )
                raise ValueError(
                    f'Evaluation input {input_name!r} bound to {path!r} failed at segment {part!r} '
                    f'of {traversed!r} (available keys: {available})'
                )
            cur = cur[part]
        elif isinstance(cur, (list, tuple)):
            if isinstance(cur, tuple) and hasattr(cur, '_fields') and part in cur._fields:
                cur = getattr(cur, part)
            else:
                try:
                    idx = int(part)
                except ValueError:
                    raise ValueError(
                        f'Evaluation input {input_name!r} bound to {path!r} cannot index '
                        f'{type(cur).__name__} {traversed!r} with non-integer segment {part!r}'
                    ) from None
                if not -len(cur) <= idx < len(cur):
                    raise ValueError(
                        f'Evaluation input {input_name!r} bound to {path!r} index {idx} out of range '
                        f'for {traversed!r} (length {len(cur)})'
                    )
                cur = cur[idx]
        else:
            raise ValueError(
                f'Evaluation input {input_name!r} bound to {path!r} cannot traverse into '
                f'{type(cur).__name__} at segment {part!r} of {traversed!r}'
            )
        traversed = f'{traversed}.{part}'
    _inspect_batch_value(cur, size, path, {'elements': 0, 'items': 0, 'bytes': 0}, inside_sample=False)
    return cur


def _is_finite_value(value, *, depth=0):
    if depth > MAX_BATCH_DEPTH:
        return False
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() or value.is_complex():
            return bool(torch.isfinite(value).all())
        return True
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.floating) or np.issubdtype(value.dtype, np.complexfloating):
            return bool(np.isfinite(value).all())
        return True
    if isinstance(value, (float, np.floating)):
        return bool(math.isfinite(float(value)))
    if isinstance(value, (complex, np.complexfloating)):
        return bool(math.isfinite(float(value.real)) and math.isfinite(float(value.imag)))
    if isinstance(value, Mapping):
        return all(_is_finite_value(v, depth=depth + 1) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_is_finite_value(v, depth=depth + 1) for v in value)
    return True


def _sources(objects):
    result = {}
    for value in objects:
        module = inspect.getmodule(value)
        path = Path(getattr(module, '__file__', ''))
        if not path.is_file():
            raise ValueError('Evaluation sources must be inspectable files')
        result[module.__name__] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


class _ProgressWriter:
    """Throttled, best-effort atomic progress writer for live UI observability."""

    def __init__(self, path, *, sample_count, device, hostname):
        self._path = Path(path) if path else None
        self._sample_count = int(sample_count)
        self._device = str(device)
        self._hostname = str(hostname)
        self._started_mono = time.monotonic()
        self._eval_started_mono = None
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._last_write = 0.0
        self._last_phase = None

    def set_device(self, device):
        self._device = str(device)

    def mark_eval_start(self):
        if self._eval_started_mono is None:
            self._eval_started_mono = time.monotonic()

    def write(self, phase, samples_done=0, *, force=False):
        if self._path is None:
            return
        now = time.monotonic()
        if not force and phase == self._last_phase and (now - self._last_write) < 0.4:
            return
        elapsed = max(0.0, now - self._started_mono)
        done = max(0, min(int(samples_done), self._sample_count))
        fraction = (done / self._sample_count) if self._sample_count > 0 else 0.0
        sps = None
        eta = None
        if phase == 'evaluating' and done > 0 and self._eval_started_mono is not None:
            batch_elapsed = max(1e-6, now - self._eval_started_mono)
            sps = round(done / batch_elapsed, 2)
            remaining = max(0, self._sample_count - done)
            eta = round(remaining / (done / batch_elapsed), 2) if remaining > 0 else 0.0
        elif phase == 'finalizing':
            eta = 0.0
        payload = {
            'schema_version': 1,
            'phase': phase,
            'samples_done': done,
            'sample_count': self._sample_count,
            'progress': round(fraction, 4),
            'samples_per_second': sps,
            'elapsed_seconds': round(elapsed, 2),
            'eta_seconds': eta,
            'device': self._device,
            'hostname': self._hostname,
            'started_at': self._started_at,
            'updated_at': datetime.now(timezone.utc).isoformat(),
        }
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_name(f'.{self._path.name}.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(payload, sort_keys=True, separators=(',', ':')), encoding='utf-8')
            os.replace(tmp, self._path)
            self._last_write = now
            self._last_phase = phase
        except OSError:
            pass


def evaluate_snapshot(spec, expected, snapshot, snapshot_sha256, identity, progress_path=None):
    from .metric_evaluation import _sha256, MAX_SNAPSHOT_BYTES
    from .numerical_policy import apply_backend_policy, backend_info
    path = Path(snapshot)
    if path.is_symlink() or not 0 < path.stat().st_size <= MAX_SNAPSHOT_BYTES or _sha256(path) != snapshot_sha256:
        raise ValueError('Pinned evaluation snapshot identity changed')
    evaluation = spec['evaluation']
    hostname = socket.gethostname()
    progress = _ProgressWriter(
        progress_path,
        sample_count=evaluation.get('sample_count', 0),
        device=evaluation.get('device', 'cuda'),
        hostname=hostname,
    )
    progress.write('initializing', 0, force=True)
    seed = evaluation['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(saved, dict) or saved.get('schema_version') != 1 or saved.get('kind') != 'ema-inference':
        raise ValueError('Evaluation requires a current EMA inference bundle')
    owner = saved.get('identity', {})
    if owner.get('run_id') != identity['run_id'] or not isinstance(owner.get('attempt_id'), str) or type(saved.get('step')) is not int:
        raise ValueError('Snapshot lacks validated run/attempt/update provenance')
    if 'source_step' in identity and (saved['step'] != identity['source_step'] or
            any(owner.get(key) != identity.get(key) for key in ('attempt_id', 'attempt_index', 'evaluation_id'))):
        raise ValueError('Interval snapshot differs from the requested source step or attempt identity')
    config = resolve_inference_config(saved['config'])
    generated_binding = evaluation.get('generated', config['sampling'].get('generated', 'generated'))
    bindings = {name: (generated_binding if source == 'evaluation.generated' else
                       'batch.real' if source == 'evaluation.reference' else source)
                for name, source in spec['inputs'].items()}
    for binding in bindings.values():
        if binding.startswith('components.') and binding.split('.')[1] not in saved['components']:
            raise ValueError(f'Snapshot does not contain evaluation.generated component: {binding}')
    apply_backend_policy({'training': {**config['training'], 'device': evaluation['device']}})
    device = execution_device(evaluation['device'])
    progress.set_device(device)
    progress.write('initializing', 0, force=True)
    graph = ComponentGraph(saved['components']).float().eval().requires_grad_(False)
    for name, model in graph.models.items():
        model.load_state_dict(saved['model_states'][name])
        _restore_buffers(model, saved['model_buffers'][name])
    prior = make_prior(config['prior'], device='cpu', recipe=config.get('recipe')).float().eval().requires_grad_(False)
    prior.load_state_dict(saved['prior'])
    _restore_buffers(prior, saved['prior_buffers'])
    graph, prior = graph.to(device), prior.to(device)
    data = construct(evaluation['data'])
    data_identity = data.resume_identity() if callable(getattr(data, 'resume_identity', None)) else None
    if data_identity is None:
        if ':' in evaluation['data']['factory']:
            raise ValueError('Custom evaluation data must expose resume_identity() for dataset/protocol provenance')
        data_identity = {'factory': evaluation['data']['factory'], 'args': evaluation['data']['args']}
    # An item dataset without identity() names only its import path and args,
    # which do not pin its content, so reference results derived from it are not reusable.
    content_pinned = not (isinstance(data_identity, dict) and data_identity.get('kind') == 'item_data'
                          and data_identity.get('dataset_identity') is None)
    data_identity_sha256 = hashlib.sha256(_canonical(data_identity)).hexdigest()
    data_identity = _bounded_identity(data_identity)
    check_evaluation_data(data, evaluation, spec['inputs'])
    instance, description = _factory(spec['factory'], spec['args'])
    if description != expected:
        raise ValueError('Metric source or descriptor changed since runtime preflight')
    constructors = [evaluation['data'], *saved['components'].values()]
    factory_modules = [importlib.import_module(value['factory'].split(':', 1)[0])
                       for value in constructors if ':' in value.get('factory', '')]
    code = _sources([type(data), type(prior), *[type(module) for module in graph.modules()],
                     *factory_modules, evaluate_snapshot, apply_backend_policy])
    # Everything that fixes the reference images and the backend their features
    # are computed on; a metric adds its own weights/version before caching.
    # Built-in reference extractors disable TF32 during evaluation, so normalize
    # TF32 flags here to avoid spurious cache misses from training TF32 policy.
    reference_backend = dict(backend_info(), matmul_allow_tf32=False, cudnn_allow_tf32=False)
    reference_identity = {
        'data_identity_sha256': data_identity_sha256,
        'data_sources': {name: code[name] for name in _sources([type(data)])},
        'data_factory': evaluation['data']['factory'], 'sample_count': evaluation['sample_count'],
        'batch_size': evaluation['batch_size'], 'seed': seed, 'inputs': spec['inputs'],
        'device': str(device), 'torch': torch.__version__, 'numpy': np.__version__,
        'backend': reference_backend} if content_pinned else None
    if reference_identity is not None and ':' in evaluation['data']['factory']:
        module = evaluation['data']['factory'].split(':', 1)[0]
        reference_identity['data_sources'][module] = code[module]
    data_seed = evaluation.get('data_seed', seed + 1)
    if reference_identity is not None and 'data_seed' in evaluation:
        reference_identity['data_seed'] = data_seed
    data_rng = torch.Generator().manual_seed(data_seed)
    prior_rng = torch.Generator(device=device).manual_seed(evaluation.get('prior_seed', seed + 2))
    count = 0
    observed_backend = None
    runtime = {'torch': torch.__version__, 'numpy': np.__version__, 'device': str(device),
               'backend': backend_info(), 'configured_training_backend': config['training']['backend']}
    needs_real = (
        any(path == 'batch.real' or path.startswith('batch.real.') for path in bindings.values())
        or any(
            path == 'batch' or path == 'batch.real' or path.startswith('batch.real.')
            for comp_spec in saved['components'].values()
            for path in comp_spec.get('inputs', {}).values()
        )
    )
    def batches():
        nonlocal count, observed_backend
        progress.mark_eval_start()
        progress.write('evaluating', 0, force=True)
        while count < evaluation['sample_count']:
            size = min(evaluation['batch_size'], evaluation['sample_count'] - count)
            batch = _draw(data, size, data_rng, count, evaluation['sample_count'])
            _validate_batch(batch, size, needs_real=needs_real)
            batch = move_tensors(detach(batch), device)
            z, _ = prior.sample(size, generator=prior_rng)
            effective_backend = backend_info()
            if observed_backend is not None and observed_backend != effective_backend:
                raise ValueError('Evaluation backend settings changed between generated batches')
            observed_backend = effective_backend
            runtime['backend'] = effective_backend
            graph_context = graph.generate(z, batch, prior=prior)
            resolved = {}
            for name, path in bindings.items():
                if path in resolved:
                    continue
                if path == 'batch' or path.startswith('batch.'):
                    resolved[path] = _resolve_batch_binding(batch, path, size, input_name=name)
                else:
                    resolved[path] = detach(graph.resolve(path, graph_context))
            generated = [value for path, value in resolved.items() if not (path == 'batch' or path.startswith('batch.'))]
            if (any(not isinstance(t, torch.Tensor) or t.ndim < 1 or len(t) != size for t in generated)
                    or sum(t.numel() for t in generated) > MAX_BATCH_ELEMENTS
                    or any(not _is_finite_value(t) for t in generated)
                    or ('real' in batch and not _is_finite_value(batch['real']))
                    or any(not _is_finite_value(resolved[path]) for path in resolved if path.startswith('batch.'))):
                raise ValueError('Evaluation generated/reference tensors must be finite and bounded')
            count += size
            yield {name: resolved[path] for name, path in bindings.items()}
            progress.write('evaluating', count, force=(count >= evaluation['sample_count']))
        progress.write('finalizing', count, force=True)
    protocol = {'schema_version': 1, 'metric_factory': spec['factory'], 'factory_sources': description['factory_sources'],
                'args': spec['args'], 'inputs': spec['inputs'], 'data_identity': data_identity,
                'evaluation': evaluation, 'ema': True, 'sources': code,
                'generated_binding': generated_binding,
                'runtime': runtime}
    with torch.inference_mode():
        value = instance.evaluate(batches=batches(), context={'sample_count': evaluation['sample_count'],
                                  'seed': seed, 'step': saved['step'], 'snapshot_sha256': snapshot_sha256,
                                  'run_id': identity['run_id'], 'attempt_id': owner['attempt_id'],
                                  'reference_identity': reference_identity})
    if count != evaluation['sample_count']:
        raise ValueError('Snapshot metric did not consume its complete declared evaluation sample count')
    if description['descriptor']['kind'] == 'scalars':
        values = scalar_values(value, description['descriptor']['outputs'])
        return finite_json({'values': values, 'protocol': protocol, 'snapshot_identity': owner, 'step': saved['step']})
    value = finite_json(value)
    if description['descriptor']['kind'] == 'scalar':
        if type(value) not in (int, float):
            raise ValueError('Scalar snapshot metric must return a finite Python number')
    else:
        if not isinstance(value, dict) or set(value) != {'edges', 'counts'}:
            raise ValueError('Histogram metric must return edges and counts')
        edges, counts = value['edges'], value['counts']
        if (not isinstance(edges, list) or not isinstance(counts, list) or not 1 <= len(counts) <= 512
                or len(edges) != len(counts) + 1 or any(type(item) not in (int, float) for item in edges + counts)
                or any(a >= b for a, b in zip(edges, edges[1:])) or any(item < 0 for item in counts)):
            raise ValueError('Histogram requires finite ordered edges and at most 512 nonnegative counts')
    return finite_json({'value': value, 'protocol': protocol, 'snapshot_identity': owner, 'step': saved['step']})
