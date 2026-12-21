"""Plain-function adapters for the existing metric plugin protocol.

Users write ordinary functions; these classes give them the engine's
``describe()`` / ``evaluate()`` contract, so they run in the same bounded workers
with the same scheduling, receipts and catalog as class-based metrics.

A metric (cheap, every few steps) is a function of update scalars::

    def d_over_g(d, g):            # inputs = { d = "d_loss", g = "g_loss" }
        return d / g

An evaluation (expensive, from an EMA snapshot) is a function of the whole
generated and reference sets, concatenated along the batch axis::

    def modes_covered(generated, reference, side=10):
        ...
        return 0.93

``reduce = "stream"`` passes the bounded batch iterator instead, for sets too
large to hold at once. Returning ``{"edges": [...], "counts": [...]}`` with
``kind = "histogram"`` publishes a distribution.

The function's source file hash is part of the metric description, so editing
the function gives the metric a new definition hash on the next attempt.
"""
from collections.abc import Mapping
import hashlib
import inspect
from pathlib import Path

from .item_data import import_object


def _described(fn_path, fn, kind, label, unit, direction, description):
    source = inspect.getsourcefile(fn)
    digest = hashlib.sha256(Path(source).read_bytes()).hexdigest() if source else 'unavailable'
    text = f'{description + " " if description else ""}fn={fn_path} source_sha256={digest}'
    return {'kind': kind, 'label': label or fn_path.split(':')[1], 'unit': unit,
            'direction': direction, 'description': text[:1000]}


class ScalarFunction:
    """A metric: ``fn(**bound_update_scalars, **args) -> number``."""

    def __init__(self, fn, args=None, label=None, unit='value', direction='none', description=None):
        self.fn_path, self.fn, self.args = fn, import_object(fn), dict(args or {})
        self._description = _described(fn, self.fn, 'scalar', label, unit, direction, description)

    def describe(self):
        return dict(self._description)

    def evaluate(self, *, context, **inputs):
        return float(self.fn(**inputs, **self.args))


def _is_ndarray(value):
    return type(value).__module__ == 'numpy' and type(value).__name__ == 'ndarray'


def _detach_cpu(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {k: _detach_cpu(v) for k, v in value.items()}
    if isinstance(value, tuple) and hasattr(value, '_fields'):
        return type(value)(*(_detach_cpu(v) for v in value))
    if isinstance(value, list):
        return [_detach_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_detach_cpu(v) for v in value)
    return value


def _is_batched_column(value, size, *, _depth=0):
    """Whether ``value`` is a batched column of length ``size`` (matches worker struct-of-arrays rules)."""
    import torch
    if _depth > 32:
        return False
    if isinstance(value, torch.Tensor):
        return value.ndim >= 1 and len(value) == size
    if _is_ndarray(value):
        return value.ndim >= 1 and len(value) == size
    if isinstance(value, Mapping):
        return bool(value) and all(_is_batched_column(v, size, _depth=_depth + 1) for v in value.values())
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(el, (torch.Tensor, Mapping, list, tuple)) or _is_ndarray(el) for el in value):
            if all(_is_batched_column(el, size, _depth=_depth + 1) for el in value):
                return True
        return len(value) == size
    return False


def _infer_batch_size(batch):
    """Infer sample count of one yielded evaluation batch, preferring tensors/arrays over sequences."""
    import torch

    def _find_array_len(value, depth=0):
        if depth > 32:
            return None
        if isinstance(value, torch.Tensor) and value.ndim >= 1:
            return len(value)
        if _is_ndarray(value) and value.ndim >= 1:
            return len(value)
        if isinstance(value, Mapping):
            for subval in value.values():
                found = _find_array_len(subval, depth + 1)
                if found is not None:
                    return found
        return None

    for item in batch.values():
        if isinstance(item, torch.Tensor) and item.ndim >= 1:
            return len(item)
        if _is_ndarray(item) and item.ndim >= 1:
            return len(item)
    for item in batch.values():
        found = _find_array_len(item)
        if found is not None:
            return found
    for item in batch.values():
        if isinstance(item, (list, tuple)) and not (isinstance(item, tuple) and hasattr(item, '_fields')):
            return len(item)
    return None


def _concat_parts(parts, batch_sizes=None):
    import torch
    first = parts[0]
    if all(isinstance(p, torch.Tensor) for p in parts):
        return torch.cat(parts, dim=0)
    if _is_ndarray(first):
        import numpy as np
        if all(isinstance(p, np.ndarray) for p in parts):
            return np.concatenate(parts, axis=0)
    if all(isinstance(p, Mapping) and p.keys() == first.keys() for p in parts):
        return {k: _concat_parts([p[k] for p in parts], batch_sizes=batch_sizes) for k in first}
    if all(isinstance(p, tuple) and hasattr(p, '_fields') and type(p) is type(first) for p in parts):
        return type(first)(*(
            _concat_parts([p[i] for p in parts], batch_sizes=batch_sizes)
            for i in range(len(first))
        ))
    if all(isinstance(p, list) for p in parts) or all(isinstance(p, tuple) for p in parts):
        seq_type = list if isinstance(first, list) else tuple
        if (batch_sizes is not None
                and first
                and all(len(p) == len(first) for p in parts)
                and all(isinstance(el, (torch.Tensor, Mapping, list, tuple)) or _is_ndarray(el) for p in parts for el in p)
                and all(_is_batched_column(el, sz) for p, sz in zip(parts, batch_sizes) for el in p)):
            try:
                return seq_type(
                    _concat_parts([p[i] for p in parts], batch_sizes=batch_sizes)
                    for i in range(len(first))
                )
            except ValueError:
                pass
        out = []
        for p in parts:
            out.extend(p)
        return seq_type(out)
    raise ValueError(f'Cannot concatenate evaluation inputs of inconsistent or unsupported type: {type(first).__name__}')


class SnapshotFunction:
    """An evaluation: ``fn(generated=..., reference=..., **args)`` over the full set."""

    def __init__(self, fn, args=None, reduce='concat', kind='scalar', label=None, unit='value',
                 direction='none', description=None):
        if reduce not in ('concat', 'stream'):
            raise ValueError('reduce must be concat or stream')
        if kind not in ('scalar', 'histogram'):
            raise ValueError('kind must be scalar or histogram')
        self.fn_path, self.fn, self.args, self.reduce, self.kind = fn, import_object(fn), dict(args or {}), reduce, kind
        self._description = _described(fn, self.fn, kind, label, unit, direction, description)

    def describe(self):
        return dict(self._description)

    def evaluate(self, *, batches, context):
        if self.reduce == 'stream':
            value = self.fn(batches, **self.args)
        else:
            collected = {}
            batch_sizes = []
            for batch in batches:
                detached_batch = {key: _detach_cpu(item) for key, item in batch.items()}
                for key, detached in detached_batch.items():
                    collected.setdefault(key, []).append(detached)
                batch_sizes.append(_infer_batch_size(detached_batch))
            known_sizes = batch_sizes if all(s is not None for s in batch_sizes) else None
            value = self.fn(
                **{key: _concat_parts(parts, batch_sizes=known_sizes) for key, parts in collected.items()},
                **self.args,
            )
        if self.kind == 'histogram':
            return {'edges': [float(x) for x in value['edges']], 'counts': [float(x) for x in value['counts']]}
        return float(value)


class FunctionLoss:
    """Calls function(**inputs, **args); holds no state."""
    resume_stateless = True

    def __init__(self, fn, args=None):
        self.fn = import_object(fn) if isinstance(fn, str) else fn
        self.args = dict(args or {})

    def __call__(self, **inputs):
        return self.fn(**inputs, **self.args)
