"""Explicit HyperGAN recovery contract, independent of release provenance.

Bump CURRENT_VERSION when a known change makes saved state or continuation
semantics incompatible. Schema-1 checkpoints written before this field existed
use version 1. Git revisions and package versions identify what ran; they do not
decide whether HyperGAN can restore it. External components and numerical runtime
settings retain their existing strict checks.
"""
import json
import warnings


CURRENT_VERSION = 2

# Audited 0.5.0 -> 0.6.0 constructor migration. Saved prior buffers/read settings
# still restore exactly; loss and penalty implementations must remain identical.
# These are exact source digests, not a blanket exception for library upgrades.
PARTICLEGAN_060_MIGRATION = {
    'particlegan.particle_prior': (
        'eabbc41c3c42376e0b748b06a87fae4f8d10314002dfd888a5bd30e8f311b69b',
        '17e39404cefca5963c82d9981f8582ea6c650c9aae66b51ce11ecf05896bb9a9'),
    'particlegan.recipes': (
        '33ea97c94f4dd79ee2c5451cdf9e9ce98272921d71a300918258e8df3e6a88bc',
        '79c4449d804f1b701dde8d4578c676ef31ceb4806f12705b8a237cec821d0cc9'),
}

class HyperGANHardwareWarning(RuntimeWarning):
    """Structured warning emitted when running or resuming on differing hardware or topology."""
    pass


# Keys that say which hardware ran a checkpoint and how it was laid out. A
# difference confined to these warns (HyperGANHardwareWarning) and resumes, by
# owner Decision D9 (reports/human-feedback.md, extending the identical-GPU
# resume of item 18): another physical card of the same model, a different GPU
# model or compute capability, world size or rank device list, device string,
# platform or machine, NCCL version or ROCm architecture. Only a swap between
# identical cards is known to be numerically neutral; a different model,
# capability or platform can select different kernels, so that run continues
# from the saved state but is not guaranteed to match an uninterrupted run bit
# for bit. The device type is still fixed, by `training.device` in the
# configuration fingerprint.
HARDWARE_TOLERANCE_KEYS = frozenset({
    'cuda.name',
    'cuda.capability',
    'cuda.rank_devices',
    'world_size',
    'device',
    'platform',
    'machine',
    'cuda.uuid',
    'cuda.visible_devices',
    'cuda.nccl',
    'cuda.gcnArchName',
})

DEVICE_IDENTITY_KEYS = HARDWARE_TOLERANCE_KEYS

# Differences confined to these keys are a swap between identical cards.
_CARD_IDENTITY_KEYS = frozenset({'cuda.uuid', 'cuda.visible_devices'})


_ELASTIC_TOPOLOGY_RUNTIME_KEYS = frozenset({
    'backend',
    'interop_threads',
    'threads',
})

_DEPENDENCY_RUNTIME_KEYS = frozenset({
    'particlegan',
})


def _is_hardware_tolerant(path: str, *, elastic_topology: bool = False, cross_device_type: bool = False) -> bool:
    if path in HARDWARE_TOLERANCE_KEYS or path.startswith('cuda.rank_devices.'):
        return True
    if elastic_topology and path in _ELASTIC_TOPOLOGY_RUNTIME_KEYS:
        return True
    if cross_device_type and (path == 'cuda' or path.startswith('cuda.')):
        return True
    return False


def format_topology_descriptor(topology, device=None) -> str:
    """Compact human-readable summary of a single-device or replicated execution topology."""
    if not isinstance(topology, dict) or not topology.get('name') or topology.get('name') == 'cpu-single':
        base = 'native/1 rank'
    else:
        name = topology.get('name', 'replicated')
        ranks = topology.get('world_size', 1)
        rank_word = 'rank' if ranks == 1 else 'ranks'
        nodes = topology.get('nodes', 1)
        nodes_suffix = f'/{nodes} nodes' if isinstance(nodes, int) and nodes > 1 else ''
        base = f'{name}/{ranks} {rank_word}{nodes_suffix}'
    if device:
        return f'{base} [{device}]'
    return base


def format_topology_change_warning(saved_topology, current_topology, *, saved_device=None,
                                   current_device=None, step=0, emit=True) -> str:
    """Build (and optionally emit) a structured warning for cross-topology or cross-device resume."""
    show_dev = bool(saved_device and current_device and saved_device != current_device)
    left = format_topology_descriptor(saved_topology, saved_device if show_dev else None)
    right = format_topology_descriptor(current_topology, current_device if show_dev else None)
    message = (
        f'Execution topology changed on resume ({left} -> {right} at step {step}); '
        'shared model/optimizer/EMA/prior state restored with re-seeded per-rank streams.'
    )
    if emit:
        warnings.warn(message, HyperGANHardwareWarning, stacklevel=2)
    return message


# Every other key in `runtime` decides numerical behaviour and stays a hard
# failure: python, numpy, torch, CUDA/cuDNN/HIP and ParticleGAN versions, dtype
# and default dtype, thread count, and the deterministic, cuDNN, TF32 and
# matmul-precision settings. The explicit-sigma library migration below
# additionally requires audited source hashes.

MAX_VALUE_CHARACTERS = 200

_ABSENT = object()


def validate_checkpoint_compatibility(metadata):
    if not isinstance(metadata, dict):
        raise ValueError('Invalid HyperGAN checkpoint compatibility metadata')
    version = metadata.get('hypergan_checkpoint_version', 1)
    if type(version) is not int or version != CURRENT_VERSION:
        raise ValueError(
            f'Unsupported HyperGAN checkpoint compatibility version: {version!r}; '
            f'this installation supports version {CURRENT_VERSION}')


def _same(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _flatten(value, prefix=''):
    """Dotted key paths for nested metadata, so a difference names one field."""
    flat = {}
    for key, item in value.items():
        path = f'{prefix}{key}'
        if isinstance(item, dict) and item:
            flat.update(_flatten(item, f'{path}.'))
        else:
            flat[path] = item
    return flat


def _render(value):
    if value is _ABSENT:
        return 'absent'
    text = json.dumps(value, sort_keys=True, allow_nan=False, default=repr)
    return text if len(text) <= MAX_VALUE_CHARACTERS else text[:MAX_VALUE_CHARACTERS] + '...'


def _differences(saved, current):
    """Every differing key path, as (path, saved value, current value)."""
    saved_flat, current_flat = _flatten(saved), _flatten(current)
    result = []
    for path in sorted(set(saved_flat) | set(current_flat)):
        left = saved_flat.get(path, _ABSENT)
        right = current_flat.get(path, _ABSENT)
        if left is _ABSENT or right is _ABSENT or not _same(left, right):
            result.append((path, left, right))
    return result


def _describe(differences):
    return '; '.join(f'{path}: saved {_render(left)}, current {_render(right)}'
                     for path, left, right in differences)


def _device_identity_warning(saved, differences):
    card = saved.get('cuda') if isinstance(saved.get('cuda'), dict) else {}
    model = card.get('name', 'the same device model')
    capability = _render(card['capability']) if 'capability' in card else 'unchanged'
    return ('Resuming on a different physical GPU of the same model '
            f'({model}, capability {capability}): {_describe(differences)}. '
            'The numerical runtime is unchanged, so the checkpoint restores as saved; '
            'export CUDA_DEVICE_ORDER=PCI_BUS_ID and select the card with '
            'CUDA_VISIBLE_DEVICES to pin one physical device across restarts.')


def validate_runtime(saved, current, *, warn=None, saved_implementation=None,
                     current_implementation=None, elastic_topology=False,
                     allow_dependency_change=False):
    """Reject an incompatible runtime, naming every differing key path.

    A difference confined to HARDWARE_TOLERANCE_KEYS warns and resumes; any
    other difference raises unless explicitly allowed by ``allow_dependency_change``
    for external dependency version keys (``_DEPENDENCY_RUNTIME_KEYS``). Returns
    the warning messages; `warn` takes a sink that receives each message instead
    of `warnings.warn`, for a caller that also records them on the run. The
    ParticleGAN migration also requires both implementation inventories and their
    exact audited hashes.
    """
    if not isinstance(saved, dict) or not isinstance(current, dict):
        raise ValueError('Invalid resume runtime metadata')
    # A HyperGAN release can change without changing its recovery contract.
    saved = {key: value for key, value in saved.items() if key != 'hypergan'}
    current = {key: value for key, value in current.items() if key != 'hypergan'}
    upgraded = ((saved.get('particlegan'), current.get('particlegan')) == ('0.5.0', '0.6.0')
                and _particlegan_060_upgrade(saved_implementation, current_implementation))
    if upgraded:
        # Also check all other external implementations before qualifying the
        # version change. A different loss/penalty cannot slip through here.
        validate_implementation(saved_implementation, current_implementation)
        saved['particlegan'] = current['particlegan']
    differences = _differences(saved, current)
    if not differences and not upgraded:
        return []
    saved_dev = str(saved.get('device', '') or '').split(':')[0]
    current_dev = str(current.get('device', '') or '').split(':')[0]
    cross_device_type = bool(
        elastic_topology
        and saved_dev in ('cpu', 'cuda')
        and current_dev in ('cpu', 'cuda')
        and saved_dev != current_dev
    )
    dep_diffs = [
        difference for difference in differences
        if allow_dependency_change and difference[0] in _DEPENDENCY_RUNTIME_KEYS
    ]
    incompatible = [
        difference for difference in differences
        if not _is_hardware_tolerant(
            difference[0],
            elastic_topology=elastic_topology,
            cross_device_type=cross_device_type,
        )
        and not (allow_dependency_change and difference[0] in _DEPENDENCY_RUNTIME_KEYS)
    ]
    if incompatible:
        raise ValueError(
            'Resume runtime/topology differs from checkpoint: ' + _describe(incompatible) +
            '. Resume with the runtime that wrote the checkpoint, or start a new run directory.')
    hardware_diffs = [
        difference for difference in differences
        if _is_hardware_tolerant(
            difference[0],
            elastic_topology=elastic_topology,
            cross_device_type=cross_device_type,
        )
    ]
    messages = []
    if hardware_diffs:
        card = saved.get('cuda') if isinstance(saved.get('cuda'), dict) else {}
        is_only_uuid_visible = all(d[0] in _CARD_IDENTITY_KEYS for d in hardware_diffs)
        if is_only_uuid_visible and card.get('name'):
            messages.append(_device_identity_warning(saved, hardware_diffs))
        else:
            messages.append(
                f'Resuming on differing hardware/topology: {_describe(hardware_diffs)}. '
                'The versions and numerical settings match and the checkpoint restores as saved, '
                'but different hardware can select different kernels, so the continuation is '
                'not guaranteed to match an uninterrupted run bit for bit.'
            )
    if dep_diffs:
        messages.append(
            f'Resuming with changed external dependency version ({_describe(dep_diffs)}); '
            'continuing as requested via --allow-dependency-change. '
            'The continuation is not guaranteed to match an uninterrupted run.'
        )
    if upgraded:
        messages.append('Resuming ParticleGAN 0.5.0 state with the audited 0.6.0 explicit-sigma '
                        'implementation; saved centers, sigma and read settings restore unchanged.')
    for message in messages:
        if warn is None:
            warnings.warn(message, HyperGANHardwareWarning, stacklevel=2)
        else:
            warn(message)
    return messages



def _particlegan_060_upgrade(saved, current):
    return (isinstance(saved, dict) and isinstance(current, dict)
            and all(saved.get(key) == old and current.get(key) == new
                    for key, (old, new) in PARTICLEGAN_060_MIGRATION.items()))


def validate_implementation(saved, current, *, allow_dependency_change=False, warn=None):
    for value in (saved, current):
        if not isinstance(value, dict) or any(
                not isinstance(key, str) or not isinstance(digest, str)
                for key, digest in value.items()):
            raise ValueError('Invalid resume implementation metadata')
    def external(value):
        return {key: digest for key, digest in value.items()
                if key != 'hypergan' and not key.startswith('hypergan.')}
    left, right = external(saved), external(current)
    if _particlegan_060_upgrade(left, right):
        left.update({key: new for key, (_, new) in PARTICLEGAN_060_MIGRATION.items()})
    if _same(left, right):
        return []
    if not allow_dependency_change:
        raise ValueError('Resume implementation differs from checkpoint: external component or dependency changed')
    changed = sorted(key for key in (set(left) | set(right)) if left.get(key) != right.get(key))
    message = (
        f"Resuming with changed external component/dependency implementation ({', '.join(changed)}); "
        'continuing as requested via --allow-dependency-change. '
        'The continuation is not guaranteed to match an uninterrupted run.'
    )
    if warn is None:
        warnings.warn(message, HyperGANHardwareWarning, stacklevel=2)
    else:
        warn(message)
    return [message]
