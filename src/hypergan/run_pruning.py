"""Prune superseded checkpoints and optional metric caches without thinning history."""

import os
import re
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .checkpoint_compatibility import validate_checkpoint_compatibility
from .checkpoints import (
    CHECKPOINT_DIR_NAMES,
    _prune_run_checkpoints,
    _read_bounded_json,
    _read_training_metadata,
    resolve_resume_checkpoint_dir,
)
from .distributed_commit import KIND as DISTRIBUTED_KIND
from .distributed_commit import MAX_RANK_BYTES, MAX_RANKS, _read_regular
from .inspection import _maintenance_lock, check_run_active, format_bytes
from .registry import _parse_utc, check_destructive_run_dir
from .run_state import run_lock, validate_event_boundary


@dataclass(frozen=True)
class _Run:
    path: Path
    run_id: str
    status: str
    steps: int
    updated: float


def _object(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Expected a regular file at {path}')
    data = _read_bounded_json(path)
    if not isinstance(data, dict):
        raise TypeError(f'Invalid metadata at {path}')
    return data


def _updated(path, manifest):
    # A previous gc can rewrite the manifest long after training finished.
    summary = path / 'summary.json'
    if summary.is_file() and not summary.is_symlink():
        info = _object(summary)
        if info.get('run_id') not in (None, manifest['run_id']):
            raise ValueError('Summary belongs to another run')
        value = info.get('updated_at')
    else:
        value = None
    for stamp in (manifest.get('finished_at'), value, manifest.get('updated_at')):
        dt = _parse_utc(stamp)
        if dt is not None:
            return dt.timestamp()
    for name in ('checkpoints/latest.json', 'distributed-checkpoints/latest.json', 'events.jsonl', 'manifest.json'):
        file = path / name
        if not file.parent.is_symlink() and not file.is_symlink() and file.is_file():
            return file.stat().st_mtime
    raise ValueError('Run metadata disappeared during discovery')


def _read_run(path):
    manifest = _object(path / 'manifest.json')
    run_id, steps = manifest.get('run_id'), manifest.get('steps')
    if (not isinstance(run_id, str) or not run_id.strip() or type(steps) is not int or steps < 0
            or not isinstance(manifest.get('attempt_id'), str) or not isinstance(manifest.get('config'), dict)):
        raise ValueError('Missing run identity or training progress')
    return _Run(path, run_id, manifest.get('status'), steps, _updated(path, manifest)), manifest


def _discover(roots, keep, min_steps):
    """Validate ALL roots and explicit pins before touching any project."""
    if type(min_steps) is not int or min_steps < 1:
        raise ValueError('min_steps must be a positive integer')
    if not roots:
        raise ValueError('Specify at least one runs root')
    pins = {Path(p).expanduser().resolve(strict=True) for p in keep}
    results, candidates = [], []
    selected = [Path(p).expanduser() for p in roots]
    if any(p.is_symlink() for p in selected):
        raise ValueError('Specify the real runs root instead of a symlink')
    for root in dict.fromkeys(p.resolve(strict=True) for p in selected):
        if not root.is_dir() or root == root.parent or root == Path.home().resolve() or (root / 'manifest.json').exists():
            raise ValueError(f'Expected a directory of runs, got {root}')
        runs = []
        for path in sorted(root.iterdir()):
            if (path.name.startswith('.') or path.is_symlink() or not path.is_dir()
                    or not (path / 'manifest.json').is_file()):
                continue
            try:
                run, _ = _read_run(path)
            except (ValueError, OSError, TypeError, OverflowError) as exc:
                results.append({'run_dir': str(path), 'action': 'skipped', 'reason': str(exc)})
                continue
            runs.append(run)
        eligible = [r for r in runs if r.status in ('complete', 'completed', 'stopped')
                    and r.steps >= min_steps and not (r.path / 'mirror.json').exists()]
        newest = max(eligible, key=lambda r: (r.updated, r.steps), default=None)
        longest = max(eligible, key=lambda r: (r.steps, r.updated), default=None)
        for run in runs:
            reason = None
            if run.path in pins:
                pins.remove(run.path)
                reason = 'explicitly kept'
            elif not eligible:
                reason = f'no finished run reached {min_steps} steps'
            elif run == newest:
                reason = 'newest qualifying run'
            elif run == longest:
                reason = 'most training steps'
            if reason:
                results.append({'run_dir': str(run.path), 'action': 'protected', 'steps': run.steps, 'reason': reason})
            else:
                candidates.append(run)
    if pins:
        raise ValueError(f'--keep must name a run directly inside a selected root: {min(pins)}')
    return results, candidates


def _verify_file(path, digest, size):
    if type(size) is not int or size < 1:
        raise ValueError(f'Invalid recovery payload size for {path.name}')
    actual, _ = _read_regular(path, expected_bytes=size, maximum=size)
    if actual != digest:
        raise ValueError(f'Recovery payload checksum mismatch for {path.name}')


def _verify_tip(run, manifest, tip, pointer):
    """Verify the published recovery point without importing Torch or loading a pickle."""
    info = _object(tip / 'manifest.json')
    step = info['step']
    if (pointer.get('kind', info['kind']) != info['kind']
            or pointer['step'] != step or manifest.get('last_durable_step', step) != step
            or (manifest.get('checkpoint_path') and Path(manifest['checkpoint_path']).name != tip.name)):
        raise ValueError('Checkpoint pointer disagrees with the run')
    if type(info.get('next_sample_sequence')) is not int or info['next_sample_sequence'] < 1:
        raise ValueError('Invalid checkpoint sample sequence')
    if info['kind'] == 'hypergan-training-checkpoint':
        info = _read_training_metadata(run.path, tip)
        state = tip / 'state.pt'
        _verify_file(state, info.get('state_sha256'), state.lstat().st_size)
        fed = tip / 'federated_state.json'
        if fed.exists() or (tip / 'federated_outer.pt').exists():
            metadata = _object(fed)
            if metadata.get('master_step', step) != step:
                raise ValueError('Federated checkpoint step mismatch')
            if metadata.get('has_outer_state') and not (tip / 'federated_outer.pt').stat().st_size:
                raise ValueError('Empty federated outer state')
        return
    validate_event_boundary(run.path, info)
    identity = info['identity']
    validate_checkpoint_compatibility(identity)
    world = identity['topology']['world_size']
    ranks = info.get('ranks')
    if (type(world) is not int or not 1 <= world <= MAX_RANKS
            or not isinstance(ranks, list) or len(ranks) != world
            or not re.fullmatch('[a-f0-9]{64}', info['replicated_sha256'])):
        raise ValueError('Incomplete distributed checkpoint inventory')
    shared = info['schema_version'] == 2 and not info.get('diverged_ranks')
    if shared:
        if info.get('state_file') != 'state.pt' or info['state_bytes'] > MAX_RANK_BYTES:
            raise ValueError('Invalid distributed checkpoint state file')
        _verify_file(tip / 'state.pt', info.get('state_sha256'), info['state_bytes'])
    for i, rank in enumerate(ranks):
        name = f'rank-{i:05d}.pt'
        allowed = (f'ranks/{name}',) if shared else (name, f'ranks/{name}')
        if (not isinstance(rank, dict) or set(rank) != {'rank', 'file', 'sha256', 'bytes'}
                or type(rank['rank']) is not int or rank['rank'] != i
                or rank.get('file') not in allowed or rank['bytes'] > MAX_RANK_BYTES):
            raise ValueError('Invalid distributed checkpoint rank inventory')
        _verify_file(tip / rank['file'], rank.get('sha256'), rank['bytes'])


def _checkpoint_files(path, run):
    """Refuse to recursively remove an unknown directory or any user-added file."""
    info = _object(path / 'manifest.json')
    step, attempt = info.get('step'), info.get('attempt_id')
    if (info.get('run_id') != run.run_id or type(step) is not int or step < 0 or not isinstance(attempt, str)
            or type(info.get('schema_version')) is not int or info['schema_version'] not in (1, 2)
            or info.get('kind') not in ('hypergan-training-checkpoint', DISTRIBUTED_KIND)
            or not re.fullmatch(rf'{re.escape(attempt)}-step-{step:08d}-[0-9a-f]{{12}}', path.name)):
        raise ValueError(f'Unrecognized checkpoint: {path.name}')
    size = 0
    items = list(path.iterdir())
    while items:
        item = items.pop()
        rel = item.relative_to(path).as_posix()
        if item.is_symlink() or os.path.ismount(item):
            raise ValueError(f'Link or mount in checkpoint: {item}')
        if rel == 'ranks' and item.is_dir():
            items.extend(item.iterdir())
            continue
        if not item.is_file() or not re.fullmatch(
            r'manifest\.json|state\.pt|federated_(state\.json|outer\.pt)|(?:ranks/)?rank-[0-9]{5}\.pt', rel
        ):
            raise ValueError(f'Unexpected file in checkpoint: {item}')
        metadata = item.stat()
        if metadata.st_nlink != 1:
            raise ValueError(f'Shared file in checkpoint: {item}')
        size += metadata.st_size
    return size


def _checkpoints(run, manifest):
    roots = [run.path / name for name in CHECKPOINT_DIR_NAMES]
    if any(p.is_symlink() or os.path.ismount(p) for p in roots):
        raise ValueError('Linked or mounted checkpoint root')
    roots = [p for p in roots if p.is_dir()]
    if not roots:
        return None, {}
    if len(roots) > 1:
        raise ValueError('Mixed checkpoint layouts need individual review')
    generations = [p for p in roots[0].iterdir() if not p.name.startswith('.') and p.is_dir()]
    if len(generations) < 2:
        return None, {}
    if any(p.is_symlink() or os.path.ismount(p) for p in generations):
        raise ValueError('Linked or mounted checkpoint generation')
    tip, pointer = resolve_resume_checkpoint_dir(run.path, run_manifest=manifest)
    sizes = {p: _checkpoint_files(p, run) for p in generations}
    _verify_tip(run, manifest, tip, pointer)
    del sizes[tip]
    return tip.name, sizes


def _check_idle(run):
    if run.status not in ('complete', 'completed', 'stopped', 'failed', 'interrupted', 'cancelled', 'canceled'):
        raise ValueError(f'Run status is {run.status!r}')
    if (run.path / 'mirror.json').exists():
        raise ValueError('Mirrored run')
    for name in ('.run.lock', '.prune.lock', 'mirror.json', 'events.jsonl'):
        path = run.path / name
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError('Linked or irregular lock or run metadata')
    if check_run_active(run.path)[0]:
        raise ValueError('Active run')


def _check_evaluations(run, manifest):
    schedule = manifest.get('evaluation_schedule') or {}
    if not isinstance(schedule, dict) or any(isinstance(x, dict) and x.get('status') == 'running' for x in schedule.values()):
        raise ValueError('Active or invalid evaluation schedule')
    for receipt in (run.path / 'metrics' / 'evaluations').glob('*/receipt.json'):
        if _object(receipt).get('status') == 'running':
            raise ValueError('Active evaluation')


def _view_files(run, apply, stack):
    """Authorize only the two reproducible files of the default metric projector."""
    from .event_views import MapSpec, verify_builtin_projection

    view = run.path / 'views' / MapSpec().revision
    if any(p.is_symlink() or os.path.ismount(p) for p in (view.parent, view)):
        raise ValueError('Linked or mounted view directory')
    if not view.is_dir():
        return {}
    log, metadata = view / 'contributions.jsonl', view / 'projection.json'
    lock = view / '.run.lock'
    for item in view.iterdir():
        if (item not in (log, metadata, lock) or item.is_symlink()
                or not item.is_file() or item.stat().st_nlink != 1):
            raise ValueError(f'Unexpected or shared file in metric view: {item}')
    if not log.exists() and not metadata.exists():
        return {}
    if not log.is_file() or not metadata.is_file() or not (run.path / 'events.jsonl').is_file():
        raise ValueError('Incomplete metric view or missing event history')
    if (run.path / 'metrics').is_symlink() or check_run_active(view)[0]:
        raise ValueError('Linked metric catalog or active projector')
    if apply:
        stack.enter_context(run_lock(view))
    verify_builtin_projection(run.path, run.run_id)
    return {log: log.stat().st_size, metadata: metadata.stat().st_size}


def _clean(run, apply, views):
    path = run.path
    if path.resolve() != path or check_destructive_run_dir(path) != path:
        raise ValueError('Run path changed')
    current, manifest = _read_run(path)
    if current != run:
        raise ValueError('Run changed during discovery')
    _check_idle(run)
    row = {'run_dir': str(path), 'steps': run.steps, 'action': 'unchanged',
           'checkpoint_bytes': 0, 'checkpoints': [], 'view_bytes': 0}
    with ExitStack() as stack:
        if apply:
            stack.enter_context(_maintenance_lock(path, 'prune run'))
        if apply and (path.resolve() != path or _read_run(path) != (run, manifest)):
            raise ValueError('Run changed while acquiring the lock')
        _check_evaluations(run, manifest)
        tip, sizes = _checkpoints(run, manifest)
        view = _view_files(run, apply, stack) if views else {}
        if not sizes and not view:
            return row
        if tip:
            row['retained_checkpoint'] = tip
        if apply and sizes:
            result = _prune_run_checkpoints(
                path, policy={'latest_only': True}, manifest=manifest, expected_deletions=set(sizes)
            )
            removed = {item['name'] for item in result['deleted']}
            sizes = {p: n for p, n in sizes.items() if p.name in removed}
            if result['failed']:
                row.update(action='failed', reason=' | '.join(item['error'] for item in result['failed']))
        if row['action'] != 'failed':
            for file, size in view.items():
                try:
                    if apply:
                        file.unlink()
                    row['view_bytes'] += size
                except OSError as exc:
                    row.update(action='failed', reason=str(exc))
                    break
        if row['action'] != 'failed':
            row['action'] = 'pruned' if apply else 'would prune'
        row.update(checkpoint_bytes=sum(sizes.values()), checkpoints=sorted(p.name for p in sizes))
    return row


def prune_runs(roots, *, min_steps=1, keep=(), apply=False, views=False):
    """Plan by default. Only direct, identified children of the supplied roots are eligible."""
    if type(apply) is not bool or type(views) is not bool:
        raise ValueError('apply and views must be booleans')
    rows, candidates = _discover(roots, keep, min_steps)
    for run in candidates:
        try:
            rows.append(_clean(run, apply, views))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, OverflowError) as exc:
            rows.append({'run_dir': str(run.path), 'action': 'skipped', 'reason': str(exc)})
    return {
        'dry_run': not apply,
        'checkpoint_count': sum(len(row.get('checkpoints', ())) for row in rows),
        'checkpoint_bytes': sum(row.get('checkpoint_bytes', 0) for row in rows),
        'view_bytes': sum(row.get('view_bytes', 0) for row in rows),
        'failed_count': sum(row['action'] == 'failed' for row in rows),
        'runs': sorted(rows, key=lambda r: r['run_dir']),
    }


def format_prune_report(report):
    lines = []
    for row in report['runs']:
        if row['action'] == 'unchanged':
            continue
        detail = row.get('reason')
        if not detail:
            detail = f"{len(row['checkpoints'])} checkpoints ({format_bytes(row['checkpoint_bytes'])})"
            if row['view_bytes']:
                detail += f", metrics cache ({format_bytes(row['view_bytes'])})"
        lines.append(f"{row['action'].capitalize()} {row['run_dir']} ({detail})")
    action = 'Would remove' if report['dry_run'] else 'Removed'
    total = report['checkpoint_bytes'] + report['view_bytes']
    lines.append(f"{action} {report['checkpoint_count']} checkpoints and "
                 f"{format_bytes(report['view_bytes'])} of metric caches ({format_bytes(total)} total).")
    if report['dry_run']:
        lines.append('Preview only. Pass --apply to delete the listed files.')
    return '\n'.join(lines)
