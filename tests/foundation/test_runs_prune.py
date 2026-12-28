"""History-preserving cleanup needs no trainer, model deserialization or GPUs."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from hypergan import checkpoints, cli, run_pruning
from hypergan.checkpoint_compatibility import CURRENT_VERSION
from hypergan.event_views import Projector
from hypergan.metrics import digest
from hypergan.run_pruning import prune_runs
from hypergan.run_state import run_lock


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def update(path, **fields):
    write(path, {**json.loads(path.read_bytes()), **fields})


def run(path, steps=100, day=1, *, status='complete', distributed=False):
    attempt = '0001-abc'
    kind = 'hypergan-distributed-training-checkpoint' if distributed else 'hypergan-training-checkpoint'
    for nonce, step in enumerate((0, steps, steps)):
        directory = path / 'checkpoints' / f'{attempt}-step-{step:08d}-{nonce:012x}'
        directory.mkdir(parents=True)
        state = f'{path.name}/{step}/{nonce}'.encode()
        (directory / 'state.pt').write_bytes(state)
        info = {'schema_version': 1, 'run_id': path.name, 'attempt_id': attempt, 'kind': kind,
                'next_sample_sequence': 1, 'config': {}, 'config_sha256': '0' * 64, 'runtime': {},
                'data_contract': {}, 'implementation': {}, 'hypergan_checkpoint_version': CURRENT_VERSION,
                'step': step, 'state_sha256': hashlib.sha256(state).hexdigest()}
        if distributed:
            info.update(schema_version=2, state_file='state.pt', state_bytes=len(state), ranks=[],
                        identity={'topology': {'world_size': 2}, 'hypergan_checkpoint_version': CURRENT_VERSION},
                        replicated_sha256='0' * 64)
            (directory / 'ranks').mkdir()
            for rank in (0, 1):
                data = f'payload-{rank}'.encode()
                name = f'ranks/rank-{rank:05d}.pt'
                (directory / name).write_bytes(data)
                info['ranks'].append({'file': name, 'rank': rank, 'bytes': len(data),
                                      'sha256': hashlib.sha256(data).hexdigest()})
        write(directory / 'manifest.json', info)
    write(directory.parent / 'latest.json', {'schema_version': 1, 'checkpoint': directory.name, 'step': steps})
    write(path / 'manifest.json', {'schema_version': 1, 'run_id': path.name, 'attempt_id': attempt,
                                  'steps': steps, 'total_steps': 999999, 'status': status,
                                  'last_durable_step': steps, 'checkpoint_path': str(directory), 'config': {}})
    write(path / 'summary.json', {'run_id': path.name, 'step': steps, 'updated_at': f'2026-12-{day:02d}T12:00:00Z'})
    write(path / 'metrics/evaluations/val/receipt.json', {'status': 'complete', 'source_step': 0})
    write(path / 'attempts' / attempt / 'manifest.json', {'config': {'name': path.name}})
    (path / 'model.pt').write_bytes(b'keep the final model')
    (path / 'events.jsonl').write_bytes(b'{"event":"train"}\n' * 5000)
    return directory


def files(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def decisions(report):
    return {Path(row['run_dir']).name: row['action'] for row in report['runs']}


def test_preview_and_apply_keep_history_and_protect_each_project(tmp_path, capsys):
    a, b = tmp_path / 'a', tmp_path / 'b'
    old = run(a / 'old', 50)
    run(a / 'longest', 500, day=2)
    run(a / 'latest-large', 250, day=3)
    smoke = run(a / 'smoke', 1, day=4)
    run(a / 'favorite', 70, day=1)
    run(b / 'latest', 20, day=2)
    dist = run(b / 'old-dist', 10, distributed=True)
    before = files(tmp_path)
    command = ['runs', 'prune', str(a), str(b), str(a), '--min-steps', '10', '--keep', str(a / 'favorite'), '--json']
    assert cli.main(command) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan['dry_run'] and plan['checkpoint_count'] == 6
    assert decisions(plan) == {'old': 'would prune', 'longest': 'protected', 'latest-large': 'protected',
                               'favorite': 'protected', 'smoke': 'would prune', 'latest': 'protected',
                               'old-dist': 'would prune'}
    assert files(tmp_path) == before
    assert cli.main([*command, '--apply']) == 0
    report = json.loads(capsys.readouterr().out)
    assert not report['dry_run']
    assert report['checkpoint_bytes'] == plan['checkpoint_bytes'] > 0
    assert report['checkpoint_count'] == 6
    after = files(tmp_path)
    removed = set(before) - set(after)
    assert sum(len(before[p]) for p in removed) == report['checkpoint_bytes']
    assert all('checkpoints' in p.parts and p.name != 'latest.json' for p in removed)
    assert all(after[p] == data for p, data in before.items() if p not in removed)
    for tip in [old, dist, smoke]:
        assert [p for p in tip.parent.iterdir() if p.is_dir()] == [tip]
    assert prune_runs([a, b], keep=[a / 'favorite'], min_steps=10, apply=True)['checkpoint_count'] == 0


def test_validate_all_roots_and_pins_first(tmp_path):
    root = tmp_path / 'runs'
    run(root / 'newest', 200, day=2)
    run(root / 'old')
    run(tmp_path / 'other')
    before = files(tmp_path)
    for roots, pins in (([root, tmp_path / 'missing'], []), ([root], [tmp_path / 'other']),
                        ([root], [root / 'typo']), ([root / 'old'], [])):
        with pytest.raises((ValueError, OSError)):
            prune_runs(roots, keep=pins, apply=True)
    assert prune_runs([root], min_steps=201, apply=True)['checkpoint_count'] == 0
    assert files(tmp_path) == before


@pytest.mark.parametrize('problem', ['pointer', 'digest', 'missing', 'wrong_step', 'foreign', 'note', 'rank',
                                     'incomplete_ranks', 'incompatible', 'summary',
                                     'mirror', 'schedule', 'receipt', 'running', 'lock', 'event_boundary'])
def test_uncertain_runs_do_not_lose_recovery_points(tmp_path, problem):
    run(tmp_path / 'best', 500, day=2)
    path = tmp_path / 'old'
    tip = run(path, distributed=problem in ('rank', 'incomplete_ranks'))
    previous = min(p for p in tip.parent.iterdir() if p.is_dir())
    if problem == 'pointer':
        (tip.parent / 'latest.json').unlink()
    elif problem == 'digest':
        (tip / 'state.pt').write_bytes(b'changed')
    elif problem == 'missing':
        (tip / 'state.pt').unlink()
    elif problem == 'wrong_step':
        update(tip.parent / 'latest.json', step=0)
    elif problem == 'foreign':
        update(previous / 'manifest.json', run_id='elsewhere')
    elif problem == 'note':
        (previous / 'notes.txt').write_text('mine')
    elif problem == 'rank':
        (tip / 'ranks/rank-00001.pt').unlink()
    elif problem == 'incomplete_ranks':
        update(tip / 'manifest.json', ranks=json.loads((tip / 'manifest.json').read_bytes())['ranks'][:1])
    elif problem == 'incompatible':
        update(tip / 'manifest.json', hypergan_checkpoint_version=CURRENT_VERSION + 1)
    elif problem == 'summary':
        update(path / 'summary.json', run_id='unrelated')
    elif problem == 'mirror':
        write(path / 'mirror.json', {})
    elif problem == 'schedule':
        update(path / 'manifest.json', evaluation_schedule={'fid': {'status': 'running'}})
    elif problem == 'receipt':
        update(path / 'metrics/evaluations/val/receipt.json', status='running')
    elif problem == 'running':
        update(path / 'manifest.json', status='running')
    elif problem == 'event_boundary':
        update(tip / 'manifest.json', event_boundary={'offset': 1})
    before = files(tip.parent)
    if problem == 'lock':
        with run_lock(path):
            report = prune_runs([tmp_path], apply=True)
    else:
        report = prune_runs([tmp_path], apply=True)
    assert decisions(report)['old'] == 'skipped'
    assert report['checkpoint_bytes'] == 0
    assert files(tip.parent) == before


def test_lock_time_selection_must_match_verified_generations(tmp_path, monkeypatch):
    run(tmp_path / 'latest', 500, day=2)
    tip = run(tmp_path / 'old')
    original = checkpoints._prune_run_checkpoints
    previous, _, _ = sorted(p for p in tip.parent.iterdir() if p.is_dir())

    def change_pointer(*args, **kwargs):
        update(tip.parent / 'latest.json', checkpoint=previous.name, step=0)
        return original(*args, **kwargs)

    monkeypatch.setattr(run_pruning, '_prune_run_checkpoints', change_pointer)
    report = prune_runs([tmp_path], apply=True)
    assert decisions(report)['old'] == 'skipped'
    assert report['checkpoint_count'] == 0
    assert len([p for p in tip.parent.iterdir() if p.is_dir()]) == 3


def test_cli_requires_unambiguous_opt_in(tmp_path):
    run(tmp_path / 'latest', 500, day=2)
    run(tmp_path / 'old')
    before = files(tmp_path)
    for options in (['--app'], ['--dry-run', '--apply'], ['--min-steps', '0', '--apply']):
        with pytest.raises(SystemExit):
            cli.main(['runs', 'prune', str(tmp_path), *options])
    assert cli.main(['runs', '--status', 'failed', 'prune', str(tmp_path), '--apply']) == 1
    assert files(tmp_path) == before


@pytest.mark.skipif(os.name == 'nt', reason='symlink permissions')
def test_linked_targets_and_nested_runs_are_ignored(tmp_path):
    root = tmp_path / 'runs'
    run(root / 'best', 500, day=2)
    run(tmp_path / 'outside')
    (root / 'alias').symlink_to(tmp_path / 'outside', target_is_directory=True)
    tip = run(root / 'old')
    previous = min(p for p in tip.parent.iterdir() if p.is_dir())
    (previous / 'state.pt').unlink()
    (previous / 'state.pt').symlink_to(tmp_path / 'outside/model.pt')
    run(root / 'nested')
    run(root / 'nested/child')
    report = prune_runs([root], apply=True)
    assert decisions(report) == {'best': 'protected', 'old': 'skipped', 'nested': 'skipped'}
    assert (previous / 'state.pt').is_symlink()
    assert (tmp_path / 'outside/model.pt').read_bytes() == b'keep the final model'


def test_partial_delete_failure_reports_only_removed_bytes(tmp_path, monkeypatch, capsys):
    run(tmp_path / 'latest', 500, day=2)
    tip = run(tmp_path / 'old')
    stuck, other, _ = sorted(p for p in tip.parent.iterdir() if p.is_dir())
    expected = sum(f.stat().st_size for f in other.iterdir())
    remove = checkpoints.shutil.rmtree

    def fail(path, *args, **kwargs):
        if path == stuck:
            raise PermissionError('busy')
        return remove(path, *args, **kwargs)

    monkeypatch.setattr(checkpoints.shutil, 'rmtree', fail)
    assert cli.main(['runs', 'prune', str(tmp_path), '--apply', '--json']) == 1
    report = json.loads(capsys.readouterr().out)
    assert report['failed_count'] == 1 and report['checkpoint_count'] == 1
    assert report['checkpoint_bytes'] == expected
    assert stuck.exists() and tip.exists() and not other.exists()


def project(path, count=4):
    definition = {'kind': 'scalar', 'source': 'loss'}
    definition['definition_hash'] = digest(definition)
    catalog = {'schema_version': 1, 'metrics': {'loss': definition}}
    revision = digest(catalog)
    write(path / 'metrics' / f'catalog-{revision}.json', catalog)
    with (path / 'events.jsonl').open('w', encoding='utf-8') as log:
        for step in range(1, count + 1):
            event = {'schema_version': 2, 'event': 'train', 'run_id': path.name, 'attempt_id': '0001-abc',
                     'stream_id': 'training', 'stream_generation': 'gen', 'sequence': step,
                     'step': step, 'catalog': revision, 'metrics': {'loss': step / 2}}
            print(json.dumps(event), file=log)
    with Projector(path) as writer:
        assert writer.project(limit=count)['documents'] == count
    return writer.path


def test_views_are_opt_in_and_rebuild_identically(tmp_path, capsys):
    latest, old = tmp_path / 'latest', tmp_path / 'old'
    run(latest, 1000, day=2)
    run(old, 600)
    project(latest)
    cache = project(old, 600)
    custom = old / 'views' / ('a' * 64) / 'projection.json'
    write(custom, {'map': 'custom'})
    before = files(tmp_path)
    metadata = cache.with_name('projection.json')
    expected = cache.stat().st_size + metadata.stat().st_size
    cmd = ['runs', 'prune', str(tmp_path), '--views', '--json']
    assert cli.main(cmd) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview['view_bytes'] == expected and preview['dry_run']
    assert files(tmp_path) == before
    assert prune_runs([tmp_path], apply=True)['view_bytes'] == 0
    assert cache.exists()
    assert cli.main([*cmd, '--apply']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['view_bytes'] == expected and result['checkpoint_count'] == 0
    assert not cache.exists() and not metadata.exists()
    assert prune_runs([tmp_path], apply=True, views=True)['view_bytes'] == 0
    after = files(tmp_path)
    for name, data in before.items():
        if name.parts[0] == 'latest' or ('checkpoints' not in name.parts and tmp_path / name not in (cache, metadata)):
            assert after[name] == data
    with Projector(old) as writer:
        assert writer.project(limit=600)['documents'] == 600
    assert cache.read_bytes() == before[cache.relative_to(tmp_path)]


@pytest.mark.parametrize('problem', ['busy', 'changed_source', 'extra_file', 'missing_catalog', 'partial', 'missing_log'])
def test_unverified_view_skips_the_run(tmp_path, problem):
    run(tmp_path / 'latest', 1000, day=2)
    old = tmp_path / 'old'
    tip = run(old)
    cache = project(old)
    log = old / 'events.jsonl'
    if problem == 'changed_source':
        log.write_bytes(log.read_bytes().replace(b'"loss": 0.5', b'"loss": 0.9'))
    elif problem == 'extra_file':
        (cache.parent / 'notes.txt').write_text('mine')
    elif problem == 'missing_catalog':
        next((old / 'metrics').glob('catalog-*.json')).unlink()
    elif problem == 'partial':
        cache.write_bytes(cache.read_bytes()[:-1])
    elif problem == 'missing_log':
        log.unlink()
    original = cache.read_bytes()
    if problem == 'busy':
        with Projector(old):
            report = prune_runs([tmp_path], apply=True, views=True)
    else:
        report = prune_runs([tmp_path], apply=True, views=True)
    assert decisions(report)['old'] == 'skipped'
    assert report['view_bytes'] == 0 and report['checkpoint_count'] == 0
    assert cache.read_bytes() == original
    assert len([p for p in tip.parent.iterdir() if p.is_dir()]) == 3
