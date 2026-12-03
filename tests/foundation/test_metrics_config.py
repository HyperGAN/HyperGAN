"""Observation configuration and catalogs stay finite, immutable and torch-free."""
from copy import deepcopy
import json
import subprocess
import sys

import pytest

from hypergan.config import config_values, fingerprint, observation_fingerprint, resolve_config
from hypergan.metrics import metric_catalog, objective_id, publish_catalog, read_catalog, select_metrics


def test_preview_diversity_is_default_but_uses_preview_cadence_and_can_be_disabled():
    from hypergan.metrics import select_preview_metrics, preview_metrics_enabled
    config = resolve_config({'metrics': {'every_steps': 100}})
    catalog = metric_catalog(config)
    assert preview_metrics_enabled(config)
    assert catalog['metrics']['diversity/ratio']['scope'] == 'preview'
    assert catalog['metrics']['diversity/ratio']['direction'] == 'none'
    # Training events must not manufacture missing values between previews.
    values, statuses, _ = select_metrics(config, catalog, {}, 100, .1)
    assert not any(name.startswith('diversity/') for name in values.keys() | statuses.keys())
    record = {'step': 7, 'diversity': {
        'metrics': {'generated_rms': 0., 'reference_rms': 2., 'ratio': 0.},
        'unavailable': {'pooled4_ratio': 'Pooling requires NCHW images'}}}
    values, statuses = select_preview_metrics(catalog, record)
    assert values['diversity/ratio'] == 0.
    assert statuses['diversity/pooled4_ratio']['status'] == 'unavailable'
    none = resolve_config({'metrics': {'preset': 'none'}})
    assert not preview_metrics_enabled(none)
    assert select_preview_metrics(metric_catalog(none), record) == ({}, {})
    only = resolve_config({'metrics': {'preset': 'none',
        'overrides': {'diversity/ratio': {'enabled': True}}}})
    assert preview_metrics_enabled(only)
    assert select_preview_metrics(metric_catalog(only), record) == ({'diversity/ratio': 0.}, {})
    record['diversity']['metrics']['ratio'] = float('nan')
    with pytest.raises(ValueError, match='finite preview'):
        select_preview_metrics(catalog, record)


def test_default_none_and_individual_removal_do_not_change_numerical_identity(tmp_path):
    default = resolve_config({})
    none = resolve_config({'metrics': {'preset': 'none'}})
    removed = resolve_config({'metrics': {'disable': ['loss/total', 'loss/d_total'], 'every_steps': 3}})
    assert fingerprint(default) == fingerprint(none) == fingerprint(removed)
    assert observation_fingerprint(default) != observation_fingerprint(none)
    assert none['qualification'] == default['qualification']
    assert metric_catalog(none)['metrics'] == {}
    assert 'loss/total' not in metric_catalog(removed)['metrics']
    assert 'loss/d_total' not in metric_catalog(removed)['metrics']
    catalog = metric_catalog(default)
    for name in catalog['metrics']:
        config = resolve_config({'metrics': {'disable': [name]}})
        assert name not in metric_catalog(config)['metrics']
    revision = publish_catalog(tmp_path, default)
    before = (tmp_path / 'metrics' / f'catalog-{revision}.json').read_bytes()
    assert publish_catalog(tmp_path, default) == revision
    assert read_catalog(tmp_path, revision) == catalog
    assert (tmp_path / 'metrics' / f'catalog-{revision}.json').read_bytes() == before
    subprocess.run([sys.executable, '-I', '-c',
        'import sys; from hypergan.config import resolve_config; from hypergan.metrics import read_catalog; '
        'resolve_config({}); read_catalog(sys.argv[1],sys.argv[2]); assert "torch" not in sys.modules',
        str(tmp_path), revision], check=True)


@pytest.mark.parametrize('spec', [
    {'preset': 'fid'}, {'every_steps': 0}, {'every_steps': True}, {'every_steps': 1.5},
    {'disable': ['unknown']}, {'disable': ['loss/total', 'loss/total']}, {'disable': 'loss/total'},
    {'overrides': {'typo': {'enabled': False}}}, {'overrides': {'loss/total': {'enabled': 1}}},
    {'overrides': {'loss/total': {'label': 'custom'}}}, {'custom': {'fid': {'factory': 'm:FID'}}},
    {'custom': []}, {'disable': ['loss/total'], 'overrides': {'loss/total': {'enabled': True}}},
    {'unknown': 1},
])
def test_unsupported_or_ambiguous_metrics_fail_structurally(spec):
    with pytest.raises(ValueError):
        resolve_config({'metrics': spec})


def test_none_can_explicitly_select_one_and_total_is_independent_of_published_sources():
    config = resolve_config({'metrics': {'preset': 'none', 'every_steps': 1, 'overrides': {'loss/total': {'enabled': True}}}})
    values, statuses, mode = select_metrics(config, metric_catalog(config), {'d_loss': 2., 'g_loss': 3.}, 1, .1)
    assert values == {'loss/total': 5.} and not statuses and mode == 'sampled'
    config = resolve_config({'metrics': {'every_steps': 2}})
    assert select_metrics(config, metric_catalog(config), {}, 1, .1) == ({}, {}, 'cadence')


def test_zero_coefficients_and_lazy_schedule_do_not_fabricate_raw_values():
    config = resolve_config({'gradient_penalty': {'lazy_k': 2, 'coeff': 0}, 'adversarial': {'weight': 0}, 'metrics': {'every_steps': 1}})
    row = {'d_adversarial_weighted': 0., 'g_adversarial_weighted': 0., 'd_adversarial': 3., 'g_adversarial': 4., 'gradient_penalty': 0.}
    catalog = metric_catalog(config)
    values, statuses, _ = select_metrics(config, catalog, row, 1, .1)
    assert values['loss/d_adversarial'] == 0
    assert values['loss/d_adversarial_raw'] == 3
    assert statuses['loss/gradient_penalty']['applied'] is False
    _, statuses, _ = select_metrics(config, catalog, row, 2, .1)
    assert statuses['loss/gradient_penalty']['applied'] is True
    assert statuses['loss/gradient_penalty']['effective_coefficient'] == 0
    assert statuses['loss/prior_regularizer']['status'] == 'unavailable'
    assert catalog['metrics']['loss/gradient_penalty']['raw_available'] is False
    with pytest.raises(ValueError, match='Nonfinite'):
        select_metrics(config, catalog, {'d_adversarial': float('nan')}, 2, .1)


def test_catalog_content_and_definition_integrity(tmp_path):
    config = resolve_config({})
    revision = publish_catalog(tmp_path, config)
    changed = resolve_config({'adversarial': {'weight': 2}})
    assert metric_catalog(config)['metrics']['loss/g_total']['definition_hash'] != metric_catalog(changed)['metrics']['loss/g_total']['definition_hash']
    with pytest.raises(ValueError, match='revision'):
        read_catalog(tmp_path, '../manifest')
    path = tmp_path / 'metrics' / f'catalog-{revision}.json'
    value = json.loads(path.read_text())
    value['metrics']['loss/total']['label'] = 'corrupted'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='revision'):
        publish_catalog(tmp_path, config)


def test_objective_names_survive_order_and_repeated_terms_require_ids():
    first = {'factory': 'mse', 'inputs': {'input': 'generated', 'target': 'batch.real'}}
    second = {'factory': 'l1', 'inputs': {'input': 'generated', 'target': 'batch.real'}}
    config = resolve_config({'objectives': [first, second]})
    names = [objective_id(term) for term in config['objectives']]
    reversed_config = resolve_config({'objectives': [second, first]})
    assert names == list(reversed([objective_id(term) for term in reversed_config['objectives']]))
    with pytest.raises(ValueError, match='unique'):
        resolve_config({'objectives': [first, first]})
    first['id'] = 'reconstruction'
    second['id'] = 'reconstruction_l1'
    config = resolve_config({'objectives': [first, second]})
    assert 'loss/objectives/reconstruction' in metric_catalog(config)['metrics']
    assert config_values(config)['objectives'][0]['id'] == 'reconstruction'


def evaluation_metric(**changes):
    spec = {'factory': 'uninstalled.metrics:Color', 'mode': 'snapshot',
            'inputs': {'generated': 'evaluation.generated', 'reference': 'evaluation.reference'},
            'evaluation': {'data': {'factory': 'gaussian_grid', 'args': {}}, 'sample_count': 8,
                           'batch_size': 4, 'seed': 5, 'device': 'cuda:1'}}
    spec['evaluation'].update(changes.pop('evaluation', {}))
    spec.update(changes)
    return spec


def test_manual_only_snapshot_metrics_warn_that_nothing_is_scheduled():
    config = resolve_config({'metrics': {'custom': {
        'fid_smoke': evaluation_metric(trigger='manual'),
        'fid50k_train': evaluation_metric(trigger='manual')}}})
    notice = [w for w in config['warnings'] if 'No automatic evaluation is scheduled' in w]
    assert len(notice) == 1 and 'fid50k_train, fid_smoke' in notice[0]
    assert 'hypergan evaluate' in notice[0] and '10000' in notice[0]
    # One scheduled metric means the run does publish evaluations; no notice.
    mixed = resolve_config({'metrics': {'custom': {
        'fid_smoke': evaluation_metric(trigger='manual'), 'fid50k_train': evaluation_metric()}}})
    assert not [w for w in mixed['warnings'] if 'No automatic evaluation' in w]
    # Disabling the only scheduled metric restores the notice.
    disabled = resolve_config({'metrics': {'disable': ['fid50k_train'], 'custom': {
        'fid_smoke': evaluation_metric(trigger='manual'), 'fid50k_train': evaluation_metric()}}})
    assert [w for w in disabled['warnings'] if 'No automatic evaluation' in w]
    assert not [w for w in resolve_config({})['warnings'] if 'No automatic evaluation' in w]


@pytest.mark.parametrize('training, evaluation, contends', [
    ('cuda', 'cuda', True), ('cuda:0', 'cuda', True), ('cuda', 'cuda:1', True),
    ('cuda:0', 'cuda:1', False), ('cuda', 'cpu', False), ('cpu', 'cuda:1', False),
    ('cpu', 'cpu', False)])
def test_interval_evaluation_warns_about_a_shared_training_device(training, evaluation, contends):
    # Default auto mode and explicit pause mode pause training on a shared GPU,
    # so there is no GPU contention warning.
    auto_cfg = resolve_config({'training': {'device': training},
                               'metrics': {'custom': {'fid': evaluation_metric(evaluation={'device': evaluation})}}})
    assert not [w for w in auto_cfg['warnings'] if 'contention' in w]
    pause_cfg = resolve_config({'training': {'device': training}, 'metrics': {'custom': {
        'fid': evaluation_metric(execution_mode='pause', evaluation={'device': evaluation})}}})
    assert not [w for w in pause_cfg['warnings'] if 'contention' in w]

    # Explicit parallel mode shares the GPU with training when devices collide.
    parallel_cfg = resolve_config({'training': {'device': training}, 'metrics': {'custom': {
        'fid': evaluation_metric(execution_mode='parallel', evaluation={'device': evaluation})}}})
    notice = [w for w in parallel_cfg['warnings'] if 'contention' in w]
    assert bool(notice) is contends
    if contends:
        assert 'fid' in notice[0] and training in notice[0]
    manual = resolve_config({'training': {'device': training}, 'metrics': {'custom': {
        'fid': evaluation_metric(trigger='manual', evaluation={'device': evaluation})}}})
    assert not [w for w in manual['warnings'] if 'contention' in w]


def test_throughput_window_averages_recent_updates_without_dividing_by_zero():
    from hypergan.metrics import THROUGHPUT_WINDOW, Throughput
    throughput = Throughput()
    # A clock too coarse to separate two boundaries has no rate to report.
    assert throughput.observe(0.) is None
    assert throughput.observe(.5) == 4.
    fresh = Throughput()
    assert fresh.observe(.1) == 10.
    assert fresh.observe(.3) == 5.
    for _ in range(THROUGHPUT_WINDOW + 5):
        rate = fresh.observe(.2)
    # Only the trailing window survives: the slow first updates are forgotten.
    assert len(fresh.durations) == THROUGHPUT_WINDOW and rate == 5.
    assert Throughput(1).observe(.25) == 4.
    for invalid in (-1., float('nan'), float('inf'), '0.1', None):
        with pytest.raises(ValueError):
            Throughput().observe(invalid)
    with pytest.raises(ValueError):
        Throughput(0)


def test_progress_scalars_publish_throughput_time_and_samples_seen():
    import math
    config = resolve_config({'metrics': {'every_steps': 1}})
    catalog = metric_catalog(config)
    row = {'d_loss': 2., 'g_loss': 3.}
    progress = {'samples_seen': 32, 'training_seconds': 5025.5, 'steps_per_second': 12.5}
    values, statuses, mode = select_metrics(config, catalog, row, 1, .08, progress)
    assert mode == 'sampled'
    assert values['throughput/steps_per_second'] == 12.5
    assert values['timing/training_seconds'] == 5025.5
    assert values['progress/samples_seen'] == 32
    assert values['timing/step_seconds'] == .08
    assert all(math.isfinite(value) and value >= 0 for value in
               (values['throughput/steps_per_second'], values['timing/training_seconds'],
                values['progress/samples_seen'], values['timing/step_seconds']))
    # A first update with no measurable rate publishes nothing for it.
    values, statuses, _ = select_metrics(config, catalog, row, 1, 0.,
                                         {'samples_seen': 32, 'training_seconds': 0.})
    assert 'throughput/steps_per_second' not in values
    assert statuses['throughput/steps_per_second']['status'] == 'unavailable'
    assert values['timing/training_seconds'] == 0. and values['progress/samples_seen'] == 32
    definitions = catalog['metrics']
    assert definitions['throughput/steps_per_second']['unit'] == 'steps/second'
    assert 'attempt-local' in definitions['throughput/steps_per_second']['description']
    assert 'between attempts is not counted' in definitions['timing/training_seconds']['description']
    assert 'training.batch_size' in definitions['progress/samples_seen']['description']
    assert all(definitions[name]['scope'] == 'complete_update' for name in
               ('throughput/steps_per_second', 'timing/training_seconds', 'progress/samples_seen'))
    with pytest.raises(ValueError, match='progress scalars'):
        select_metrics(config, catalog, row, 1, .1, {1: 2})
