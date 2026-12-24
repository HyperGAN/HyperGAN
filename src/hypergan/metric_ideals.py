"""Torch-free ideal direction and equilibrium target metadata for metrics and evaluations.

Three ideal semantics are supported:
- ``higher`` (``↑``): monotonically higher values are better.
- ``lower`` (``↓``): monotonically lower values are better.
- ``target`` (``→ <value>``): values should approach a finite equilibrium target.

Neutral counters (steps, samples seen, cumulative wall clock, etc.) intentionally
resolve to ``None`` so the viewer does not display a misleading arrow.
"""
from collections.abc import Mapping
import math
import re

LN2 = math.log(2.0)

# Formulations whose non_saturating D loss blends (1 - blend) * NS + blend * RpGAN,
# shifting the D Nash equilibrium from 2*ln(2) to (2 - blend)*ln(2).
_BLENDED_NS_FORMULATIONS = frozenset({
    'unified_v11',
    'unified_v12',
    'unified_v13',
    'unified_v14',
    'unified_v15',
    'unified_v16',
    'unified_v17',
    'unified_v18',
    'unified_v19',
    'unified_v20',
    'unified_v21',
    'unified_v22',
    'axiom',
    'axiom_v6',
    'axiom_v7',
})

# Formulations whose G loss is a pure optimal-transport term (0 at equilibrium)
# rather than logistic softplus(0) = ln(2).
_ZERO_G_FORMULATIONS = frozenset({'rhbi', 't1_coupling'})

_NEUTRAL_EXACT_IDS = frozenset({
    'step',
    'steps',
    'global_step',
    'epoch',
    'epochs',
    'iteration',
    'iterations',
    'sample',
    'samples',
    'samples_seen',
    'progress/samples_seen',
    'timing/training_seconds',
    'diversity/generated_rms',
    'diversity/reference_rms',
    'diversity/pooled4_generated_rms',
    'diversity/pooled4_reference_rms',
    'federated/version',
    'federated/syncs',
    'federated/effective_steps',
    'federated/merged_worker_steps',
    'federated/active_workers',
    'federated/total_gpus',
    'federated/wire_mb_in',
    'federated/wire_mb_out',
    'federated/delta_norm',
    'federated/delta_norm_median',
})

_NEUTRAL_LEAF_TOKENS = frozenset({
    'step',
    'steps',
    'global_step',
    'epoch',
    'epochs',
    'iter',
    'iters',
    'iteration',
    'iterations',
    'samples_seen',
    'training_seconds',
    'elapsed_seconds',
    'wall_seconds',
    'total_seconds',
    'count',
    'counts',
    'total_count',
    'version',
    'syncs',
})

_LOWER_UNITS = frozenset({
    'fid',
    'fd',
    'kid',
    'lpips',
    'mse',
    'rmse',
    'mae',
    'l1',
    'l2',
    'dist',
    'distance',
    'error',
    'err',
    'loss',
    'nll',
    'bpd',
    'perplexity',
    'ppl',
    'ms',
    'seconds',
    'sec',
    'normalized_chroma',
    'normalized_luminance_gradient',
})

_HIGHER_UNITS = frozenset({
    'is',
    'inception_score',
    'psnr',
    'ssim',
    'acc',
    'accuracy',
    'f1',
    'auc',
    'auroc',
    'ap',
    'map',
    'precision',
    'recall',
    'coverage',
    'win_rate',
    'steps/second',
    'samples/second',
    'it/s',
})

_LOWER_TOKENS = frozenset({
    'fid',
    'fd',
    'kid',
    'lpips',
    'mmd',
    'emd',
    'swd',
    'kl',
    'jsd',
    'nll',
    'bpd',
    'perplexity',
    'ppl',
    'l1',
    'l2',
    'linf',
    'mse',
    'rmse',
    'mae',
    'mape',
    'smape',
    'err',
    'error',
    'errors',
    'dist',
    'distance',
    'loss',
    'losses',
    'penalty',
    'reg',
    'regularizer',
    'latency',
    'rtt',
    'stall',
    'staleness',
    'rejected',
    'quarantined',
    'dropped',
    'fail',
    'failed',
    'failure',
    'nan',
    'inf',
    'divergence',
    'ms',
})

_HIGHER_TOKENS = frozenset({
    'precision',
    'recall',
    'coverage',
    'density',
    'psnr',
    'ssim',
    'ms_ssim',
    'aesthetic',
    'accuracy',
    'acc',
    'exact',
    'hit',
    'bbox',
    'f1',
    'iou',
    'miou',
    'dice',
    'auc',
    'auroc',
    'auprc',
    'ap',
    'map',
    'ndcg',
    'mrr',
    'bleu',
    'rouge',
    'meteor',
    'cider',
    'win',
    'wins',
    'success',
    'score',
    'scores',
    'reward',
    'throughput',
    'fps',
    'sps',
    'speedup',
    'confidence',
    'conf',
})

_TOKEN_SPLIT = re.compile(r'[^a-z0-9]+')
_FID_TOKEN_RE = re.compile(r'^fid(?:\d+k?)?$')
_FD_TOKEN_RE = re.compile(r'^fd(?:\d+k?)?$')
_IS_LEAF_RE = re.compile(
    r'^(?:is(?:\d+k?)?(?:_(?:mean|score|std|train|val|test|heldout))?|inception_score|[a-z0-9]+_is(?:\d+k?)?)$'
)
_NO_IDEAL = object()


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def format_target_value(value):
    """Compact human-readable formatting for an equilibrium target number."""
    num = _finite_number(value)
    if num is None:
        raise ValueError(f'Target must be a finite number, got {value!r}')
    if abs(num) < 1e-12:
        return '0'
    rounded_int = round(num)
    if abs(num - rounded_int) < 1e-9:
        return str(int(rounded_int))
    for digits in (1, 2, 3):
        candidate = round(num, digits)
        if abs(num - candidate) < 1e-9:
            return f'{candidate:.{digits}f}'.rstrip('0').rstrip('.')
    if abs(num) >= 100:
        return f'{num:.1f}'.rstrip('0').rstrip('.')
    if abs(num) >= 0.05:
        return f'{num:.2f}'.rstrip('0').rstrip('.')
    return f'{num:.3g}'


def make_higher(note=None):
    tooltip = f'Ideal: higher is better ({note})' if note else 'Ideal: higher is better'
    result = {'kind': 'higher', 'label': '↑', 'tooltip': tooltip}
    if note:
        result['note'] = note
    return result


def make_lower(note=None):
    tooltip = f'Ideal: lower is better ({note})' if note else 'Ideal: lower is better'
    result = {'kind': 'lower', 'label': '↓', 'tooltip': tooltip}
    if note:
        result['note'] = note
    return result


def make_target(target, note=None):
    num = _finite_number(target)
    if num is None:
        return None
    if abs(num) < 1e-12:
        num = 0.0
    display = format_target_value(num)
    tooltip = f'Ideal target: {display} ({note})' if note else f'Ideal target: {display}'
    result = {
        'kind': 'target',
        'target': num,
        'display': display,
        'label': f'→ {display}',
        'tooltip': tooltip,
    }
    if note:
        result['note'] = note
    return result


def validate_ideal(value):
    """Normalize an explicit ideal descriptor dict, or return None if absent/invalid."""
    if not isinstance(value, Mapping):
        return None
    kind = value.get('kind')
    note = value.get('note') if isinstance(value.get('note'), str) and value.get('note').strip() else None
    if kind in ('higher', 'maximize', 'up'):
        return make_higher(note)
    if kind in ('lower', 'minimize', 'down'):
        return make_lower(note)
    if kind == 'target':
        num = _finite_number(value.get('target'))
        if num is None:
            return None
        return make_target(num, note)
    return None


def _adversarial_terms(config):
    if not isinstance(config, Mapping):
        return [{'id': 'adversarial', 'critic_weight': 1.0, 'generator_weight': 1.0}]
    primary = config.get('adversarial') if isinstance(config.get('adversarial'), Mapping) else {}
    p_weight = _finite_number(primary.get('weight'))
    if p_weight is None:
        p_weight = 1.0
    p_d_weight = _finite_number(primary.get('critic_weight'))
    p_g_weight = _finite_number(primary.get('generator_weight'))
    terms = [{
        'id': primary.get('id') or 'adversarial',
        'critic_weight': p_weight if p_d_weight is None else p_d_weight,
        'generator_weight': p_weight if p_g_weight is None else p_g_weight,
    }]
    extra = config.get('adversarial_terms')
    if isinstance(extra, (list, tuple)):
        for spec in extra:
            if not isinstance(spec, Mapping) or not isinstance(spec.get('id'), str) or not spec['id']:
                continue
            w = _finite_number(spec.get('weight'))
            if w is None:
                w = 1.0
            dw = _finite_number(spec.get('critic_weight'))
            gw = _finite_number(spec.get('generator_weight'))
            terms.append({
                'id': spec['id'],
                'critic_weight': w if dw is None else dw,
                'generator_weight': w if gw is None else gw,
            })
    return terms


def adversarial_nash_targets(config):
    """Exact formulation-aware Nash equilibrium targets for raw D/G losses and critic score.

    Derived directly from ``particlegan.gan_loss.GANLoss`` and ParticleGAN's
    formulation-specific loss definitions without importing Torch or ParticleGAN.
    """
    if not isinstance(config, Mapping):
        # Unknown formulation (no config object): use standard logistic GAN Nash targets
        # (ln 2 for G, 2 ln 2 for D). Real runs always pass config and resolve exact recipe targets.
        return {
            'd_raw': 2.0 * LN2, 'd_raw_note': '2 ln 2 Nash equilibrium',
            'g_raw': LN2, 'g_raw_note': 'ln 2 Nash equilibrium',
            'critic_score': 0.0, 'critic_score_note': 'Zero-centered score at Nash equilibrium',
        }

    recipe = config.get('recipe') if isinstance(config.get('recipe'), Mapping) else {}
    formulation = str(recipe.get('critic_formulation') or recipe.get('name') or '').strip().lower()
    raw_loss = recipe.get('loss')
    loss_name = str(raw_loss).strip().lower() if isinstance(raw_loss, str) and raw_loss.strip() else None

    # Unsnapshotted HyperGAN configs restore via ParticleGAN's Recipe.from_dict({}),
    # whose baseline objective is relativistic RpGAN (ln 2 for both D and G).
    if loss_name is None:
        loss_name = 'relativistic'

    if loss_name == 'relativistic':
        # SinkhornRelativisticLoss (bispf + relativistic) sums b_r * Pi * softplus(-delta),
        # scaling with batch size rather than staying at ln(2).
        if formulation == 'bispf':
            return {
                'd_raw': None, 'd_raw_note': None,
                'g_raw': None, 'g_raw_note': None,
                'critic_score': 0.0, 'critic_score_note': 'Zero-centered score at Nash equilibrium',
            }
        return {
            'd_raw': LN2, 'd_raw_note': 'ln 2 Nash equilibrium (relativistic)',
            'g_raw': LN2, 'g_raw_note': 'ln 2 Nash equilibrium (relativistic)',
            'critic_score': 0.0, 'critic_score_note': 'Zero-centered score at Nash equilibrium',
        }

    if loss_name == 'non_saturating':
        blend = _finite_number(recipe.get('rhbi_fibre_rel_blend'))
        t1c_weight = _finite_number(recipe.get('t1c_weight'))
        if formulation in _BLENDED_NS_FORMULATIONS:
            if blend is None:
                blend = 0.5
            blend = max(0.0, min(1.0, blend))
            if t1c_weight is None:
                t1c_weight = 1.0
        else:
            blend = 0.0
            t1c_weight = 1.0 if t1c_weight is None else t1c_weight

        if formulation in _BLENDED_NS_FORMULATIONS and blend > 0.0 and t1c_weight > 0.0:
            coeff = 2.0 - blend
            coeff_str = format_target_value(coeff)
            d_raw = coeff * LN2
            d_note = f'{coeff_str} ln 2 Nash equilibrium ({formulation})'
        else:
            d_raw = 2.0 * LN2
            d_note = '2 ln 2 Nash equilibrium'

        if formulation in _ZERO_G_FORMULATIONS:
            g_raw = 0.0
            g_note = 'Zero transport cost at equilibrium'
        else:
            g_scale = t1c_weight if (formulation in _BLENDED_NS_FORMULATIONS and t1c_weight > 0.0) else 1.0
            g_raw = g_scale * LN2
            g_note = 'ln 2 Nash equilibrium' if abs(g_scale - 1.0) < 1e-9 else f'{format_target_value(g_scale)} ln 2 Nash equilibrium'

        return {
            'd_raw': d_raw, 'd_raw_note': d_note,
            'g_raw': g_raw, 'g_raw_note': g_note,
            'critic_score': 0.0, 'critic_score_note': 'Zero-centered score at Nash equilibrium',
        }

    if loss_name == 'least_squares':
        raw_labels = recipe.get('loss_labels')
        if isinstance(raw_labels, (list, tuple)) and len(raw_labels) == 3:
            parsed = [_finite_number(v) for v in raw_labels]
            a, b, c = parsed if all(v is not None for v in parsed) else (0.0, 1.0, 1.0)
        else:
            a, b, c = 0.0, 1.0, 1.0
        d_star = 0.5 * (a + b)
        return {
            'd_raw': 0.25 * (b - a) ** 2, 'd_raw_note': 'Least-squares Nash equilibrium',
            'g_raw': 0.5 * (d_star - c) ** 2, 'g_raw_note': 'Least-squares Nash equilibrium',
            'critic_score': d_star, 'critic_score_note': f'Least-squares Nash score ({format_target_value(d_star)})',
        }

    if loss_name == 'hinge':
        return {
            'd_raw': 2.0, 'd_raw_note': 'Hinge Nash equilibrium',
            'g_raw': 0.0, 'g_raw_note': 'Hinge Nash equilibrium',
            'critic_score': 0.0, 'critic_score_note': 'Zero-centered score at Nash equilibrium',
        }

    if loss_name == 'wasserstein':
        return {
            'd_raw': 0.0, 'd_raw_note': 'Wasserstein equilibrium (zero critic gap)',
            'g_raw': None, 'g_raw_note': None,
            'critic_score': None, 'critic_score_note': None,
        }

    return {
        'd_raw': None, 'd_raw_note': None,
        'g_raw': None, 'g_raw_note': None,
        'critic_score': None, 'critic_score_note': None,
    }


def _extract_keep_best(config=None, keep_best=None):
    if isinstance(keep_best, Mapping):
        return keep_best
    if isinstance(config, Mapping):
        ckpts = config.get('checkpoints')
        if isinstance(ckpts, Mapping) and isinstance(ckpts.get('keep_best'), Mapping):
            return ckpts['keep_best']
    return None


def _builtin_ideal(metric_id, config=None):
    """Exact ideal metadata for HyperGAN built-in training, preview, and federated metrics.

    Returns ``_NO_IDEAL`` when ``metric_id`` is a known built-in metric that intentionally
    has no ideal direction or fixed target (preventing heuristic misclassification), and
    ``None`` when ``metric_id`` is not a built-in metric.
    """
    if metric_id in _NEUTRAL_EXACT_IDS or metric_id.startswith('progress/'):
        return _NO_IDEAL

    nash = adversarial_nash_targets(config)
    terms = _adversarial_terms(config)
    terms_by_id = {t['id']: t for t in terms}
    d_weight_sum = sum(t['critic_weight'] for t in terms)
    g_weight_sum = sum(t['generator_weight'] for t in terms)

    if metric_id == 'loss/d_adversarial_raw':
        return make_target(nash['d_raw'], nash['d_raw_note']) if nash['d_raw'] is not None else _NO_IDEAL
    if metric_id == 'loss/g_adversarial_raw':
        return make_target(nash['g_raw'], nash['g_raw_note']) if nash['g_raw'] is not None else _NO_IDEAL

    if metric_id in ('loss/d_adversarial', 'loss/d_total'):
        if nash['d_raw'] is None or d_weight_sum <= 0.0:
            return _NO_IDEAL
        target = d_weight_sum * nash['d_raw']
        note = nash['d_raw_note']
        if abs(d_weight_sum - 1.0) > 1e-9:
            note = f'{note} (weighted ×{format_target_value(d_weight_sum)})'
        return make_target(target, note)

    if metric_id == 'loss/g_adversarial':
        if nash['g_raw'] is None or g_weight_sum <= 0.0:
            return _NO_IDEAL
        target = g_weight_sum * nash['g_raw']
        note = nash['g_raw_note']
        if abs(g_weight_sum - 1.0) > 1e-9:
            note = f'{note} (weighted ×{format_target_value(g_weight_sum)})'
        return make_target(target, note)

    if metric_id == 'loss/g_total':
        if g_weight_sum <= 0.0:
            objectives = config.get('objectives') if isinstance(config, Mapping) else None
            return make_lower('auxiliary generator objective') if objectives else _NO_IDEAL
        if nash['g_raw'] is None:
            return _NO_IDEAL
        target = g_weight_sum * nash['g_raw']
        note = nash['g_raw_note']
        if abs(g_weight_sum - 1.0) > 1e-9:
            note = f'{note} (weighted ×{format_target_value(g_weight_sum)})'
        return make_target(target, note)

    if metric_id == 'loss/total':
        if nash['d_raw'] is None or nash['g_raw'] is None or (d_weight_sum <= 0.0 and g_weight_sum <= 0.0):
            return _NO_IDEAL
        target = d_weight_sum * nash['d_raw'] + g_weight_sum * nash['g_raw']
        return make_target(target, 'Nash equilibrium sum (D + G)')

    if metric_id in ('loss/gradient_penalty', 'loss/prior_regularizer') or metric_id.startswith('loss/objectives/'):
        return make_lower()

    if metric_id.startswith('loss/critics/'):
        parts = metric_id.split('/')
        if len(parts) == 4:
            tid, kind = parts[2], parts[3]
            if kind == 'gradient_penalty':
                return make_lower()
            if kind in ('d_adversarial', 'd_total'):
                term = terms_by_id.get(tid)
                w = term['critic_weight'] if term is not None else 1.0
                if nash['d_raw'] is None or w <= 0.0:
                    return _NO_IDEAL
                note = nash['d_raw_note']
                if abs(w - 1.0) > 1e-9:
                    note = f'{note} (weighted ×{format_target_value(w)})'
                return make_target(w * nash['d_raw'], note)

    if metric_id == 'critic/accuracy':
        return make_target(0.5, '50% chance-level Nash equilibrium')
    if metric_id == 'critic/margin':
        return make_target(0.0, 'Zero real-fake gap at Nash equilibrium')
    if metric_id in ('critic/real_mean', 'critic/fake_mean'):
        if nash['critic_score'] is None:
            return _NO_IDEAL
        return make_target(nash['critic_score'], nash['critic_score_note'])
    if metric_id == 'critic/thermal_scale':
        return make_target(1.0, 'Unthrottled nominal thermal scale')

    if metric_id.startswith('critic/') and metric_id.count('/') == 2:
        kind = metric_id.rsplit('/', 1)[1]
        if kind == 'margin':
            return make_target(0.0, 'Zero real-fake gap at Nash equilibrium')
        if kind in ('real_mean', 'fake_mean'):
            if nash['critic_score'] is None:
                return _NO_IDEAL
            return make_target(nash['critic_score'], nash['critic_score_note'])
        if kind in ('thermal_scale', 'raw_thermal_scale'):
            return make_target(1.0, 'Unthrottled nominal thermal scale')
        if kind == 'accuracy':
            return make_target(0.5, '50% chance-level Nash equilibrium')

    if metric_id in ('diversity/ratio', 'diversity/pooled4_ratio'):
        return make_target(1.0, 'Matches real sample spread')

    if metric_id == 'prior/particle_rms':
        prior_reg = config.get('prior_regularizer') if isinstance(config, Mapping) and isinstance(config.get('prior_regularizer'), Mapping) else {}
        target_std = _finite_number(prior_reg.get('target_std'))
        if target_std is None or target_std <= 0.0:
            target_std = 1.0
        note = 'Target particle RMS' if abs(target_std - 1.0) > 1e-9 else 'Unit particle RMS target'
        return make_target(target_std, note)

    if metric_id == 'optimizer/d_guard_ratio':
        return make_target(1.0, 'Nominal unclipped guard ratio')
    if metric_id == 'optimizer/lr_scale':
        return make_target(1.0, 'Nominal unannealed LR multiplier')

    if metric_id.startswith('grad_norm/'):
        return make_lower('bounded stable gradients')

    if metric_id.startswith('throughput/'):
        return make_higher()

    if metric_id.startswith('timing/'):
        leaf = metric_id.split('/', 1)[1]
        if leaf in ('training_seconds', 'elapsed_seconds', 'wall_seconds', 'total_seconds'):
            return _NO_IDEAL
        return make_lower('faster update time')

    if metric_id in (
        'federated/effective_steps_per_second',
        'federated/speedup_ratio',
        'federated/mean_worker_gpu_util_pct',
    ):
        return make_higher()

    if metric_id in (
        'federated/staleness',
        'federated/rejected',
        'federated/workers_dropped',
        'federated/workers_quarantined',
        'federated/mean_worker_rtt_ms',
        'federated/mean_sync_stall_ms',
        'federated/queue_depth',
    ):
        return make_lower()

    return None


def _heuristic_ideal(metric_id, definition=None):
    """Safe token-boundary fallback heuristic for custom evals lacking explicit direction."""
    if not isinstance(metric_id, str) or not metric_id.strip():
        return None
    normalized = metric_id.strip().lower()
    if normalized in _NEUTRAL_EXACT_IDS or normalized.startswith('progress/'):
        return None

    leaf = normalized.rsplit('/', 1)[-1]
    if leaf in _NEUTRAL_LEAF_TOKENS:
        return None

    unit = ''
    if isinstance(definition, Mapping) and isinstance(definition.get('unit'), str):
        unit = definition['unit'].strip().lower()

    # 1. Explicit unit cues (ignoring cumulative wall clocks already excluded above).
    if unit in _LOWER_UNITS:
        return make_lower()
    if unit in _HIGHER_UNITS:
        return make_higher()

    # 2. Token-boundary matching on the leaf segment first, then full metric ID.
    leaf_tokens = [tok for tok in _TOKEN_SPLIT.split(leaf) if tok]
    all_tokens = [tok for tok in _TOKEN_SPLIT.split(normalized) if tok]

    if not leaf_tokens:
        return None

    # Check negative-polarity tokens BEFORE positive tokens so e.g. `error_rate`,
    # `fid_score`, `click_l2_center`, or `loss_rate` always resolve to lower.
    for tokens in (leaf_tokens, all_tokens):
        if any(tok in _LOWER_TOKENS or _FID_TOKEN_RE.match(tok) or _FD_TOKEN_RE.match(tok) for tok in tokens):
            return make_lower()

    if leaf.endswith(('_sec', '_seconds', '_ms')) and leaf not in _NEUTRAL_LEAF_TOKENS:
        return make_lower()

    if _IS_LEAF_RE.match(leaf):
        return make_higher()

    for tokens in (leaf_tokens, all_tokens):
        if any(tok in _HIGHER_TOKENS for tok in tokens):
            return make_higher()

    # Positive `_rate` suffix only when no negative token matched above (e.g. `pass_rate`, `hit_rate`).
    if leaf.endswith('_rate') and leaf not in ('rate', 'learning_rate', 'lr_rate', 'decay_rate'):
        return make_higher()

    return None


def metric_ideal(metric_id, definition=None, *, config=None, keep_best=None):
    """Resolve the ideal direction or target for any training or evaluation metric.

    Precedence:
    1. Explicit ``definition['ideal']``
    2. Explicit ``definition['direction']`` (``maximize`` / ``minimize``)
    3. Explicit ``higher_is_better`` / ``lower_is_better`` / numeric ``target``
    4. Configured ``checkpoints.keep_best`` matching ``metric_id``
    5. Exact built-in HyperGAN / ParticleGAN metric rules
    6. Safe token-boundary heuristic fallback (never flags neutral counters)
    """
    if not isinstance(metric_id, str) or not metric_id.strip():
        return None

    if isinstance(definition, Mapping):
        explicit = validate_ideal(definition.get('ideal'))
        if explicit is not None:
            return explicit

        direction = definition.get('direction')
        if direction == 'maximize':
            return make_higher()
        if direction == 'minimize':
            return make_lower()

        if definition.get('higher_is_better') is True or definition.get('lower_is_better') is False:
            return make_higher()
        if definition.get('lower_is_better') is True or definition.get('higher_is_better') is False:
            return make_lower()

        explicit_target = _finite_number(definition.get('target'))
        if explicit_target is not None:
            note = definition.get('target_note') if isinstance(definition.get('target_note'), str) else None
            return make_target(explicit_target, note)

    kb = _extract_keep_best(config=config, keep_best=keep_best)
    if kb and kb.get('metric') == metric_id:
        mode = str(kb.get('mode') or '').strip().lower()
        if mode in ('max', 'maximize'):
            return make_higher('configured keep_best target')
        if mode in ('min', 'minimize'):
            return make_lower('configured keep_best target')

    builtin = _builtin_ideal(metric_id, config=config)
    if builtin is _NO_IDEAL:
        return None
    if builtin is not None:
        return builtin

    return _heuristic_ideal(metric_id, definition=definition)


def catalog_metric_ideals(catalog=None, *, config=None, keep_best=None):
    """Map every metric in ``catalog`` (plus headline loss metrics) to its resolved ideal."""
    result = {}
    metrics_map = catalog.get('metrics') if isinstance(catalog, Mapping) and isinstance(catalog.get('metrics'), Mapping) else {}
    for metric_id, definition in metrics_map.items():
        if not isinstance(metric_id, str):
            continue
        resolved = metric_ideal(metric_id, definition, config=config, keep_best=keep_best)
        if resolved is not None:
            result[metric_id] = resolved
    # Always ensure headline loss ideals are present when config is known, even if a
    # partial/legacy catalog omitted one of them.
    if isinstance(config, Mapping):
        for headline_id in ('loss/g_total', 'loss/d_total', 'loss/g_adversarial', 'loss/d_adversarial'):
            if headline_id not in result:
                resolved = metric_ideal(headline_id, metrics_map.get(headline_id), config=config, keep_best=keep_best)
                if resolved is not None:
                    result[headline_id] = resolved
    return result
