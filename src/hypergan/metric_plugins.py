"""Bounded trusted Python metric factories; no tensor/runtime import in the host.

Each call gets a fresh group-free worker. The independent broker bounds startup,
execution and cleanup and reaps its worker when the coordinator dies. Plugin
allocations, hidden external state and plugin-created descendants are not a
security sandbox. No live trainer or sampler crosses this boundary.
"""
from collections.abc import Mapping
import hashlib
import importlib
import inspect
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time

MAX_PLUGIN_BYTES = 65536
MAX_CUSTOM_METRICS = 32
# A declared snapshot metric is an observation the recipe asked for, so it runs
# on a schedule unless the recipe explicitly opts out with trigger = "manual".
DEFAULT_SNAPSHOT_TRIGGER = 'interval'
DEFAULT_EVALUATION_EVERY_STEPS = 10000
SCALAR_INPUTS = {'update.d_loss', 'update.g_loss', 'update.d_adversarial',
    'update.g_adversarial', 'update.d_adversarial_weighted', 'update.g_adversarial_weighted',
    'update.gradient_penalty', 'update.prior_loss', 'update.lr_scale', 'update.step', 'update.step_seconds'}


def finite_json(value):
    encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()
    if len(encoded) > MAX_PLUGIN_BYTES:
        raise ValueError('Metric plugin input/output exceeds 64 KiB')
    return json.loads(encoded)


METRIC_ID = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_./-]{0,127}')


def scalar_outputs(outputs):
    """Normalize a snapshot plugin's local output IDs and presentation metadata."""
    if not isinstance(outputs, dict) or not 1 <= len(outputs) <= MAX_CUSTOM_METRICS:
        raise ValueError('Snapshot outputs must declare 1–32 named scalars')
    result = {}
    for key, metadata in outputs.items():
        if not isinstance(key, str) or not METRIC_ID.fullmatch(key):
            raise ValueError(f'Invalid snapshot output ID: {key!r}')
        if not isinstance(metadata, dict) or metadata.keys() - {'label', 'unit', 'direction', 'description'}:
            raise ValueError(f'Invalid presentation metadata for snapshot output {key}')
        result[key] = _presentation(dict(metadata, kind='scalar'), key)
    return result


def scalar_values(value, outputs):
    if not isinstance(value, Mapping) or set(value) != set(outputs):
        raise ValueError('Snapshot result must match the declared output IDs exactly')
    result = {}
    for key, number in value.items():
        # NumPy scalars and zero-dimensional tensors expose item(). Keep the
        # public import path free of numerical runtime dependencies.
        if getattr(number, 'ndim', None) == 0 and callable(getattr(number, 'item', None)):
            number = number.item()
        if (isinstance(number, bool) or not isinstance(number, Real)
                or not -sys.float_info.max <= number <= sys.float_info.max):
            raise ValueError(f'Snapshot output {key!r} must be a finite real scalar')
        result[key] = int(number) if isinstance(number, Integral) else float(number)
    return finite_json(result)


def _valid_dotted_path(path):
    """Return True when ``path`` has at least two non-empty, whitespace-free dot segments."""
    parts = path.split('.')
    return len(parts) >= 2 and all(part and not any(ch.isspace() for ch in part) for part in parts)


def _validate_snapshot_input_source(metric_name, key, source):
    """Validate one snapshot evaluation input binding."""
    if source in ('evaluation.generated', 'evaluation.reference'):
        return
    if source == 'batch' or source.startswith('batch.'):
        if not _valid_dotted_path(source):
            raise ValueError(
                f'{metric_name}.inputs.{key}: malformed batch binding {source!r}; '
                'expected "batch.<field>" with non-empty dot-separated path segments'
            )
        return
    if source == 'components' or source.startswith('components.'):
        if not _valid_dotted_path(source):
            raise ValueError(
                f'{metric_name}.inputs.{key}: malformed component binding {source!r}; '
                'expected "components.<name>" with non-empty dot-separated path segments'
            )
        return
    raise ValueError(
        f'{metric_name}.inputs.{key}: unsupported source {source!r}; '
        f'{metric_name}.inputs must select evaluation.generated, evaluation.reference, '
        'batch.<field> or a network output (components.<name>)'
    )


def _uses_reference_data(inputs):
    """Whether snapshot inputs read ``batch.real`` directly or via ``evaluation.reference``."""
    return any(
        source == 'evaluation.reference' or source == 'batch.real' or source.startswith('batch.real.')
        for source in inputs.values()
    )


def validate_custom(specs):
    if not isinstance(specs, dict) or len(specs) > MAX_CUSTOM_METRICS:
        raise ValueError('metrics.custom must be a table with at most 32 metrics')
    for name, spec in specs.items():
        if not isinstance(name, str) or METRIC_ID.fullmatch(name) is None:
            raise ValueError('Custom metric IDs must be 1–128 letters, digits, dots, underscores, slashes or hyphens')
        allowed = {'factory', 'args', 'inputs', 'mode', 'every_steps', 'timeout', 'on_error', 'trigger', 'evaluation', 'on_busy', 'execution_mode'}
        if not isinstance(spec, dict) or set(spec) - allowed:
            raise ValueError(f'Unknown or invalid custom metric fields: {name}')
        ref = spec.get('factory')
        if not isinstance(ref, str) or ref.count(':') != 1 or not all(re.fullmatch(r'[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*', part) for part in ref.split(':')):
            raise ValueError(f'{name}.factory requires module:object')
        spec.setdefault('args', {})
        if not isinstance(spec['args'], dict):
            raise ValueError(f'{name}.args must be a table')
        finite_json(spec['args'])
        spec.setdefault('mode', 'scalar')
        if spec['mode'] not in ('scalar', 'snapshot'):
            raise ValueError(f'{name}.mode must be scalar or snapshot')
        spec.setdefault('timeout', 10.0 if spec['mode'] == 'scalar' else 120.0)
        if type(spec['timeout']) not in (float, int) or not math.isfinite(spec['timeout']) or not 0 < spec['timeout'] <= 3600:
            raise ValueError(f'{name}.timeout must be positive and at most 3600 seconds')
        spec.setdefault('on_error', 'disable' if spec['mode'] == 'scalar' else 'fail')
        if spec['on_error'] not in ('disable', 'fail'):
            raise ValueError(f'{name}.on_error must be disable or fail')
        inputs = spec.get('inputs')
        if not isinstance(inputs, dict) or not inputs or any(not isinstance(k, str) or not k.isidentifier() or k == 'context' or not isinstance(v, str) for k, v in inputs.items()):
            raise ValueError(f'{name}.inputs must bind non-context argument names to explicit sources')
        if spec['mode'] == 'scalar':
            spec.setdefault('every_steps', 1)
            if type(spec['every_steps']) is not int or spec['every_steps'] <= 0:
                raise ValueError(f'{name}.every_steps must be a positive integer')
            if set(inputs.values()) - SCALAR_INPUTS:
                raise ValueError(f'{name}.inputs must select supported update scalars')
            if {'trigger', 'evaluation', 'on_busy', 'execution_mode'} & set(spec):
                raise ValueError(f'{name}: scalar metrics do not accept snapshot options')
        else:
            # An omitted trigger resolves to interval evaluation and is recorded
            # in the resolved configuration, so provenance stays explicit.
            spec.setdefault('trigger', DEFAULT_SNAPSHOT_TRIGGER)
            if spec['trigger'] not in ('manual', 'interval'):
                raise ValueError(f'{name}: snapshot metrics require trigger="manual" or "interval"')
            if spec['trigger'] == 'interval':
                spec.setdefault('every_steps', DEFAULT_EVALUATION_EVERY_STEPS)
                if type(spec['every_steps']) is not int or spec['every_steps'] <= 0:
                    raise ValueError(f'{name}.every_steps must be a positive integer for interval evaluation')
                spec.setdefault('on_busy', 'skip')
                if spec['on_busy'] != 'skip':
                    raise ValueError(f'{name}.on_busy must be skip for interval evaluation')
            elif {'every_steps', 'on_busy', 'execution_mode'} & set(spec):
                raise ValueError(f'{name}: manual snapshot metrics do not accept every_steps, on_busy or execution_mode')
            if 'execution_mode' in spec and spec['execution_mode'] not in ('auto', 'pause', 'parallel'):
                raise ValueError(f'{name}.execution_mode must be auto, pause or parallel')
            for key, source in inputs.items():
                _validate_snapshot_input_source(name, key, source)
            evaluation = spec.get('evaluation')
            required = {'data', 'sample_count', 'batch_size', 'seed'}
            if not isinstance(evaluation, dict) or not required <= set(evaluation) or set(evaluation) - required - {'device', 'generated', 'prior_seed', 'data_seed'}:
                raise ValueError(f'{name}.evaluation requires explicit data, sample_count, batch_size and seed')
            if 'generated' in evaluation:
                binding = evaluation['generated']
                if (not isinstance(binding, str) or (binding != 'generated' and
                        (not binding.startswith('components.') or not all(binding.split('.'))))):
                    raise ValueError(f'{name}.evaluation.generated must bind generated or a component output')
            if spec['trigger'] == 'interval' and 'device' not in evaluation:
                raise ValueError(
                    f'{name}.evaluation.device is required for interval evaluation, which snapshot '
                    f'metrics use by default: name the evaluation device explicitly (for example '
                    f'device = "cuda:0", or device = "cpu" for a small correctness fixture), or set '
                    f'trigger = "manual" to evaluate {name} only on request')
            evaluation.setdefault('device', 'cuda')
            if not isinstance(evaluation['device'], str) or re.fullmatch(r'cpu|cuda(?::(?:0|[1-9][0-9]*))?', evaluation['device']) is None:
                raise ValueError(f'{name}.evaluation.device requires cpu or cuda[:N]')
            if type(evaluation['batch_size']) is not int or evaluation['batch_size'] <= 0:
                raise ValueError(f'{name}.evaluation.batch_size must be a positive integer')
            for field, lower, upper in [('sample_count', 1, 1000000), ('seed', 0, 2**32-1)]:
                if type(evaluation[field]) is not int or not lower <= evaluation[field] <= upper:
                    raise ValueError(f'{name}.evaluation.{field} must be an integer in [{lower}, {upper}]')
            for field in ('data_seed', 'prior_seed'):
                if field in evaluation and (type(evaluation[field]) is not int or not 0 <= evaluation[field] < 2**32):
                    raise ValueError(f'{name}.evaluation.{field} requires an integer in [0, 2**32-1]')
            data = evaluation['data']
            if not isinstance(data, dict) or set(data) != {'factory', 'args'} or not isinstance(data['factory'], str) or not isinstance(data['args'], dict):
                raise ValueError(f'{name}.evaluation.data requires factory and args')
            if data['factory'] not in ('gaussian_grid', 'paired_linear', 'image_folder') and (data['factory'].count(':') != 1 or not all(data['factory'].split(':'))):
                raise ValueError(f'{name}.evaluation.data.factory requires built-in data or module:object')
            # A shuffled folder wraps into a new epoch instead of running out,
            # so reference statistics could silently count images twice.
            if (data['factory'] == 'image_folder' and _uses_reference_data(inputs)
                    and data['args'].get('shuffle', True) is not False):
                raise ValueError(
                    f'{name}.evaluation.data: image_folder reference data must set shuffle = false, so '
                    'each reference image is used at most once and reference statistics do not depend '
                    'on the evaluation seed')
        finite_json(spec)


def check_evaluation_data(data, evaluation, inputs):
    """Refuse constructed evaluation data that would run out, wrap or repeat.

    The worker calls this before generating anything. Data that defines
    ``__len__`` must hold at least sample_count samples, and a shuffled image
    folder, which draws a new epoch instead of running out, may not supply
    reference images.
    """
    from .data import EvaluationDataExhausted, ImageFolder
    from .item_data import ItemData
    sample_count = evaluation['sample_count']
    if callable(getattr(type(data), '__len__', None)) and sample_count > len(data):
        raise EvaluationDataExhausted(
            f'Evaluation sample_count {sample_count} exceeds the {len(data)} samples of its evaluation '
            'data; lower the evaluation sample count or use evaluation data with at least '
            f'{sample_count} items, since repeated items would bias the statistics')
    if _uses_reference_data(inputs):
        if isinstance(data, ImageFolder) and data.shuffle:
            raise ValueError('Reference evaluation data must not shuffle: set shuffle = false in the '
                             'evaluation data args so each reference image is used at most once')
        if isinstance(data, ItemData) and data.shuffle:
            raise ValueError('Reference evaluation data must not shuffle: set shuffle = false in the '
                             'evaluation data args so each reference item is used at most once')
        img_mod = sys.modules.get('hypergan.image_data')
        if img_mod is not None and isinstance(data, img_mod.CIFAR10Data):
            if data.sampling != 'sequential':
                raise ValueError('Reference evaluation CIFAR10Data must use sampling = "sequential" '
                                 'so each reference image is used at most once')
            if data.horizontal_flip:
                raise ValueError('Reference evaluation CIFAR10Data must set horizontal_flip = false '
                                 'so reference statistics are not augmented')


def _factory(reference, args):
    module_name, qualname = reference.split(':')
    module = importlib.import_module(module_name)
    factory = module
    for part in qualname.split('.'):
        factory = getattr(factory, part)
    files = {}
    for candidate in (module, inspect.getmodule(factory)):
        path = Path(getattr(candidate, '__file__', ''))
        if not path.is_file():
            raise ValueError('Metric factories require inspectable Python source files')
        files[candidate.__name__] = hashlib.sha256(path.read_bytes()).hexdigest()
    instance = factory(**args)
    if not callable(getattr(instance, 'describe', None)) or not callable(getattr(instance, 'evaluate', None)):
        raise ValueError('Metric factory must provide describe() and evaluate()')
    descriptor = finite_json(instance.describe())
    if isinstance(descriptor, dict) and descriptor.get('kind') == 'scalars':
        if set(descriptor) != {'kind', 'outputs'}:
            raise ValueError('A scalars descriptor requires kind and outputs')
        descriptor['outputs'] = scalar_outputs(descriptor['outputs'])
    else:
        descriptor = _presentation(descriptor, qualname)
    return instance, {'descriptor': descriptor, 'factory_sources': files, 'protocol': 'hypergan-metric/v1'}


def _presentation(descriptor, default_label):
    allowed = {'kind', 'label', 'unit', 'direction', 'description'}
    if not isinstance(descriptor, dict) or set(descriptor) - allowed or descriptor.get('kind') not in ('scalar', 'histogram'):
        raise ValueError('Metric describe() requires scalar or histogram kind and presentation metadata only')
    if any(not isinstance(value, str) or len(value) > 1000 for value in descriptor.values()):
        raise ValueError('Metric descriptions must contain bounded text')
    descriptor.setdefault('label', default_label)
    descriptor.setdefault('unit', 'value')
    descriptor.setdefault('direction', 'none')
    if descriptor['direction'] not in ('none', 'minimize', 'maximize'):
        raise ValueError('Metric direction must be none, minimize or maximize')
    return descriptor


def cpu_observation_resources():
    # This is the disposable observation worker, never the training process.
    # These are resource defaults for trusted code, not a security sandbox.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = '1'
    if hasattr(os, 'nice'):
        os.nice(10)
    if 'torch' in sys.modules:
        sys.modules['torch'].set_num_threads(1)


def _worker_factory(rank, world_size, spec, expected, inputs, context):
    cpu_observation_resources()
    instance, description = _factory(spec['factory'], spec['args'])
    if expected is not None and description != expected:
        raise ValueError('Metric factory source or descriptor changed since preflight')
    return instance, description, inputs, context


def _worker_command(state, operation, payload):
    instance, description, inputs, context = state
    if operation == 'describe':
        return description
    if operation != 'scalar':
        raise ValueError('Unsupported metric worker operation')
    result = instance.evaluate(context=context, **inputs)
    if type(result) not in (int, float) or not math.isfinite(result):
        raise ValueError('Scalar metric evaluate() must return a finite Python number')
    return {'value': result}


def invoke(spec, operation, *, expected=None, inputs=None, context=None, cancellation_event=None):
    from .cpu_worker_service import CPUWorkerService
    inputs, context = finite_json(inputs or {}), finite_json(context or {})
    service = CPUWorkerService(_worker_factory, _worker_command,
        args=(spec, expected, inputs, context), run_id='metric', attempt_id='metric',
        world_size=1, initialize_process_group=False, startup_timeout=spec['timeout'],
        command_timeout=spec['timeout'], collective_timeout=spec['timeout'], total_timeout=spec['timeout'],
        cancellation_event=cancellation_event)
    with service:
        return finite_json(service.command(operation)['results'][0])


def enabled_custom(config):
    settings = config['metrics']
    return {name: spec for name, spec in settings['custom'].items()
            if name not in settings['disable'] and settings['overrides'].get(name, {}).get('enabled', True)}


def prepare_custom(config):
    """Resolve trusted factory descriptions in workers before creating an attempt."""
    descriptions = {}
    for name, spec in enabled_custom(config).items():
        description = invoke(spec, 'describe')
        if spec['mode'] == 'scalar' and description['descriptor']['kind'] != 'scalar':
            raise ValueError('Primitive update metrics require a scalar descriptor')
        descriptions[name] = description
    config['_metric_runtime'] = descriptions


class ScalarMetrics:
    """Lossy, bounded submission; factory work never runs on the training thread.

    At most one job per metric is outstanding, including unconsumed results.
    One background dispatcher serializes disposable CPU workers. Deadlines begin
    at admission, including queue time, so overload cannot accumulate stale work.
    Results retain their source context; callers publish them at that step.
    Only final ``close`` waits for observations or worker cleanup.
    """
    def __init__(self, config):
        self.specs = {name: spec for name, spec in enabled_custom(config).items() if spec['mode'] == 'scalar'}
        self.descriptions = config.get('_metric_runtime', {})
        self.disabled = {}
        self._pending = set()
        self._jobs = queue.Queue(maxsize=MAX_CUSTOM_METRICS)
        self._results = queue.Queue(maxsize=MAX_CUSTOM_METRICS)
        self._cancel = threading.Event()
        self._thread = None
        self._closed = False
        self._last_deadline = 0.0

    def start(self):
        """Start before the update loop; no process is created on this thread."""
        if self._closed:
            raise RuntimeError('Scalar metrics are closed')
        if self.specs and self._thread is None:
            self._thread = threading.Thread(target=self._dispatch,
                name='hypergan-scalar-metrics', daemon=True)
            self._thread.start()

    def has_pending(self, names):
        return not self._pending.isdisjoint(names)

    def _dispatch(self):
        from .cpu_worker_service import CPUServiceCancelled
        while True:
            job = self._jobs.get()
            if job is None:
                return
            name, spec, inputs, context, deadline = job
            try:
                if self._cancel.is_set():
                    raise CPUServiceCancelled('Metric observation cancelled at attempt shutdown')
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('Metric deadline expired while queued')
                result = invoke(dict(spec, timeout=remaining), 'scalar',
                    expected=self.descriptions[name], inputs=inputs, context=context,
                    cancellation_event=self._cancel)
                outcome = {'context': context, 'metrics': {name: result['value']}, 'measurement_status': {}}
            except BaseException as error:
                reason = f'{type(error).__name__}: {error}'[:1000]
                status = ('failed' if spec['on_error'] == 'fail' else
                          'cancelled' if isinstance(error, CPUServiceCancelled) else 'disabled')
                outcome = {'context': context, 'metrics': {},
                    'measurement_status': {name: {'status': status, 'reason': reason}}}
            self._results.put_nowait((name, outcome))

    def evaluate(self, row, context):
        if self._closed:
            raise RuntimeError('Scalar metrics are closed')
        if self.specs and self._thread is None:
            raise RuntimeError('Scalar metrics must be started before training')
        statuses = {}
        for name, spec in self.specs.items():
            if name in self.disabled:
                statuses[name] = {'status': 'disabled', 'reason': self.disabled[name]}
                continue
            if context['step'] % spec['every_steps']:
                continue
            if name in self._pending:
                statuses[name] = {'status': 'dropped', 'reason': 'Previous observation is still outstanding'}
                continue
            inputs = {key: row[path.split('.', 1)[1]] for key, path in spec['inputs'].items()}
            # Copy only primitive, bounded data, never a live trainer/tensor.
            inputs, source = finite_json(inputs), finite_json(context)
            deadline = time.monotonic() + spec['timeout']
            self._jobs.put_nowait((name, spec, inputs, source, deadline))
            self._pending.add(name)
            self._last_deadline = max(self._last_deadline, deadline)
            statuses[name] = {'status': 'queued'}
        return {}, statuses

    def poll(self):
        outcomes = []
        failure = None
        for _ in range(MAX_CUSTOM_METRICS):
            try:
                name, outcome = self._results.get_nowait()
            except queue.Empty:
                break
            self._pending.remove(name)
            status = outcome['measurement_status'].get(name)
            if status:
                self.disabled[name] = status['reason']
                if status['status'] == 'failed':
                    failure = RuntimeError(f"Required metric {name} failed: {status['reason']}")
            outcomes.append(outcome)
        if failure is not None:
            # Attach evidence so a controller may publish the failure before
            # propagating it. It must never complete the run successfully.
            failure.metric_outcomes = outcomes
            raise failure
        return outcomes

    def close(self, *, drain=True, stop_requested=None):
        if not self._closed:
            self._closed = True
            if not drain or (stop_requested is not None and stop_requested()):
                self._cancel.set()
            if self._thread is not None:
                # All <=32 outstanding observations already have deadlines.
                # A sentinel may need one slot while the worker consumes its
                # first job; waiting is confined to terminal cleanup.
                self._jobs.put(None)
                deadline = (max(time.monotonic(), self._last_deadline) + 8.0
                            if drain and not self._cancel.is_set() else time.monotonic() + 8.0)
                # A signal may arrive after normal terminal draining started.
                # Poll the cooperative stop flag here, never wait for a metric's
                # potentially hour-long configured timeout after cancellation.
                while self._thread.is_alive() and time.monotonic() < deadline:
                    if stop_requested is not None and stop_requested() and not self._cancel.is_set():
                        self._cancel.set()
                        deadline = min(deadline, time.monotonic() + 8.0)
                    self._thread.join(min(.05, max(0.0, deadline - time.monotonic())))
                if self._thread.is_alive():
                    self._cancel.set()
                    self._thread.join(8.0)
                    if self._thread.is_alive():
                        raise RuntimeError('Metric dispatcher has not completed worker cleanup')
        return self.poll() if drain else []
