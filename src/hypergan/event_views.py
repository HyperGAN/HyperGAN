"""File-backed event maps and reusable contributions; no training or HTTP imports.

One map revision owns one projection. Views select its contributions and reducers;
changing a renderer/reducer does not execute Python again. Custom maps are trusted
Python isolated by the existing worker broker, not a security sandbox.
"""
from contextlib import ExitStack
from collections import OrderedDict
from dataclasses import dataclass, field
import base64
import binascii
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import re
import uuid

from .run_events import read_event_page
from .run_state import atomic_json, run_lock
from foldlitedb.projection import (json_bytes as _json, load_json as _foldlite_load,
    read_bounded_json, recover_jsonl_tail, append_jsonl_frame)
from foldlitedb.streams import read_jsonl_page

MAX_FRAME_BYTES = 65536
MAX_EMISSIONS = 128
MAX_KEY_BYTES = 1024
MAX_KEYS = 4096
_MAX_SAFE_INT = 2 ** 53 - 1
_MAX_SEQ_INT = 2 ** 63 - 1
_HEX = re.compile(r'[0-9a-f]{64}\Z')
_HEX_MATCH = _HEX.fullmatch
_INDEX_SUFFIXES = tuple(f'{i}]'.encode('ascii') for i in range(MAX_EMISSIONS))
_SIMPLE_JSON_STR = re.compile(r'[\x20\x21\x23-\x5b\x5d-\x7e]+\Z').fullmatch
_COMPACT_ENCODER = json.JSONEncoder(sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True, allow_nan=False)


def _reject_json_constant(value):
    raise ValueError(f'Nonfinite JSON constant: {value}')


_FAST_DECODER = json.JSONDecoder(parse_constant=_reject_json_constant)


def _assert_finite(value):
    t = type(value)
    if t is float:
        if not math.isfinite(value):
            raise ValueError(f'Expected finite JSON: {value}')
    elif t is dict:
        for child in value.values():
            ct = type(child)
            if ct is float:
                if not math.isfinite(child):
                    raise ValueError(f'Expected finite JSON: {child}')
            elif ct is dict or ct is list:
                _assert_finite(child)
    elif t is list:
        for child in value:
            ct = type(child)
            if ct is float:
                if not math.isfinite(child):
                    raise ValueError(f'Expected finite JSON: {child}')
            elif ct is dict or ct is list:
                _assert_finite(child)


def _load(raw):
    if isinstance(raw, (bytes, bytearray, memoryview)):
        text = bytes(raw).decode('utf-8')
    elif isinstance(raw, str):
        text = raw
    else:
        return _foldlite_load(raw)
    value = _FAST_DECODER.decode(text)
    _assert_finite(value)
    return value


def _decode_raw_json(raw):
    """Decode UTF-8 JSON rejecting NaN/Infinity; caller validates all float fields."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        text = bytes(raw).decode('utf-8')
    else:
        text = raw
    return _FAST_DECODER.decode(text)


def _b64decode_urlsafe(text):
    if '-' in text:
        text = text.replace('-', '+')
    if '_' in text:
        text = text.replace('_', '/')
    return binascii.a2b_base64(text, strict_mode=True)


def _digest(value):
    return hashlib.sha256(_json(value)).hexdigest()


def _hash(value, name):
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        raise ValueError(f'{name} must be a lowercase SHA256 digest')
    return value


def _text(value, name, limit=128):
    if not isinstance(value, str) or not 1 <= len(value) <= limit:
        raise ValueError(f'{name} must have 1..{limit} characters')
    return value


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in {low}..{high}')
    return value


@dataclass(frozen=True)
class MapSpec:
    """Pure event -> iterable of ``([metric_id, attempt_id, step], value)``.

    Custom functions accept ``event, **config``. Pin their module file digest;
    workers verify it before calling the mapper. Source dependencies belong in version/config.
    Only metric IDs registered in the source catalog may be emitted in v1.
    """
    reference: str = 'builtin:metrics'
    version: str = '1'
    config: dict = field(default_factory=dict)
    source_digest: str | None = None

    def __post_init__(self):
        _text(self.reference, 'map reference', 512)
        _text(self.version, 'map version')
        if self.reference != 'builtin:metrics':
            if not re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*', self.reference):
                raise ValueError('Map reference must be module:function')
            _hash(self.source_digest, 'custom map source_digest')
        elif self.source_digest is not None or self.config:
            raise ValueError('builtin:metrics accepts no source_digest or config')
        if type(self.config) is not dict or len(_json(self.config)) > 8192:
            raise ValueError('Map config must be a JSON object of at most 8192 bytes')
        # Detach user-owned containers; descriptors below always return snapshots.
        object.__setattr__(self, 'config', _load(_json(self.config)))
        object.__setattr__(self, '_config_json', _json(self.config))

    def descriptor(self):
        return _load(_json({'schema_version': 1, 'reference': self.reference,
            'version': self.version, 'config': _load(self._config_json), 'source_digest': self.source_digest,
            'key_schema': ['metric_id', 'attempt_id', 'step']}))

    @property
    def revision(self):
        return _digest(self.descriptor())


@dataclass(frozen=True)
class ViewSpec:
    map_revision: str
    reducer: str = 'envelope/v1'
    group_by: tuple = ('metric_id', 'definition_hash', 'attempt_id', 'step_bucket')
    bucket_steps: int = 1
    renderer: str = 'line'

    def __post_init__(self):
        _hash(self.map_revision, 'map_revision')
        if self.reducer not in ('mean/v1', 'envelope/v1'):
            raise ValueError('Supported reducers: mean/v1, envelope/v1')
        if (not isinstance(self.group_by, (tuple, list)) or len(set(self.group_by)) != len(self.group_by)
                or not {'metric_id', 'definition_hash', 'attempt_id'} <= set(self.group_by)
                or set(self.group_by) - {'metric_id', 'definition_hash', 'attempt_id', 'step_bucket'}):
            raise ValueError('group_by must preserve metric_id, definition_hash and attempt_id partitions')
        _integer(self.bucket_steps, 'bucket_steps', 1, 2 ** 53 - 1)
        _text(self.renderer, 'renderer')
        object.__setattr__(self, 'group_by', tuple(self.group_by))

    def descriptor(self):
        return {'schema_version': 1, 'map_revision': self.map_revision, 'reducer': self.reducer,
            'group_by': list(self.group_by), 'bucket_steps': self.bucket_steps, 'renderer': self.renderer}

    @property
    def revision(self):
        return _digest(self.descriptor())


@dataclass(frozen=True)
class ArtifactDescriptor:
    """Indexed out-of-line output; samples and measurements have distinct roles."""
    artifact_id: str
    role: str
    modality: str
    media_type: str
    sha256: str
    size_bytes: int
    provenance: dict
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        _text(self.artifact_id, 'artifact_id')
        if self.role not in ('sample', 'measurement', 'diagnostic'):
            raise ValueError('Artifact role must be sample, measurement or diagnostic')
        _text(self.modality, 'modality')
        _text(self.media_type, 'media_type')
        _hash(self.sha256, 'artifact sha256')
        _integer(self.size_bytes, 'artifact size_bytes', 0, 2 ** 53 - 1)
        for name, value in (('provenance', self.provenance), ('metadata', self.metadata)):
            if type(value) is not dict or len(_json(value)) > 8192:
                raise ValueError(f'Artifact {name} must be an object of at most 8192 bytes')
            object.__setattr__(self, '_' + name + '_json', _json(value))
        for name in ('run_id', 'attempt_id'):
            _text(self.provenance.get(name), 'artifact provenance ' + name)
        _integer(self.provenance.get('step'), 'artifact provenance step', 0, 2 ** 53 - 1)

    def descriptor(self):
        return dict(schema_version=1, artifact_id=self.artifact_id, role=self.role,
                    modality=self.modality, media_type=self.media_type, sha256=self.sha256,
                    size_bytes=self.size_bytes, provenance=_load(self._provenance_json),
                    metadata=_load(self._metadata_json))


def _map_worker(rank, world_size, descriptor):
    reference = descriptor['reference']
    module_name, name = reference.split(':')
    # Trusted import occurs only inside the supervised worker.
    module = importlib.import_module(module_name)
    path = inspect.getsourcefile(module)
    if path is None or hashlib.sha256(Path(path).read_bytes()).hexdigest() != descriptor['source_digest']:
        raise ValueError('Custom map source digest changed; create a new map revision')
    function = getattr(module, name)
    if not inspect.isfunction(function):
        raise ValueError('Custom map must resolve to a module-level function')
    return function, descriptor['config']


def _map_command(state, operation, payload):
    if operation != 'map':
        raise ValueError('Unknown map operation')
    function, config = state
    output = []
    result = function(payload, **config)
    if result is not None:
        for item in result:
            output.append(item)
            if len(output) > MAX_EMISSIONS or len(_json(output)) > 32768:
                raise ValueError('Map emissions exceed bounded output budget')
    return _load(_json(output))


def _builtin(event):
    return [([metric, event['attempt_id'], event['step']], value)
            for metric, value in event.get('metrics', {}).items()]


def _definitions(root, event):
    if not event.get('metrics') and not event.get('catalog'):
        return {}
    from .metrics import read_catalog
    revision = _hash(event.get('catalog'), 'event catalog')
    catalog = read_catalog(root, revision)
    entries = catalog.get('metrics')
    if not isinstance(entries, dict) or len(entries) > MAX_KEYS:
        raise ValueError('Invalid or oversized metric catalog')
    return {metric: _hash(item['definition_hash'], 'metric definition_hash')
            for metric, item in entries.items()}


def _emissions(event, output, revision, definitions):
    if not isinstance(output, (list, tuple)) or len(output) > MAX_EMISSIONS:
        raise ValueError('Map emitted too many values')
    if not output:
        return []
    result = []
    run_id = event['run_id']
    stream_id = event.get('stream_id', 'training')
    attempt_id = event['attempt_id']
    sequence = event['sequence']
    if (_SIMPLE_JSON_STR(run_id) and _SIMPLE_JSON_STR(stream_id)
            and _SIMPLE_JSON_STR(attempt_id)):
        id_prefix = f'["{revision}",["{run_id}","{stream_id}","{attempt_id}",{sequence}],'.encode('ascii')
    else:
        source_id = [run_id, stream_id, attempt_id, sequence]
        id_prefix = _json([revision, source_id])[:-1] + b','
    base_sha = hashlib.sha256(id_prefix)
    for index, pair in enumerate(output):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError('Map emissions must be (key, value) pairs')
        key, value = pair
        if not isinstance(key, (tuple, list)) or len(key) != 3:
            raise ValueError('Map key must be [metric_id, attempt_id, step]')
        metric, attempt, step = key
        _text(metric, 'metric_id', 256)
        _text(attempt, 'attempt_id')
        _integer(step, 'mapped step', 0, _MAX_SAFE_INT)
        if attempt != attempt_id:
            raise ValueError('Map cannot change the source attempt partition')
        if metric not in definitions:
            raise ValueError(f'Mapped metric {metric!r} is absent from the source catalog')
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('V1 mapped values must be finite scalars')
        if len(metric) + len(attempt) > 160 and len(_json(key)) > MAX_KEY_BYTES:
            raise ValueError('Map key exceeds byte budget')
        h = base_sha.copy()
        h.update(_INDEX_SUFFIXES[index])
        result.append({'id': h.hexdigest(), 'key': list(key),
                       'definition_hash': definitions[metric], 'value': value})
    return result


def _validate_source(source):
    if not isinstance(source, dict) or set(source) != {'run_id', 'stream_id', 'stream_generation', 'attempt_id', 'sequence'}:
        raise ValueError('Invalid projection source identity')
    for name in ('run_id', 'stream_id', 'stream_generation', 'attempt_id'):
        _text(source[name], name)
    _integer(source['sequence'], 'source sequence', 1, 2 ** 63 - 1)


def _source_contiguous(source, previous):
    if previous is None:
        if source['sequence'] != 1:
            raise ValueError('Projection must begin at source sequence 1')
        return
    if (source['run_id'] != previous['run_id']
            or source['stream_id'] != previous['stream_id']
            or source['stream_generation'] != previous['stream_generation']):
        raise ValueError('Projection source stream identity changed')
    expected = previous['sequence'] + 1 if source['attempt_id'] == previous['attempt_id'] else 1
    if source['sequence'] != expected:
        raise ValueError('Projection source sequence is not contiguous')


def _frame_unchecked(row, revision, previous, *, _valid_hashes=None, _source_offset_out=None):
    if type(row) is not dict:
        raise ValueError('Corrupt projection frame identity or sequence')
    schema_version = row.get('schema_version')
    proj_seq = row.get('projection_sequence')
    if (type(schema_version) is not int or schema_version != 1
            or row.get('map_revision') != revision
            or type(proj_seq) is not int or proj_seq != previous + 1):
        raise ValueError('Corrupt projection frame identity or sequence')
    source_cursor = row.get('source_cursor')
    if type(source_cursor) is not str or not 1 <= len(source_cursor) <= 4096:
        raise ValueError('source_cursor must have 1..4096 characters')
    source = row.get('source')
    if type(source) is not dict or len(source) != 5:
        raise ValueError('Corrupt projection source')
    run_id = source['run_id']
    stream_id = source['stream_id']
    stream_generation = source['stream_generation']
    attempt_id = source['attempt_id']
    seq = source['sequence']
    if (type(run_id) is not str or not 1 <= len(run_id) <= 128
            or type(stream_id) is not str or not 1 <= len(stream_id) <= 128
            or type(stream_generation) is not str or not 1 <= len(stream_generation) <= 128
            or type(attempt_id) is not str or not 1 <= len(attempt_id) <= 128):
        raise ValueError('Corrupt projection source')
    if type(seq) is not int or not 1 <= seq <= _MAX_SEQ_INT:
        raise ValueError('source sequence must be an integer in 1..9223372036854775807')
    saved_source = _decode_raw_json(_b64decode_urlsafe(source_cursor))
    if type(saved_source) is not dict:
        raise ValueError('Source cursor does not match projection document identity')
    last = saved_source.get('last')
    if (type(last) is not dict or len(last) != 3
            or last.get('run_id') != run_id
            or last.get('attempt_id') != attempt_id
            or type(last.get('sequence')) is not int
            or last['sequence'] != seq):
        raise ValueError('Source cursor does not match projection document identity')
    # Fast-path finite check for standard 6-key source cursors (no floats).
    f_id = saved_source.get('file')
    saved_offset = saved_source.get('offset')
    if not (len(saved_source) == 6
            and type(saved_offset) is int
            and type(saved_source.get('version')) is int
            and type(saved_source.get('anchor')) is str
            and type(saved_source.get('location')) is str
            and (f_id is None or (type(f_id) is list and len(f_id) == 2
                                  and type(f_id[0]) is int and type(f_id[1]) is int))):
        _assert_finite(saved_source)
    if _source_offset_out is not None:
        if type(saved_offset) is not int or saved_offset < 0:
            raise ValueError('Invalid stream offset')
        _source_offset_out.append(saved_offset)
    if previous == 0 and seq != 1:
        raise ValueError('Projection must begin at the first source event')
    emissions = row.get('emissions')
    if type(emissions) is not list or len(emissions) > MAX_EMISSIONS:
        raise ValueError('Corrupt projection emissions')
    if len(row) != 6:
        _assert_finite(row)
    if emissions:
        if (_SIMPLE_JSON_STR(run_id) and _SIMPLE_JSON_STR(stream_id)
                and _SIMPLE_JSON_STR(attempt_id)):
            id_prefix = f'["{revision}",["{run_id}","{stream_id}","{attempt_id}",{seq}],'.encode('ascii')
        else:
            id_prefix = _json([revision, [run_id, stream_id, attempt_id, seq]])[:-1] + b','
        base_sha = hashlib.sha256(id_prefix)
        definitions = {}
        for index, item in enumerate(emissions):
            if type(item) is not dict or len(item) != 4:
                raise ValueError('Corrupt projection emission')
            item_id = item['id']
            key = item['key']
            definition = item['definition_hash']
            value = item['value']
            if type(key) is not list or len(key) != 3:
                raise ValueError('Corrupt projection emission key')
            metric, attempt, step = key
            if type(metric) is not str or not 1 <= len(metric) <= 256:
                raise ValueError('Corrupt projection emission metric')
            if attempt != attempt_id:
                raise ValueError('Map cannot change the source attempt partition')
            if type(step) is not int or not 0 <= step <= _MAX_SAFE_INT:
                raise ValueError('mapped step must be an integer in 0..9007199254740991')
            vt = type(value)
            if (vt is not float and vt is not int) or not math.isfinite(value):
                raise ValueError('V1 mapped values must be finite scalars')
            if _valid_hashes is None or definition not in _valid_hashes:
                if type(definition) is not str or not _HEX_MATCH(definition):
                    raise ValueError('definition_hash must be a lowercase SHA256 digest')
                if _valid_hashes is not None and len(_valid_hashes) < 4096:
                    _valid_hashes.add(definition)
            prev_def = definitions.get(metric)
            if prev_def is None:
                definitions[metric] = definition
            elif prev_def != definition:
                raise ValueError('Corrupt projection emission definition_hash')
            if len(metric) + len(attempt) > 160 and len(_json(key)) > MAX_KEY_BYTES:
                raise ValueError('Map key exceeds byte budget')
            h = base_sha.copy()
            h.update(_INDEX_SUFFIXES[index])
            if type(item_id) is not str or item_id != h.hexdigest():
                raise ValueError('Corrupt projection emission identity')
    return row


def _frame(row, revision, previous, *, _valid_hashes=None, _source_offset_out=None):
    try:
        return _frame_unchecked(row, revision, previous, _valid_hashes=_valid_hashes,
                                _source_offset_out=_source_offset_out)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError) as exc:
        raise ValueError(f'Corrupt projection frame: {exc}') from exc


def _metadata(directory, revision, _open_file=None):
    path = directory / 'projection.json'
    value = read_bounded_json(path, max_bytes=MAX_FRAME_BYTES, open_file=_open_file)
    if (not isinstance(value, dict) or type(value.get('schema_version')) is not int
            or value['schema_version'] != 1 or value.get('map_revision') != revision
            or not isinstance(value.get('map'), dict) or _digest(value['map']) != revision
            or not isinstance(value.get('generation'), str)
            or not re.fullmatch('[0-9a-f]{32}', value['generation'])):
        raise ValueError('Invalid projection metadata identity')
    return value


class Projector:
    """Owned, sequential projection service; open explicitly outside HTTP handlers.

    The lock and optional supervised worker live for this context. ``project``
    advances at most limit source documents; each newline commits emissions and
    its source cursor together. Restart validates only the bounded final frame and repairs only
    an incomplete tail. Complete corrupt rows fail. No source log is modified.
    Custom worker total lifetime is bounded by total_timeout (restart explicitly).
    """
    def __init__(self, run_dir, spec=None, *, timeout=5.0, total_timeout=300.0,
                 allow_device_change=False):
        self.root = Path(run_dir).resolve()
        self.spec = spec or MapSpec()
        self.descriptor = self.spec.descriptor()
        self.revision = _digest(self.descriptor)
        self.directory = self.root / 'views' / self.revision
        self.path = self.directory / 'contributions.jsonl'
        self.timeout, self.total_timeout = timeout, total_timeout
        self.allow_device_change = allow_device_change
        self._stack = self._service = None
        self.cursor = None
        self.sequence = 0
        self.source = None
        self._failed = False
        self._catalogs = OrderedDict()

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError('Projector is already open')
        if not self.root.is_dir():
            raise ValueError('Run directory does not exist')
        self.directory.mkdir(parents=True, exist_ok=True)
        stack = ExitStack()
        try:
            stack.enter_context(run_lock(self.directory))
            metadata_path = self.directory / 'projection.json'
            if metadata_path.exists():
                metadata = _metadata(self.directory, self.revision)
                if metadata.get('map') != self.descriptor:
                    raise ValueError('Projection map descriptor changed')
            else:
                if self.path.exists():
                    raise ValueError('Projection log has no identity metadata')
                metadata = {'schema_version': 1, 'map_revision': self.revision,
                            'generation': uuid.uuid4().hex, 'map': self.descriptor}
                atomic_json(metadata_path, metadata)
            self.generation = metadata['generation']
            self.cursor, self.sequence, self._failed, self.source = None, 0, False, None
            self._output = stack.enter_context(self.path.open('a+b'))
            def validate_final(row):
                if not isinstance(row, dict):
                    raise ValueError('Corrupt projection final frame')
                _integer(row.get('projection_sequence'), 'projection sequence', 1, 2 ** 63 - 1)
                return _frame(row, self.revision, row['projection_sequence'] - 1)
            row = recover_jsonl_tail(self._output, validate=validate_final,
                                     max_frame_bytes=MAX_FRAME_BYTES)
            if row is not None:
                self.cursor, self.sequence, self.source = row['source_cursor'], row['projection_sequence'], row['source']
            # Validate saved source generation/boundary before appending anything.
            try:
                read_event_page(self.root, self.cursor, limit=1, max_bytes=MAX_FRAME_BYTES)
            except ValueError as exc:
                # Linux can assign a different filesystem device number after
                # reboot/remount. The automatic viewer may rebind that number
                # alone; path, inode, event identity, offset and boundary anchor
                # still have to pass the ordinary reader's validation. Explicit
                # projectors retain the strict replacement policy by default.
                if (not self.allow_device_change or self.cursor is None or
                        str(exc) != 'Stale event cursor: the log was replaced; restart without a cursor'):
                    raise
                saved = _load(base64.urlsafe_b64decode(self.cursor))
                current = (self.root / 'events.jsonl').stat()
                if saved['file'][1] != current.st_ino or saved['file'][0] == current.st_dev:
                    raise
                saved['file'] = [current.st_dev, current.st_ino]
                rebound = base64.urlsafe_b64encode(_json(saved)).decode()
                read_event_page(self.root, rebound, limit=1, max_bytes=MAX_FRAME_BYTES)
                self.cursor = rebound
            if self.descriptor['reference'] != 'builtin:metrics':
                from .cpu_worker_service import CPUWorkerService
                self._service = stack.enter_context(CPUWorkerService(_map_worker, _map_command,
                    args=(self.descriptor,), run_id='projection', attempt_id=self.revision,
                    world_size=1, initialize_process_group=False, startup_timeout=self.timeout,
                    command_timeout=self.timeout, collective_timeout=self.timeout,
                    total_timeout=self.total_timeout))
            self._stack = stack
            return self
        except BaseException:
            stack.close()
            self._service = None
            raise

    def project(self, *, limit=100):
        if self._failed:
            raise RuntimeError('Projection failed; close and reopen to validate committed progress')
        try:
            return self._project(limit=limit)
        except BaseException:
            self._failed = True
            raise

    def _project(self, *, limit):
        if self._stack is None:
            raise RuntimeError('Projector must be used as a context manager')
        _integer(limit, 'limit', 1, 10000)
        return self._process_page(limit, lambda row: append_jsonl_frame(
            self._output, row, max_frame_bytes=MAX_FRAME_BYTES))

    def _process_page(self, limit, consume):
        """Advance only after the caller has committed or verified the frame."""
        page = read_event_page(self.root, self.cursor, limit=limit,
                               max_bytes=1048576, include_cursors=True)
        emitted = 0
        for event, source_cursor in zip(page['events'], page['event_cursors']):
            source = {key: event.get(key, 'training' if key == 'stream_id' else event['run_id'])
                      for key in ('run_id', 'stream_id', 'stream_generation', 'attempt_id', 'sequence')}
            _source_contiguous(source, self.source)
            revision = event.get('catalog')
            if revision not in self._catalogs:
                self._catalogs[revision] = _definitions(self.root, event)
                if len(self._catalogs) > 16:
                    self._catalogs.popitem(last=False)
            definitions = self._catalogs[revision]
            if self._service is None:
                output = _builtin(event)
            else:
                output = self._service.command('map', event)['results'][0]
            row = {'schema_version': 1, 'map_revision': self.revision,
                   'projection_sequence': self.sequence + 1, 'source_cursor': source_cursor,
                   'source': source,
                   'emissions': _emissions(event, output, self.revision, definitions)}
            consume(row)
            self.cursor, self.sequence, self.source = source_cursor, row['projection_sequence'], source
            emitted += 1
        return {'documents': emitted, 'source_cursor': self.cursor, 'has_more': page['has_more'],
                'partial_tail': page['partial_tail'], 'projection_sequence': self.sequence}

    def __exit__(self, *exc):
        stack, self._stack = self._stack, None
        self._service = None
        return stack.__exit__(*exc)


def verify_builtin_projection(run_dir, run_id):
    """Replay the built-in map read-only, checking every cached byte against its source.

    Do not enter the projector context. It would open the log for append, repair
    any incomplete tail and acquire the lock already held by the pruning caller.
    """
    replay = Projector(run_dir)
    metadata = _metadata(replay.directory, replay.revision)
    if (metadata['map'] != replay.descriptor
            or set(metadata) != {'schema_version', 'generation', 'map', 'map_revision'}):
        raise ValueError('Unexpected projection metadata')
    with replay.path.open('rb') as cached:
        def compare(row):
            if not cached.peek(1):
                return  # The cache can stop partway through the last event page.
            if (row['source']['run_id'] != run_id
                    or cached.readline(MAX_FRAME_BYTES) != _json(row) + b'\n'):
                raise ValueError('Cached metrics differ from the source event stream')

        while cached.peek(1):
            if not replay._process_page(512, compare)['documents']:
                raise ValueError('Cached metrics extend beyond the available event history')


def _cursor(state):
    source = state.get('source')
    if (len(state) == 7 and type(state.get('offset')) is int
            and type(state.get('sequence')) is int and state.get('version') == 1):
        anchor = state['anchor']
        generation = state['generation']
        map_rev = state['map_revision']
        if source is None:
            raw = (
                f'{{"anchor":"{anchor}","generation":"{generation}",'
                f'"map_revision":"{map_rev}","offset":{state["offset"]},'
                f'"sequence":{state["sequence"]},"source":null,"version":1}}'
            ).encode('ascii')
            return base64.urlsafe_b64encode(raw).decode('ascii')
        if (type(source) is dict and len(source) == 5
                and _SIMPLE_JSON_STR(source['attempt_id'])
                and _SIMPLE_JSON_STR(source['run_id'])
                and _SIMPLE_JSON_STR(source['stream_generation'])
                and _SIMPLE_JSON_STR(source['stream_id'])):
            raw = (
                f'{{"anchor":"{anchor}","generation":"{generation}",'
                f'"map_revision":"{map_rev}","offset":{state["offset"]},'
                f'"sequence":{state["sequence"]},"source":'
                f'{{"attempt_id":"{source["attempt_id"]}","run_id":"{source["run_id"]}",'
                f'"sequence":{source["sequence"]},"stream_generation":"{source["stream_generation"]}",'
                f'"stream_id":"{source["stream_id"]}"}},"version":1}}'
            ).encode('ascii')
            return base64.urlsafe_b64encode(raw).decode('ascii')
    return base64.urlsafe_b64encode(_COMPACT_ENCODER.encode(state).encode('ascii')).decode('ascii')


def read_projection_page(run_dir, map_revision, cursor=None, *, limit=100, max_bytes=1048576,
                         include_cursors=True, _open_file=None, _source_offsets_out=None):
    """Read unchanged complete frames with an end cursor for each frame.

    Cursors bind revision, generation, offset, sequence and boundary digest; they
    contain no local path/inode, so faithfully copied projections retain cursors.
    Missing projections are explicit errors; this function never runs a mapper.
    """
    _hash(map_revision, 'map_revision')
    _integer(limit, 'limit', 1, 10000)
    _integer(max_bytes, 'max_bytes', 1, 16 * 1048576)
    if type(include_cursors) is not bool:
        raise ValueError('include_cursors must be a boolean')
    directory = Path(run_dir) / 'views' / map_revision
    metadata = _metadata(directory, map_revision, _open_file)
    state = {'version': 1, 'map_revision': map_revision, 'generation': metadata['generation'],
             'offset': 0, 'sequence': 0, 'anchor': hashlib.sha256(b'').hexdigest(), 'source': None}
    if cursor is not None:
        try:
            if not isinstance(cursor, str) or len(cursor) > 4096:
                raise ValueError('Invalid projection cursor size')
            saved = _load(_b64decode_urlsafe(cursor))
            if set(saved) != set(state) or any(saved[k] != state[k] for k in ('version', 'map_revision', 'generation')):
                raise ValueError('Projection cursor revision/generation mismatch')
            _integer(saved['offset'], 'cursor offset', 0, _MAX_SEQ_INT)
            _integer(saved['sequence'], 'cursor sequence', 0, _MAX_SEQ_INT)
            _hash(saved['anchor'], 'cursor anchor')
            if (saved['sequence'] == 0) != (saved['source'] is None):
                raise ValueError('Invalid cursor source identity')
            if saved['source'] is not None:
                _validate_source(saved['source'])
            state = saved
        except (ValueError, TypeError, UnicodeError, KeyError) as exc:
            raise ValueError(f'Invalid projection cursor: {exc}') from exc
    valid_hashes = set()

    def consume(raw, saved):
        try:
            decoded = _decode_raw_json(raw)
        except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
            raise ValueError(f'Corrupt projection frame: {exc}') from exc
        row = _frame(decoded, map_revision, saved['sequence'], _valid_hashes=valid_hashes,
                     _source_offset_out=_source_offsets_out)
        _source_contiguous(row['source'], saved['source'])
        return row, {'sequence': row['projection_sequence'], 'source': row['source']}

    page = read_jsonl_page(directory / 'contributions.jsonl', state,
        consume=consume, encode=_cursor, limit=limit, max_bytes=max_bytes,
        include_cursors=include_cursors, open_file=_open_file, bind_file=False,
        allow_missing=False, max_frame_bytes=MAX_FRAME_BYTES, label='projection')
    return dict(frames=page['documents'], frame_cursors=page['document_cursors'],
                **{key: page[key] for key in ('cursor', 'has_more', 'partial_tail')})
