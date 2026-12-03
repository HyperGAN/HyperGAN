"""Bounded, torch-free forward event pages with opaque reconnect cursors.

Cursors are continuation markers, not credentials. Logs are append-only: replacing,
truncating or changing the consumed boundary requires restarting without a cursor.
"""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re

_MAX_BYTES = 16 * 1024 * 1024
_ANCHOR_BYTES = 256
_MAX_SEQ_INT = 2 ** 63 - 1
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_HEX_MATCH = _HEX.fullmatch
_COMPACT_ENCODER = json.JSONEncoder(sort_keys=True, separators=(',', ':'), allow_nan=False)


def _reject_json_constant(value):
    raise ValueError(f'Nonfinite JSON constant: {value}')


_FAST_DECODER = json.JSONDecoder(parse_constant=_reject_json_constant)


def _assert_finite(value):
    t = type(value)
    if t is float:
        if not math.isfinite(value):
            raise ValueError(f'Nonfinite JSON float: {value}')
    elif t is dict:
        for child in value.values():
            ct = type(child)
            if ct is float:
                if not math.isfinite(child):
                    raise ValueError(f'Nonfinite JSON float: {child}')
            elif ct is dict or ct is list:
                _assert_finite(child)
    elif t is list:
        for child in value:
            ct = type(child)
            if ct is float:
                if not math.isfinite(child):
                    raise ValueError(f'Nonfinite JSON float: {child}')
            elif ct is dict or ct is list:
                _assert_finite(child)


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def _identity(stat):
    return [stat.st_dev, stat.st_ino]


def _decode_cursor(cursor, location):
    try:
        if not isinstance(cursor, str) or not 1 <= len(cursor) <= 4096:
            raise ValueError('cursor must be a nonempty string of at most 4096 characters')
        raw = base64.b64decode(cursor.encode('ascii'), altchars=b'-_', validate=True)
        state = json.loads(raw)
        if not isinstance(state, dict) or set(state) != {'version', 'location', 'file', 'offset', 'anchor', 'last'}:
            raise ValueError('invalid cursor fields')
        if type(state['version']) is not int or state['version'] != 1:
            raise ValueError('unsupported cursor version')
        if state['location'] != location:
            raise ValueError('cursor belongs to a different run directory')
        _integer(state['offset'], 'cursor offset', 0, 2 ** 63 - 1)
        if not isinstance(state['anchor'], str) or not _HEX.fullmatch(state['anchor']):
            raise ValueError('invalid cursor anchor')
        identity = state['file']
        if identity is not None and (not isinstance(identity, list) or len(identity) != 2 or any(type(x) is not int or x < 0 for x in identity)):
            raise ValueError('invalid cursor file identity')
        last = state['last']
        if state['offset'] == 0:
            if last is not None or state['anchor'] != _hash(b''):
                raise ValueError('invalid initial cursor')
        else:
            if identity is None or not isinstance(last, dict) or set(last) != {'run_id', 'attempt_id', 'sequence'}:
                raise ValueError('invalid cursor event identity')
            _event_identity(last)
        return state
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        raise ValueError(f'Invalid event cursor: {exc}') from exc


def _portable_cursor(cursor, identity, location):
    """Translate a public stream marker to the private reader's validated state."""
    try:
        if not isinstance(cursor, str) or not 1 <= len(cursor) <= 4096:
            raise ValueError('invalid cursor size')
        value = json.loads(base64.b64decode(cursor.encode('ascii'), altchars=b'-_', validate=True))
        if not isinstance(value, dict) or set(value) != {'version', 'run_id', 'stream_id', 'stream_generation', 'offset', 'anchor', 'last'}:
            raise ValueError('invalid public cursor fields')
        if any(value[key] != identity[key] for key in identity):
            raise ValueError('cursor belongs to a different run, stream or generation')
        private = {key: value[key] for key in ('version', 'offset', 'anchor', 'last')}
        private.update(location=location, file=[0, 0] if value['offset'] else None)
        state = _decode_cursor(_encode_cursor(private), location)
        if state['last'] is not None and state['last']['run_id'] != identity['run_id']:
            raise ValueError('cursor last event belongs to a different run')
        state['file'] = None  # file identities are local and never constrain public replay
        return state
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        raise ValueError(f'Invalid public event cursor: {exc}') from exc


def _encode_cursor(state):
    return base64.urlsafe_b64encode(_COMPACT_ENCODER.encode(state).encode('utf-8')).decode('ascii')


def _event_identity(row):
    for key in ('run_id', 'attempt_id'):
        val = row.get(key)
        if type(val) is not str or not 1 <= len(val) <= 128:
            raise ValueError(f'event {key} must be a nonempty string of at most 128 characters')
    seq = row.get('sequence')
    if type(seq) is not int or not 1 <= seq <= _MAX_SEQ_INT:
        raise ValueError(f'event sequence must be an integer between 1 and {_MAX_SEQ_INT}')


def _event(line, previous, *, _valid_catalogs=None):
    try:
        text = line.decode('utf-8') if isinstance(line, (bytes, bytearray, memoryview)) else line
        row = _FAST_DECODER.decode(text)
        if type(row) is not dict:
            raise ValueError('unsupported event schema')
        schema_version = row.get('schema_version')
        if type(schema_version) is not int or (schema_version != 1 and schema_version != 2):
            raise ValueError('unsupported event schema')
        metrics = row.get('metrics') if 'metrics' in row else None
        for k, v in row.items():
            if k == 'metrics' and metrics is not None:
                continue
            vt = type(v)
            if vt is float:
                if not math.isfinite(v):
                    raise ValueError(f'Nonfinite JSON float: {v}')
            elif vt is dict or vt is list:
                _assert_finite(v)
        if schema_version == 2:
            sid = row.get('stream_id')
            if type(sid) is not str or not 1 <= len(sid) <= 128:
                raise ValueError('event stream_id must be a nonempty string of at most 128 characters')
            sgen = row.get('stream_generation')
            if type(sgen) is not str or not 1 <= len(sgen) <= 128:
                raise ValueError('event stream_generation must be a nonempty string of at most 128 characters')
            cat = row.get('catalog')
            if _valid_catalogs is None or cat not in _valid_catalogs:
                if type(cat) is not str or not _HEX_MATCH(cat):
                    raise ValueError('event catalog must be a lowercase SHA256 digest')
                if _valid_catalogs is not None and len(_valid_catalogs) < 256:
                    _valid_catalogs.add(cat)
            if 'metrics' in row:
                if type(metrics) is not dict:
                    raise ValueError('event metrics must map IDs to finite scalar numbers')
                for mk, mv in metrics.items():
                    mt = type(mv)
                    if (type(mk) is not str or not 1 <= len(mk) <= 256
                            or (mt is not float and mt is not int) or not math.isfinite(mv)):
                        raise ValueError('event metrics must map IDs to finite scalar numbers')
            if 'measurement_status' in row and type(row['measurement_status']) is not dict:
                raise ValueError('measurement_status must be an object')
        elif 'metrics' in row and metrics is not None:
            _assert_finite(metrics)
        run_id = row.get('run_id')
        attempt_id = row.get('attempt_id')
        seq = row.get('sequence')
        if type(run_id) is not str or not 1 <= len(run_id) <= 128:
            raise ValueError('event run_id must be a nonempty string of at most 128 characters')
        if type(attempt_id) is not str or not 1 <= len(attempt_id) <= 128:
            raise ValueError('event attempt_id must be a nonempty string of at most 128 characters')
        if type(seq) is not int or not 1 <= seq <= _MAX_SEQ_INT:
            raise ValueError(f'event sequence must be an integer between 1 and {_MAX_SEQ_INT}')
        step = row.get('step')
        if type(step) is not int or not 0 <= step <= _MAX_SEQ_INT:
            raise ValueError(f'event step must be an integer between 0 and {_MAX_SEQ_INT}')
        ev_name = row.get('event')
        if type(ev_name) is not str or not ev_name:
            raise ValueError('event name must be a nonempty string')
        if previous is None:
            if seq != 1:
                raise ValueError('the first event must start an attempt at sequence 1')
        elif run_id != previous['run_id']:
            raise ValueError('run identity changed within the event log')
        elif attempt_id == previous['attempt_id']:
            if seq != previous['sequence'] + 1:
                raise ValueError('event sequence is not contiguous within the attempt')
        elif seq != 1:
            raise ValueError('a new attempt must start at sequence 1')
        return row
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError) as exc:
        raise ValueError(f'Corrupt complete event row: {exc}') from exc


def read_event_page(run_dir, cursor=None, *, limit=100, max_bytes=1048576, include_cursors=False, _open_file=None, _stream_identity=None):
    """Read forward from a cursor (or the beginning), preserving incomplete tails.

    Returns events, cursor, has_more and partial_tail. A page reads at most
    max_bytes plus a fixed 256-byte boundary anchor. An event exceeding the byte
    budget raises when it is next; increase max_bytes, up to 16 MiB. Complete
    corrupt rows fail visibly. A trailing unfinished row never advances a cursor.
    Cursors are local to this directory and file generation; attempts may change.
    Internal HTTP callers may supply _stream_identity (run_id, stream_id,
    stream_generation) for portable public cursors. This mode additionally reads
    one bounded first row to verify the source generation on every page.
    """
    _integer(limit, 'limit', 1, 10000)
    _integer(max_bytes, 'max_bytes', 1, _MAX_BYTES)
    if type(include_cursors) is not bool:
        raise ValueError('include_cursors must be a boolean')
    root = Path(run_dir).resolve()
    if not root.is_dir():
        raise ValueError(f'Run directory does not exist: {root}')
    location = _hash(os.fsencode(root))
    if _stream_identity is not None:
        if (not isinstance(_stream_identity, dict) or set(_stream_identity) != {'run_id', 'stream_id', 'stream_generation'}
                or any(not isinstance(value, str) or not 1 <= len(value) <= 128 for value in _stream_identity.values())):
            raise ValueError('Invalid public stream identity')
    def encode(value):
        if _stream_identity is None:
            return _encode_cursor(value)
        return _encode_cursor({**_stream_identity, **{key: value[key] for key in ('version', 'offset', 'anchor', 'last')}})
    state = ((_portable_cursor(cursor, _stream_identity, location) if _stream_identity else _decode_cursor(cursor, location))
             if cursor is not None else {
        'version': 1, 'location': location, 'file': None, 'offset': 0,
        'anchor': _hash(b''), 'last': None,
    })
    from foldlitedb.streams import read_jsonl_page

    def validate_stream(row):
        if _stream_identity is not None and any(row.get(key) != value for key, value in _stream_identity.items()):
            raise ValueError('Source document run/stream/generation differs from its registration')
        return row

    valid_catalogs = set()

    def consume(raw, saved):
        row = validate_stream(_event(raw, saved['last'], _valid_catalogs=valid_catalogs))
        return row, {'last': {'run_id': row['run_id'], 'attempt_id': row['attempt_id'], 'sequence': row['sequence']}}

    page = read_jsonl_page(root / 'events.jsonl', state, consume=consume, encode=encode,
        limit=limit, max_bytes=max_bytes, include_cursors=include_cursors,
        open_file=_open_file, label='event',
        first_document=(lambda raw: validate_stream(_event(raw, None))) if _stream_identity else None)
    result = {key: page[key] for key in ('cursor', 'has_more', 'partial_tail')}
    result['events'] = page['documents']
    if include_cursors:
        result['event_cursors'] = page['document_cursors']
    return result
