"""Server-side adaptive frame-rate SSE streaming, control-only mode, and burst resilience tests."""
from __future__ import annotations

import asyncio
import json
import socket
import time

import httpx
import pytest
from starlette.testclient import TestClient

from hypergan.event_views import MapSpec, Projector
from hypergan.metrics import digest
from hypergan.metrics_reducer import Reducer
from hypergan.run_state import atomic_json
from hypergan.stream_cadence import AdaptiveStreamPacer
from hypergan.web_server import create_app
from hypergan.web_service import ObservationService, _ControlSubscriber
from hypergan.web_session import LocalSession


def _make_run(root, initial_steps=5, *, extra_metrics=('loss/d_total', 'critic/margin')):
    root.mkdir(parents=True, exist_ok=True)
    metrics_defs = {}
    for mid in ('loss/g_total', *extra_metrics):
        desc = {'kind': 'scalar', 'source': mid, 'label': mid}
        desc['definition_hash'] = digest(desc)
        metrics_defs[mid] = desc
    catalog = {'schema_version': 1, 'metrics': metrics_defs}
    revision = digest(catalog)
    atomic_json(root / 'metrics' / f'catalog-{revision}.json', catalog)
    manifest = {
        'schema_version': 1,
        'run_id': 'run',
        'attempt_id': 'a',
        'steps': initial_steps,
        'status': 'running',
        'metrics_catalog': revision,
    }
    atomic_json(root / 'manifest.json', manifest)
    _append_event(root, 1, 0, event='start')
    for step in range(1, initial_steps + 1):
        _append_event(root, step + 1, step, metrics={mid: float(step) for mid in metrics_defs})
    with Projector(root) as projector:
        projector.project(limit=10000)
    return manifest


def _append_event(root, sequence, step, *, event='train', metrics=None):
    manifest = json.loads((root / 'manifest.json').read_bytes())
    row = {
        'schema_version': 2,
        'run_id': 'run',
        'attempt_id': 'a',
        'stream_id': 'training',
        'stream_generation': 'run',
        'sequence': sequence,
        'step': step,
        'event': event,
        'catalog': manifest['metrics_catalog'],
    }
    if event in ('start', 'resume'):
        row.update(parent_attempt_id=None, restored_step=0)
    else:
        row['metrics'] = {} if metrics is None else dict(metrics)
    with (root / 'events.jsonl').open('ab') as handle:
        handle.write(json.dumps(row).encode() + b'\n')


def _parse_sse(raw: bytes) -> tuple[str, dict]:
    text = raw.decode('utf-8')
    event_name = None
    data = None
    for line in text.splitlines():
        if line.startswith('event: '):
            event_name = line[7:]
        elif line.startswith('data: '):
            data = json.loads(line[6:])
    assert event_name is not None and data is not None, text
    return event_name, data


async def _wait_caught_up(service, expected_seq: int | None = None):
    stream_id = 'projection:' + MapSpec().revision
    for _ in range(500):
        stream = service.streams.get(stream_id)
        if stream is not None and stream.caught_up and (expected_seq is None or stream.sequence >= expected_seq):
            return stream
        await asyncio.sleep(0.01)
    raise AssertionError('projection stream did not catch up')


def test_control_only_mode_suppresses_frames_and_coalesces_heartbeats(tmp_path):
    _make_run(tmp_path, initial_steps=5)

    async def scenario():
        # Unit check on _ControlSubscriber coalescing vs non-droppable ordering.
        ctrl = _ControlSubscriber('*')
        assert not ctrl.accepts('projection:' + MapSpec().revision)
        for i in range(50):
            ctrl.offer('heartbeat', {'run': {'steps': i}})
        ctrl.offer('stream_added', {'stream_id': 'evaluation:' + 'e' * 32})
        ctrl.offer('metadata', {'revision': 'rev-1'})
        ctrl.offer('frame', {'should': 'be ignored'})
        items = []
        while (item := ctrl.pop_nowait()) is not None:
            items.append(_parse_sse(item))
        names = [name for name, _ in items]
        assert names == ['stream_added', 'metadata', 'heartbeat']
        assert items[-1][1]['run']['steps'] == 49

        service = await ObservationService(tmp_path, poll_seconds=0.01).start()
        try:
            stream_id = 'projection:' + MapSpec().revision
            await _wait_caught_up(service, expected_seq=6)
            iterator = service.events(stream_id, frames=False)
            first_name, first_data = _parse_sse(await asyncio.wait_for(anext(iterator), 3))
            assert first_name == 'ready'
            assert stream_id in first_data['streams']

            # Append 400 burst frames (would overflow raw Subscriber(256) if pushed!).
            for i in range(400):
                _append_event(tmp_path, 7 + i, 6 + i, metrics={'loss/g_total': float(6 + i)} if i % 5 == 0 else {})
            with Projector(tmp_path) as projector:
                projector.project(limit=10000)
            await _wait_caught_up(service, expected_seq=406)

            # Deliver a critical stream_added event and verify ZERO frames and ZERO gaps arrived.
            service.notify('stream_added', {'stream_id': 'evaluation:' + '1' * 32})
            seen = []
            for _ in range(10):
                name, payload = _parse_sse(await asyncio.wait_for(anext(iterator), 3))
                seen.append((name, payload))
                if name == 'stream_added':
                    break
            assert all(name not in ('frame', 'frame_batch', 'gap') for name, _ in seen)
            assert any(name == 'stream_added' for name, _ in seen)
            await iterator.aclose()
        finally:
            await service.close()

    asyncio.run(scenario())


def test_adaptive_framed_stream_survives_1000_frame_burst_with_exact_envelope_parity(tmp_path, monkeypatch):
    _make_run(tmp_path, initial_steps=5)
    stream_id = 'projection:' + MapSpec().revision

    async def scenario():
        service = await ObservationService(tmp_path, poll_seconds=0.01).start()
        try:
            await _wait_caught_up(service, expected_seq=6)
            job = service.bootstrap(MapSpec().revision, series=['loss/g_total'], bucket_steps=50)
            await job.task
            assert job.error is None
            initial = job.result

            # Live framed streaming MUST NEVER run Reducer.add on the server.
            monkeypatch.setattr(Reducer, 'add', lambda *args, **kwargs: pytest.fail('live server reduction'))

            iterator = service.events(
                stream_id,
                cursor=initial['cursor'],
                framing='adaptive',
                series=['loss/g_total'],
                target_fps=10.0,
            )
            ready_name, _ = _parse_sse(await asyncio.wait_for(anext(iterator), 3))
            assert ready_name == 'ready'

            # Blast 1,000 rapid frames (80% empty cadence + 20% 3-metric sampled frames).
            for i in range(1000):
                step = 6 + i
                metrics = (
                    {'loss/g_total': float(step) * 0.5, 'loss/d_total': -float(step), 'critic/margin': 0.4}
                    if i % 5 == 0 else {}
                )
                _append_event(tmp_path, 7 + i, step, metrics=metrics)
            with Projector(tmp_path) as projector:
                projector.project(limit=10000)

            batches = []
            last_seq = initial['projection_sequence']
            deadline = time.monotonic() + 10.0
            while last_seq < 1006 and time.monotonic() < deadline:
                raw = await asyncio.wait_for(anext(iterator), 3)
                name, payload = _parse_sse(raw)
                assert name != 'gap', payload
                if name == 'frame_batch':
                    assert len(raw) <= 131072
                    assert payload['start_sequence'] == last_seq + 1
                    assert payload['end_sequence'] >= payload['start_sequence']
                    # Unselected metrics are filtered out; empty frames collapsed.
                    for frame in payload['frames']:
                        assert frame['emissions']
                        assert all(e['key'][0] == 'loss/g_total' for e in frame['emissions'])
                    assert 'cadence' in payload and payload['cadence']['fps'] >= 1.0
                    batches.append(payload)
                    last_seq = payload['end_sequence']
            assert last_seq == 1006
            # 1,000 raw frames delivered in far fewer batches (collapsed empties + filtered series).
            assert 1 <= len(batches) <= 25
            await iterator.aclose()

            # Mathematical parity check: folding all batched emissions yields exact server bootstrap envelope.
            monkeypatch.undo()
            reducer = Reducer()
            groups = {tuple(g['key']): g['state'] for g in initial['groups']}
            for batch in batches:
                for frame in batch['frames']:
                    for e in frame['emissions']:
                        metric, attempt, step = e['key']
                        gkey = (metric, e['definition_hash'], attempt, step // 50 * 50)
                        old = groups.get(gkey, reducer.identity('envelope/v1'))
                        groups[gkey] = reducer.add(old, [{'value': e['value'], 'position': [step, e['id']]}])

            # Compare against a fresh full bootstrap to step 1005.
            service.jobs.clear()
            final_job = service.bootstrap(MapSpec().revision, series=['loss/g_total'], bucket_steps=50)
            await final_job.task
            assert final_job.error is None
            expected_groups = {tuple(g['key']): g['state'] for g in final_job.result['groups']}
            assert groups == expected_groups
        finally:
            await service.close()

    asyncio.run(scenario())


def test_adaptive_framed_stream_delivers_immediately_when_slow_and_prioritizes_controls(tmp_path):
    _make_run(tmp_path, initial_steps=2)
    stream_id = 'projection:' + MapSpec().revision

    async def scenario():
        service = await ObservationService(tmp_path, poll_seconds=0.01).start()
        try:
            stream = await _wait_caught_up(service, expected_seq=3)
            iterator = service.events(
                stream_id,
                cursor=stream.cursor,
                framing='adaptive',
                series=['loss/g_total'],
                target_fps=2.0,  # 500ms frame interval when busy
            )
            assert _parse_sse(await asyncio.wait_for(anext(iterator), 3))[0] == 'ready'

            # Slow step arrives after idle -> delivers immediately (well under 500ms frame interval).
            t0 = time.monotonic()
            _append_event(tmp_path, 4, 3, metrics={'loss/g_total': 9.5})
            with Projector(tmp_path) as projector:
                projector.project()
            while True:
                name, payload = _parse_sse(await asyncio.wait_for(anext(iterator), 3))
                if name == 'frame_batch':
                    assert payload['end_sequence'] == 4
                    assert payload['frames'][0]['emissions'][0]['value'] == 9.5
                    break
            assert time.monotonic() - t0 < 0.35

            # Critical control event arriving during the coalescing window interrupts immediately!
            t1 = time.monotonic()
            service.notify('stream_added', {'stream_id': 'evaluation:' + 'a' * 32})
            name, payload = _parse_sse(await asyncio.wait_for(anext(iterator), 3))
            assert name == 'stream_added'
            assert time.monotonic() - t1 < 0.2
            await iterator.aclose()
        finally:
            await service.close()

    asyncio.run(scenario())


def test_adaptive_framed_stream_recommends_fresh_bootstrap_when_lag_exceeds_horizon(tmp_path):
    _make_run(tmp_path, initial_steps=2)
    stream_id = 'projection:' + MapSpec().revision

    async def scenario():
        service = await ObservationService(tmp_path, poll_seconds=0.01).start()
        try:
            stream = await _wait_caught_up(service, expected_seq=3)
            start_cursor = stream.cursor
            for i in range(30):
                _append_event(tmp_path, 4 + i, 3 + i, metrics={'loss/g_total': float(3 + i)})
            with Projector(tmp_path) as projector:
                projector.project(limit=1000)
            await _wait_caught_up(service, expected_seq=33)

            iterator = service._framed_events(
                stream_id,
                cursor=start_cursor,
                series={'loss/g_total'},
                max_catchup_lag_frames=10,
                pacer=AdaptiveStreamPacer(target_fps=6.0),
            )
            assert _parse_sse(await asyncio.wait_for(anext(iterator), 3))[0] == 'ready'
            name, payload = _parse_sse(await asyncio.wait_for(anext(iterator), 3))
            assert name == 'gap'
            assert payload['reason'] == 'catchup_bootstrap_recommended'
            assert payload['recover'] == 'request_fresh_bootstrap'
            assert payload['lag_frames'] == 30
            await iterator.aclose()
        finally:
            await service.close()

    asyncio.run(scenario())


def test_stream_http_validation_capabilities_openapi_and_real_asgi_adaptive_stream(tmp_path):
    _make_run(tmp_path, initial_steps=3)
    stream_id = 'projection:' + MapSpec().revision
    session = LocalSession(8129, auth='none')
    app = create_app(tmp_path, session, poll_seconds=0.01)

    with TestClient(app, base_url=session.origin) as client:
        caps = client.get('/api/v1/capabilities').json()
        assert caps['streaming']['control_only'] is True
        assert 'adaptive' in caps['streaming']['framing']

        schema = client.get('/api/v1/openapi.json').json()
        assert 'StreamFrameBatch' in schema['components']['schemas']
        for stream_path in ('/api/v1/stream', '/api/v1/runs/{run_id}/stream'):
            stream_op = schema['paths'][stream_path]['get']
            assert 'frame_batch' in stream_op['x-sse-events']
            params_by_name = {p['name']: p for p in stream_op['parameters']}
            assert {'frames', 'framing', 'series', 'target_fps'} <= set(params_by_name)
            assert params_by_name['series']['required'] is False
        bootstrap_op = schema['paths']['/api/v1/runs/{run_id}/views/{map_revision}/bootstrap']['get']
        bootstrap_params = {p['name']: p for p in bootstrap_op['parameters']}
        assert bootstrap_params['series']['required'] is True

        # Invalid query parameters are rejected as HTTP 400 before streaming begins.
        for bad_params in (
            {'stream_id': stream_id, 'frames': 'maybe'},
            {'stream_id': stream_id, 'framing': 'turbo'},
            {'stream_id': stream_id, 'framing': 'adaptive', 'target_fps': '999'},
            {'stream_id': stream_id, 'framing': 'adaptive', 'target_fps': 'nan'},
            {'stream_id': 'training', 'framing': 'adaptive'},
        ):
            res = client.get('/api/v1/runs/run/stream', params=bad_params)
            assert res.status_code == 400, (bad_params, res.text)

    # Real ASGI HTTP test streaming frame_batch over uvicorn.
    async def asgi_scenario():
        import uvicorn
        sock = socket.socket()
        sock.bind(('127.0.0.1', 0))
        live_session = LocalSession(sock.getsockname()[1], auth='none')
        live_app = create_app(tmp_path, live_session, poll_seconds=0.01)
        server = uvicorn.Server(uvicorn.Config(live_app, host='127.0.0.1', port=sock.getsockname()[1], log_level='error'))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            for _ in range(300):
                if server.started:
                    break
                await asyncio.sleep(0.01)
            stream = await _wait_caught_up(live_app.state.observations, expected_seq=4)
            async with httpx.AsyncClient(base_url=live_session.origin, timeout=5) as client:
                url = '/api/v1/runs/run/stream'
                params = {
                    'stream_id': stream_id,
                    'cursor': stream.cursor,
                    'framing': 'adaptive',
                    'series': 'loss/g_total',
                    'target_fps': '10',
                }
                async with client.stream('GET', url, params=params) as response:
                    assert response.status_code == 200
                    lines = response.aiter_lines()
                    assert await anext(lines) == 'event: ready'
                    for i in range(50):
                        _append_event(tmp_path, 5 + i, 4 + i, metrics={'loss/g_total': float(4 + i)} if i % 2 == 0 else {})
                    with Projector(tmp_path) as projector:
                        projector.project(limit=1000)
                    last_seq = 4
                    deadline = time.monotonic() + 5.0
                    while last_seq < 54 and time.monotonic() < deadline:
                        line = await anext(lines)
                        if line == 'event: frame_batch':
                            data_line = await anext(lines)
                            payload = json.loads(data_line[6:])
                            last_seq = payload['end_sequence']
                    assert last_seq == 54
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 10)
            sock.close()

    asyncio.run(asgi_scenario())
