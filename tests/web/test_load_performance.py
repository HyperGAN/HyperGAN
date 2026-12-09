"""Regression tests for experiment page load performance optimizations."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from hypergan.event_views import MapSpec, Projector, read_projection_page
from hypergan.metrics import digest
from hypergan.run_events import read_event_page
from hypergan.run_state import atomic_json
from hypergan.web_server import ServiceRegistry, create_app
from hypergan.web_service import ObservationService
from hypergan.web_session import LocalSession


def _create_projected_run(
    run_dir: Path,
    *,
    run_id: str = "run-perf-1",
    steps: int = 10,
    with_final_sample: bool = False,
) -> tuple[Path, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    definition = {"kind": "scalar", "source": "g_loss", "label": "Generator loss"}
    definition["definition_hash"] = digest(definition)
    catalog = {"schema_version": 1, "metrics": {"loss/g_total": definition}}
    catalog_rev = digest(catalog)
    atomic_json(run_dir / "metrics" / f"catalog-{catalog_rev}.json", catalog)

    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "attempt_id": "att-1",
        "steps": steps,
        "total_steps": max(steps, 100),
        "status": "running",
        "metrics_catalog": catalog_rev,
    }
    if with_final_sample:
        sample_rel = "inference/final_sample.json"
        sample_path = run_dir / sample_rel
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_text(
            json.dumps({
                "schema_version": 1,
                "name": "g",
                "step": steps,
                "shape": [1, 1],
                "identity": {"name": "g", "run_id": run_id},
                "samples": [[0.5]],
            }),
            encoding="utf-8",
        )
        manifest["sample_path"] = sample_rel

    atomic_json(run_dir / "manifest.json", manifest)
    atomic_json(
        run_dir / "summary.json",
        {"schema_version": 1, "run_id": run_id, "status": "running", "step": steps},
    )

    rows = [
        {
            "schema_version": 2,
            "run_id": run_id,
            "attempt_id": "att-1",
            "stream_id": "training",
            "stream_generation": run_id,
            "sequence": 1,
            "step": 0,
            "event": "start",
            "catalog": catalog_rev,
            "parent_attempt_id": None,
            "restored_step": 0,
        }
    ]
    for idx in range(1, steps + 1):
        row = {
            "schema_version": 2,
            "run_id": run_id,
            "attempt_id": "att-1",
            "stream_id": "training",
            "stream_generation": run_id,
            "sequence": idx + 1,
            "step": idx,
            "event": "train",
            "catalog": catalog_rev,
            "metrics": {"loss/g_total": 1.0 / (idx + 1)} if idx % 2 == 0 else {},
        }
        rows.append(row)
    (run_dir / "events.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows),
        encoding="utf-8",
    )
    with Projector(run_dir) as proj:
        while proj.project(limit=1000)["has_more"]:
            pass
    return run_dir, catalog_rev


def _append_step(run_dir: Path, *, run_id: str, catalog_rev: str, sequence: int, step: int) -> None:
    row = {
        "schema_version": 2,
        "run_id": run_id,
        "attempt_id": "att-1",
        "stream_id": "training",
        "stream_generation": run_id,
        "sequence": sequence,
        "step": step,
        "event": "train",
        "catalog": catalog_rev,
        "metrics": {"loss/g_total": 0.25},
    }
    with (run_dir / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    with Projector(run_dir) as proj:
        while proj.project(limit=1000)["has_more"]:
            pass


def test_capabilities_uses_fast_run_count_without_discover_runs(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    _create_projected_run(runs_root / "exp-a", run_id="uuid-a", steps=4)
    _create_projected_run(runs_root / "exp-b", run_id="uuid-b", steps=4)

    monkeypatch.setattr(
        ServiceRegistry,
        "_discover_runs",
        lambda self: pytest.fail("/capabilities must not call full _discover_runs()"),
    )
    session = LocalSession(8765)
    app = create_app(runs_root, session=session)
    with TestClient(app, base_url=session.origin) as client:
        res = client.get("/api/v1/capabilities")
        assert res.status_code == 200
        body = res.json()
        assert body["run_count"] == 2
        assert body["status"] == "ready"
        assert body["asset_hash"]

        # Adding a third run updates run_count accurately without _discover_runs.
        _create_projected_run(runs_root / "exp-c", run_id="uuid-c", steps=2)
        res2 = client.get("/api/v1/capabilities")
        assert res2.status_code == 200
        assert res2.json()["run_count"] == 3


def test_service_registry_alias_lookup_reuses_service_without_rescan_or_rediscover(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    run_dir, _ = _create_projected_run(runs_root / "my-experiment-dir", run_id="uuid-alias-1234", steps=4)

    async def scenario():
        reg = ServiceRegistry(runs_root, poll_seconds=0.5)
        try:
            svc1 = await reg.get("my-experiment-dir")
            assert svc1.run_id == "uuid-alias-1234"

            resolve_calls = []
            orig_resolve = reg.resolve_run_dir

            def spy_resolve(rid):
                resolve_calls.append(rid)
                return orig_resolve(rid)

            discover_calls = []
            orig_discover = svc1.discover

            async def spy_discover():
                discover_calls.append(True)
                return await orig_discover()

            monkeypatch.setattr(reg, "resolve_run_dir", spy_resolve)
            monkeypatch.setattr(svc1, "discover", spy_discover)

            # Switching from directory name to canonical UUID is an O(1) cache hit.
            svc2 = await reg.get("uuid-alias-1234")
            assert svc2 is svc1
            assert resolve_calls == []
            assert discover_calls == []

            # Replacing the run directory on disk still evicts the stale service.
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest["run_id"] = "uuid-replaced-9999"
            atomic_json(run_dir / "manifest.json", manifest)
            atomic_json(run_dir / "summary.json", {"schema_version": 1, "run_id": "uuid-replaced-9999", "status": "running", "step": 1})
            monkeypatch.setattr(reg, "resolve_run_dir", orig_resolve)
            svc3 = await reg.get("my-experiment-dir")
            assert svc3 is not svc1
            assert svc3.run_id == "uuid-replaced-9999"
        finally:
            await reg.close_all()

    asyncio.run(scenario())


def test_stream_frames_zero_suppresses_frame_fanout_and_prevents_gap_overflow(tmp_path):
    run_dir, _ = _create_projected_run(tmp_path / "burst-run", run_id="burst-run", steps=300)
    rev = MapSpec().revision

    async def scenario():
        service = await ObservationService(run_dir, poll_seconds=0.01, cache_dir=tmp_path / "cache").start()
        try:
            events_iter = service.events(f"projection:{rev}", frames=False)
            seen = []
            for _ in range(30):
                raw = await asyncio.wait_for(anext(events_iter), timeout=5.0)
                text = raw.decode("utf-8")
                event_name = text.splitlines()[0].split(": ", 1)[1]
                seen.append(event_name)
                if event_name == "bootstrap_ready" and service.streams[f"projection:{rev}"].caught_up:
                    break
            assert "ready" in seen
            assert "frame" not in seen
            assert "gap" not in seen
            assert service.streams[f"projection:{rev}"].caught_up is True
            assert service.streams[f"projection:{rev}"].sequence == 301
            await events_iter.aclose()
        finally:
            await service.close()

    asyncio.run(scenario())

    # HTTP validation rejects invalid frames values with 400.
    session = LocalSession(8765)
    app = create_app(run_dir, session=session)
    with TestClient(app, base_url=session.origin) as client:
        bad = client.get(f"/api/v1/runs/burst-run/stream?stream_id=projection:{rev}&frames=invalid")
        assert bad.status_code == 400


def test_tail_checkpoint_persists_in_private_cache_and_revalidates_on_reopen(tmp_path, monkeypatch):
    import hypergan.web_service as ws

    monkeypatch.setattr(ws, "TAIL_CACHE_MIN_SEQUENCE", 2)
    run_dir, catalog_rev = _create_projected_run(tmp_path / "run", run_id="run-tail-cp", steps=10)
    cache_dir = tmp_path / "private_cache"
    rev = MapSpec().revision
    before_run_files = sorted(p.relative_to(run_dir) for p in run_dir.rglob("*"))

    async def wait_caught_up(svc: ObservationService):
        for _ in range(500):
            tr = svc.streams.get("training")
            pr = svc.streams.get(f"projection:{rev}")
            if tr and pr and tr.caught_up and pr.caught_up:
                return tr, pr
            await asyncio.sleep(0.01)
        raise AssertionError("Streams did not catch up")

    async def scenario():
        # 1. Cold start persists tail checkpoints solely in private cache.
        svc1 = await ObservationService(run_dir, poll_seconds=0.01, cache_dir=cache_dir).start()
        try:
            tr1, pr1 = await wait_caught_up(svc1)
            assert tr1.sequence == 11 and pr1.sequence == 11
            for _ in range(500):
                if len(list(cache_dir.rglob("_tail/*.json"))) == 2:
                    break
                await asyncio.sleep(0.01)
        finally:
            await svc1.close()

        assert sorted(p.relative_to(run_dir) for p in run_dir.rglob("*")) == before_run_files
        tail_files = list(cache_dir.rglob("_tail/*.json"))
        assert len(tail_files) == 2

        # 2. Restarting ObservationService resumes from persisted cursor (never cursor=None).
        seen_cursors: list[tuple[str, str | None]] = []
        orig_page = ObservationService._page

        def tracked_page(self, stream_id, cursor, **kwargs):
            seen_cursors.append((stream_id, cursor))
            return orig_page(self, stream_id, cursor, **kwargs)

        monkeypatch.setattr(ObservationService, "_page", tracked_page)
        svc2 = await ObservationService(run_dir, poll_seconds=0.01, cache_dir=cache_dir).start()
        try:
            tr2, pr2 = await wait_caught_up(svc2)
            assert tr2.sequence == 11 and pr2.sequence == 11
            assert svc2.lineage() == [{"attempt_id": "att-1", "through_step": None}]
            assert seen_cursors and all(cur is not None for _, cur in seen_cursors)

            # Appending new events advances cleanly from the resumed cursor.
            _append_step(run_dir, run_id="run-tail-cp", catalog_rev=catalog_rev, sequence=12, step=11)
            for _ in range(300):
                if pr2.sequence == 12 and pr2.caught_up:
                    break
                await asyncio.sleep(0.01)
            assert pr2.sequence == 12
        finally:
            await svc2.close()

        # 3. Corrupting the boundary invalidates the cached cursor and surfaces the error.
        monkeypatch.setattr(ObservationService, "_page", orig_page)
        contrib = run_dir / "views" / rev / "contributions.jsonl"
        raw = contrib.read_bytes()
        contrib.write_bytes(raw[:-2] + b" \n" + b'{"corrupt":true}\n')
        svc3 = await ObservationService(run_dir, poll_seconds=0.01, cache_dir=cache_dir).start()
        try:
            for _ in range(300):
                pr3 = svc3.streams.get(f"projection:{rev}")
                if pr3 and pr3.error:
                    break
                await asyncio.sleep(0.01)
            assert svc3.streams[f"projection:{rev}"].error
        finally:
            await svc3.close()

    asyncio.run(scenario())


def test_read_projection_page_include_cursors_false_and_validation_parity(tmp_path):
    run_dir, _ = _create_projected_run(tmp_path / "val-run", run_id="val-run", steps=6)
    rev = MapSpec().revision

    with_cur = read_projection_page(run_dir, rev, limit=100, include_cursors=True)
    no_cur = read_projection_page(run_dir, rev, limit=100, include_cursors=False)
    assert no_cur["frames"] == with_cur["frames"]
    assert no_cur["cursor"] == with_cur["cursor"]
    assert no_cur["has_more"] == with_cur["has_more"]
    assert no_cur["partial_tail"] == with_cur["partial_tail"]
    assert no_cur["frame_cursors"] == []
    assert len(with_cur["frame_cursors"]) == len(with_cur["frames"])

    # Overflow float 1e999 in event log and projection frame must still be rejected.
    events_path = run_dir / "events.jsonl"
    orig_events = events_path.read_bytes()
    lines = orig_events.splitlines()
    bad_ev = lines[1].replace(b'"step": 1', b'"step": 1, "overflow": 1e999')
    events_path.write_bytes(lines[0] + b"\n" + bad_ev + b"\n")
    with pytest.raises(ValueError, match="(?i)nonfinite|corrupt"):
        read_event_page(run_dir, limit=10)
    events_path.write_bytes(orig_events)

    contrib_path = run_dir / "views" / rev / "contributions.jsonl"
    orig_contrib = contrib_path.read_bytes()
    clines = orig_contrib.splitlines()
    # Overflow float in extra field of projection row
    bad_proj = clines[0][:-1] + b',"extra":1e999}'
    contrib_path.write_bytes(bad_proj + b"\n")
    with pytest.raises(ValueError, match="Corrupt projection frame"):
        read_projection_page(run_dir, rev, limit=10)

    # Forged emission ID must be rejected
    row_with_em = json.loads(clines[2])
    assert row_with_em["emissions"]
    row_with_em["emissions"][0]["id"] = "0" * 64
    contrib_path.write_bytes(clines[0] + b"\n" + clines[1] + b"\n" + json.dumps(row_with_em).encode() + b"\n")
    with pytest.raises(ValueError, match="Corrupt projection frame"):
        read_projection_page(run_dir, rev, limit=10)


def test_refresh_artifacts_caches_final_sample_across_preview_updates(tmp_path, monkeypatch):
    import hypergan.web_service as ws

    run_dir, _ = _create_projected_run(tmp_path / "art-run", run_id="art-run", steps=4, with_final_sample=True)
    orig_read_bytes = ws.read_bytes
    sample_reads = []

    def spy_read_bytes(root, relative, **kwargs):
        if relative.endswith("final_sample.json"):
            sample_reads.append(relative)
        return orig_read_bytes(root, relative, **kwargs)

    monkeypatch.setattr(ws, "read_bytes", spy_read_bytes)

    async def scenario():
        svc = await ObservationService(run_dir, poll_seconds=0.5, cache_dir=tmp_path / "cache").start()
        try:
            assert len(sample_reads) == 1
            assert any(k.startswith("final-sample-") for k in svc.artifacts)

            # Update previews/index.json so artifact signature changes; final sample must stay cached.
            atomic_json(
                run_dir / "previews" / "index.json",
                {"schema_version": 1, "run_id": "art-run", "previews": []},
            )
            await svc.refresh_artifacts()
            assert len(sample_reads) == 1
            assert any(k.startswith("final-sample-") for k in svc.artifacts)
        finally:
            await svc.close()

    asyncio.run(scenario())
