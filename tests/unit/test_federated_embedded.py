"""Real TLS and DeltaSGD with a CPU parameter owner outside HyperGAN."""
from concurrent.futures import ThreadPoolExecutor
import json
import time

import pytest
import torch

from hypergan.federated import AcceptedSyncGoal, EmbeddedMaster, EmbeddedWorker
from hypergan.federated.transport import (
    AuthenticationError, HandshakeMismatchError, ReRegisterRequiredError, WorkerQuarantinedError,
)

TOKEN = "local-test-secret-12345"
KW = {"contract": "frozen-model + cache + recipe", "token": TOKEN}


def _worker(master, tensor, label="a", **kwargs):
    return EmbeddedWorker(
        {"x": tensor}, master_uri=master.uri, allocation_id=label, **{**KW, **kwargs}
    )


def _drain(master, *requests):
    deadline = time.monotonic() + 5
    while master.status()["queue_depth"] < len(requests):
        for request in requests:
            if request.done():
                request.result()
                pytest.fail("unexpected immediate response to sync")
        if time.monotonic() >= deadline:
            pytest.fail(f"pending sync did not arrive: {master.status()}")
        time.sleep(0.005)
    events = master.advance(step=master.status()["master_step"] + 1)
    assert len(events) == len(requests)
    for request in requests:
        response = request.result(timeout=5)
        event = next(e for e in events if e["sync_id"] == response["sync_id"])
        assert response["merge_status"] == event["merge_status"]
        assert 0 <= event["elapsed_ms"] == event["end_ms"] - event["start_ms"]
        assert event["bytes_in"] > 0
    return events


def test_known_delta_reaches_live_owner_and_checkpoint_once():
    native = torch.nn.Parameter(torch.tensor([1., 2.]))
    shadow = torch.zeros_like(native)
    with ThreadPoolExecutor() as pool, EmbeddedMaster({"x": native}, **KW) as m:
        assert m.uri.startswith("tls://127.0.0.1:") and "?pin=sha256:" in m.uri
        assert m.advance(step=1) == []
        with _worker(m, shadow) as w:
            assert torch.equal(native, shadow)
            shadow.add_(4)
            with torch.no_grad():
                native.add_(1)
            request = pool.submit(w.sync, local_steps=3)
            event, = _drain(m, request)
            assert event["allocation_id"] == "a"
            assert event["credited_steps"] == 3
            assert event["master_step"] == 2
            assert event["staleness"] == 0
            assert event["effective_steps"] == 5
            assert event["merge_status"] == "merged"
            assert torch.equal(native, torch.tensor([4., 5.]))
            assert torch.equal(native, shadow)
            assert m.status()["last_sync"] == event
            # A lost reply must not enqueue or apply the delta again.
            session = w._join
            replay = w._client.sync(
                session.worker_id, session_id=session.session_id,
                coordinator_epoch=session.coordinator_epoch, sync_id=event["sync_id"],
                base_version=1, base_master_step=1, payload_kind="delta", payload={}, local_steps=3,
                io_timeout=3,
            )
            assert replay.merge_status == "duplicate_applied"
            assert m.status()["queue_depth"] == 0
            assert torch.equal(native, shadow)
        state = json.loads(json.dumps(m.state_dict()))
        assert TOKEN not in str(state)
        assert state["accepted_syncs"] == 1
        assert m.status()["active_workers"] == 0
        old_epoch = m._server.coordinator_epoch
    with EmbeddedMaster({"x": native}, step=2, checkpoint=state, **KW) as restored:
        assert restored.status()["effective_steps"] == 5
        assert restored._server.coordinator_epoch != old_epoch
        assert restored.advance(step=3) == []
        assert restored.status()["worker_steps"] == 3
        with pytest.raises(ValueError, match="consecutive"):
            restored.advance(step=5)
    for values, step in [(native, 1), (native + 1, 2)]:
        with pytest.raises(ValueError, match="checkpoint"):
            EmbeddedMaster({"x": values}, step=step, checkpoint=state, **KW)


def test_accepted_sync_goal_survives_resume_and_worker_loss():
    goal = AcceptedSyncGoal(min_master_steps=1, min_accepted_syncs=2, max_master_steps=3)
    owner, shadow = torch.ones(1), torch.zeros(1)
    with ThreadPoolExecutor() as pool, EmbeddedMaster({"x": owner}, **KW) as m:
        with _worker(m, shadow) as w:
            shadow.add_(2)
            _drain(m, pool.submit(w.sync, local_steps=4))
            assert m.status()["worker_steps"] == 4
            assert goal.stop_reason(m.status()) is None
            unchanged, = _drain(m, pool.submit(w.sync, local_steps=4))
            assert unchanged["merge_status"] == "rejected_no_change"
            state = m.state_dict()
            assert state["accepted_syncs"] == 1
            assert goal.stop_reason(state) is None
    with EmbeddedMaster({"x": owner}, step=2, checkpoint=state, **KW) as restored:
        assert restored.status()["accepted_syncs"] == 1
        assert goal.stop_reason(restored.status()) is None
        assert restored.advance(step=3) == []
        assert goal.stop_reason(restored.status()) == "max_master_steps"


def test_two_workers_share_the_committed_result_and_release_slots():
    owner = torch.tensor([2.], dtype=torch.bfloat16)
    a, b = torch.zeros_like(owner), torch.zeros_like(owner)
    with ThreadPoolExecutor() as pool, EmbeddedMaster({"x": owner}, max_workers=2, **KW) as m:
        with _worker(m, a) as w1, _worker(m, b, "b") as w2:
            with pytest.raises(HandshakeMismatchError, match="limit"), _worker(m, b, "c"):
                pytest.fail("worker over cap")
            a.add_(2)
            b.add_(4)
            requests = [pool.submit(w.sync, local_steps=1) for w in (w1, w2)]
            events = _drain(m, *requests)
            assert {event["allocation_id"] for event in events} == {"a", "b"}
            assert m.status()["accepted_syncs"] == 2
            assert m.status()["effective_steps"] == 3
            assert owner.item() == a.item() == b.item() == 5
        with _worker(m, a, "c"):
            assert a.item() == 5


def test_rejections_resync_without_credit_or_mutation():
    owner = torch.tensor([3.])
    shadow = torch.zeros_like(owner)
    with ThreadPoolExecutor() as pool, EmbeddedMaster({"x": owner}, max_staleness=0, **KW) as m:
        with _worker(m, shadow) as w:
            m.advance(step=1)
            shadow.add_(100.)
            stale, = _drain(m, pool.submit(w.sync, local_steps=1))
            assert stale["merge_status"] == "rejected_stale"
            assert stale["staleness"] == 1
            assert torch.equal(owner, shadow)
            shadow.fill_(float("nan"))
            invalid, = _drain(m, pool.submit(w.sync, local_steps=1))
            assert stale["end_ms"] <= invalid["start_ms"]
            assert invalid["merge_status"] == "rejected_invalid"
            assert m.status()["worker_steps"] == 0
            assert m.status()["rejected_syncs"] == 2
            assert shadow.item() == owner.item() == 3
            shadow.add_(2)
            good, = _drain(m, pool.submit(w.sync, local_steps=1))
            assert good["merge_status"] == "merged"
            assert shadow.item() == owner.item() == 4


def test_schema_contract_credentials_and_lease():
    owner = torch.ones(1)
    with EmbeddedMaster({"x": owner}, **KW) as m:
        for t, kwargs in [(torch.zeros(2), {}), (torch.zeros(1).double(), {}),
                          (torch.zeros(1), {"contract": "other-cache"})]:
            with pytest.raises(HandshakeMismatchError), _worker(m, t, **kwargs):
                pytest.fail("invalid join")
            assert t.sum().item() == 0
        with pytest.raises(AuthenticationError), _worker(m, torch.zeros(1), token=TOKEN + "wrong"):
            pytest.fail("invalid token")
        with _worker(m, torch.zeros(1)) as w:
            with pytest.raises(HandshakeMismatchError, match="already"), _worker(m, torch.zeros(1)):
                pytest.fail("duplicate allocation")
            m.revoke("a")
            with pytest.raises(WorkerQuarantinedError):
                w.sync(local_steps=1)
        with pytest.raises(HandshakeMismatchError, match="revoked"), _worker(m, torch.zeros(1)):
            pytest.fail("revoked allocation")
        assert m.status()["active_workers"] == m.status()["queue_depth"] == 0
        assert m.state_dict()["revoked"] == ["a"]
    with EmbeddedMaster({"x": owner}, max_workers=0, **KW) as m:
        with pytest.raises(HandshakeMismatchError, match="limit"), _worker(m, torch.zeros(1)):
            pytest.fail("solo master")


def test_fail_closed_before_starting_transport():
    t = torch.ones(3)
    with pytest.raises(ValueError, match="aliases"):
        EmbeddedMaster({"x": t, "alias": t.view(-1)}, **KW)
    with pytest.raises(ValueError, match="loopback"):
        EmbeddedMaster({"x": t}, bind="0.0.0.0:0", **KW)
    with pytest.raises(ValueError, match="token"):
        EmbeddedMaster({"x": t}, contract="fixture", token="")
    with pytest.raises(ValueError, match="pinned"):
        EmbeddedWorker({"x": t}, master_uri="tcp://127.0.0.1:42", allocation_id="a", **KW)


def test_short_lease_is_renewed_and_revocation_reaches_idle_worker():
    owner = torch.ones(1)
    with EmbeddedMaster({"x": owner}, worker_lease_seconds=0.4, **KW) as m:
        with _worker(m, torch.zeros_like(owner)) as w:
            # A local compile / update can outlive the initial lease.
            record = m._server.workers[w._join.worker_id]
            initial_deadline = record.lease_deadline
            time.sleep(0.65)
            assert record.lease_deadline > initial_deadline
            assert m.status()["active_workers"] == 1
            assert m.status()["worker_steps"] == 0
            m.revoke("a")
            assert w._heartbeat.quarantined.wait(2)
            with pytest.raises(WorkerQuarantinedError):
                w.sync(local_steps=1)
        assert not w._heartbeat._thread.is_alive()


def test_no_credit_for_rounding_to_zero_or_long_stalls():
    master = torch.tensor([1024.], dtype=torch.float16)
    worker = torch.zeros_like(master)
    with ThreadPoolExecutor() as pool, EmbeddedMaster({"x": master}, **KW) as m:
        with _worker(m, worker) as w:
            unchanged, = _drain(m, pool.submit(w.sync, local_steps=3))
            assert unchanged["merge_status"] == "rejected_no_change"
            worker.add_(1)  # +0.5 rounds away in fp16 here.
            rounded, = _drain(m, pool.submit(w.sync, local_steps=1))
            assert rounded["merge_status"] == "rejected_no_change"
            record = m._server.workers[w._join.worker_id]
            record.round_started -= 400.
            worker.add_(4)
            stalled, = _drain(m, pool.submit(w.sync, local_steps=1))
            assert stalled["merge_status"] == "rejected_stalled"
            assert m.status()["worker_steps"] == 0
            assert master.item() == worker.item() == 1024.
            record.round_started -= 400.
            assert m.advance(step=4) == []
            assert m.status()["active_workers"] == 0
            assert m.state_dict()["revoked"] == ["a"]


def test_timeout_during_merge_never_releases_sync_id_for_second_application(monkeypatch):
    from hypergan.federated.transport import TransportError

    master = torch.tensor([3.])
    worker = torch.zeros_like(master)
    with ThreadPoolExecutor() as pool, EmbeddedMaster({"x": master}, **KW) as m:
        with _worker(m, worker) as w:
            m._server._sync_timeout = 0.25
            worker.add_(2)
            first = pool.submit(w.sync, local_steps=1)
            merge = m._rule.merge
            retries = []

            def slow_merge(*args, **kwargs):
                with pytest.raises(TransportError, match="timed out"):
                    first.result(timeout=3)
                assert len(m._server._inflight_sync_ids) == 1
                retries.append(pool.submit(w.sync, local_steps=1))
                return merge(*args, **kwargs)

            monkeypatch.setattr(m._rule, "merge", slow_merge)
            deadline = time.monotonic() + 3
            while not m.status()["queue_depth"] and time.monotonic() < deadline:
                time.sleep(.005)
            event, = m.advance(step=1)
            retry = retries[0].result(timeout=3)
            assert event["sync_id"] == retry["sync_id"]
            assert retry["merge_status"] in ("merged", "duplicate_applied")
            assert m.advance(step=2) == []
            assert master.item() == worker.item() == 4.
            assert m.status()["accepted_syncs"] == m.status()["worker_steps"] == 1


def test_restore_rejects_impossible_or_changed_metadata():
    owner = torch.ones(1)
    with EmbeddedMaster({"x": owner}, **KW) as m:
        state = m.state_dict()
    for change in [{"worker_steps": 999}, {"accepted_syncs": 1}, {"rejected_syncs": 10}]:
        with pytest.raises(ValueError, match="checkpoint"):
            EmbeddedMaster({"x": owner}, checkpoint={**state, **change}, **KW)

def test_lease_loss_requires_new_assignment():
    owner = torch.tensor([3.])
    with EmbeddedMaster({"x": owner}, max_workers=1, **KW) as m:
        with _worker(m, torch.zeros_like(owner)) as w:
            w._heartbeat.stop()  # simulate a suspended worker process
            record = m._server.workers[w._join.worker_id]
            assert m._server.sweep_expired_workers(now=record.lease_deadline + 1) == [record.worker_id]
            with pytest.raises(ReRegisterRequiredError):
                w.sync(local_steps=1)
            assert m.status()["worker_steps"] == 0
            with _worker(m, torch.zeros_like(owner), "fresh"):
                assert m.status()["active_workers"] == 1
