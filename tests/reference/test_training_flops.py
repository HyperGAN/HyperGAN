from types import SimpleNamespace

import pytest
import torch

from hypergan.training_flops import TrainingFlopEstimate


def test_flop_estimate_counts_forward_and_backward_and_refreshes_across_ranks():
    x = torch.ones(2, 3, requires_grad=True)
    weight = torch.ones(3, 4, requires_grad=True)
    exchanges = []

    def update():
        (x @ weight).sum().backward()
        return x.grad

    def exchange(operation, local):
        exchanges.append(local)
        return [local, 2 * local]

    trainer = SimpleNamespace(update=update, world_size=2, _exchange=exchange)
    estimate = TrainingFlopEstimate()
    # One multiply-add per inner dimension for forward, input grad and weight grad.
    local = 3 * 2 * 2 * 3 * 4
    for _ in range(259):
        assert estimate.update(trainer) is x.grad
        assert estimate.per_update == 3 * local
    assert exchanges == [local, local, local]
    assert torch.equal(x.grad, torch.full_like(x, 259 * 4))


def test_unpriced_update_or_missing_rank_leaves_estimate_unknown():
    estimate = TrainingFlopEstimate()
    trainer = SimpleNamespace(update=lambda: torch.ones(2).neg())
    estimate.update(trainer)
    assert estimate.per_update is None
    trainer.world_size = 2
    trainer.update = lambda: torch.ones(2, 2) @ torch.ones(2, 2)
    trainer._exchange = lambda operation, local: [local, None]
    estimate.update(trainer)
    assert estimate.per_update is None


def test_update_failure_propagates_without_retry():
    calls = []

    def fail():
        calls.append(1)
        raise RuntimeError('failed update')

    estimate = TrainingFlopEstimate()
    with pytest.raises(RuntimeError, match='failed update'):
        estimate.update(SimpleNamespace(update=fail))
    assert calls == [1]
