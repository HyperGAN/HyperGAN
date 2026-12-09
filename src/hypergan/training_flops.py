"""Estimate an update's arithmetic from the PyTorch operations it executes."""
from torch.utils._python_dispatch import TorchDispatchMode


class _CountFlops(TorchDispatchMode):
    # Pass higher-order operations through to their normal implementation too.
    supports_higher_order_operators = True

    def __init__(self, formulas):
        super().__init__()
        self.formulas = formulas
        self.total = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        formula = self.formulas.get(getattr(func, 'overloadpacket', func))
        if formula is not None and self.total is not None:
            try:
                self.total += int(formula(*args, **kwargs, out_val=result))
            except Exception:
                # A formula that cannot price this shape invalidates the sample.
                self.total = None
        return result


def _sample_update(update):
    """Observe one real update, without decomposing or replaying any kernel."""
    try:
        from torch.utils.flop_counter import flop_registry
        counter = _CountFlops(flop_registry)
    except (ImportError, AttributeError):
        return update(), None
    with counter:
        result = update()
    return result, counter.total or None


class TrainingFlopEstimate:
    """Sample startup separately, then refresh at a stride offset from power-of-two schedules."""

    def __init__(self):
        self.updates = 0
        self.per_update = None

    def update(self, trainer):
        if self.updates == 0 or (self.updates - 1) % 257 == 0:
            result, flops = _sample_update(trainer.update)
            if getattr(trainer, 'world_size', 1) > 1:
                # The controller only owns local workers on a multi-node run.
                counts = trainer._exchange('training update FLOPs', flops)
                flops = sum(counts) if None not in counts else None
            self.per_update = flops
        else:
            result = trainer.update()
        self.updates += 1
        return result
