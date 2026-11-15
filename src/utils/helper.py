import gc
import torch


def release_torch_memory():
    """Best-effort memory release for long training and tuning jobs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_LAST_NUM_EVALS = 0


class ODECallCounter:
    """Wrap an ODE right-hand side to count solver evaluations.

    The adaptive solver calls the RHS once per internal stage/sub-step, so
    ``count`` is a direct measure of how much work the integration did — i.e.
    of stiffness. Used to compare the full meteorological model against the
    adult-only Model 3 and to diagnose whether slowness comes from the number
    of steps or the cost per step.
    """

    def __init__(self, func):
        self.func = func
        self.count = 0

    def __call__(self, t, y):
        self.count += 1
        return self.func(t, y)


def record_num_evals(n):
    """Store the RHS evaluation count from the most recent ODE solve."""
    global _LAST_NUM_EVALS
    _LAST_NUM_EVALS = int(n)
