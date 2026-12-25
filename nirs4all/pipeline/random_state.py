"""Seed Python controllers and optional frameworks in the current host process."""

import os
import random
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np

# The seed of a run that receives no random_state.
DEFAULT_RUN_SEED = 0
# The seed of the run in this process, for a framework without global generator (JAX).
_current_seed = DEFAULT_RUN_SEED


def current_run_seed() -> int:
    """Return the seed that the run in this process has set last."""
    return _current_seed


def run_seed(random_state: int | None) -> int:
    """Return the seed of a run: the given one, or the default."""
    return DEFAULT_RUN_SEED if random_state is None else random_state


def seed_run(random_state: int | None) -> None:
    """Seed the global generators of a run. The default seed does not import a framework that is not loaded."""
    init_global_random_state(run_seed(random_state), loaded_only=random_state is None)


def seeded_generator(random_state: int | None) -> np.random.Generator:
    """Return a generator for an operator. Without a seed, it follows the global NumPy generator, which the run seeds."""
    return np.random.default_rng(np.random.randint(2**31) if random_state is None else random_state)


def save_generators() -> Callable[[], None]:
    """Save the global generators of NumPy, Python and PyTorch. Return the function that puts them back."""
    numpy_state, python_state = np.random.get_state(), random.getstate()
    torch = sys.modules.get("torch")
    torch_state = torch.get_rng_state() if torch is not None else None
    cuda_states = torch.cuda.get_rng_state_all() if torch is not None and torch.cuda.is_initialized() else None

    def restore() -> None:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        if torch is not None:
            torch.set_rng_state(torch_state)
        if torch is not None and cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    return restore


@contextmanager
def default_run_generators(active: bool) -> Iterator[None]:
    """If active, use the default seed inside the block, then give the caller its generators back."""
    global _current_seed
    if not active:
        yield
        return
    seed = _current_seed
    restore = save_generators()
    environment = {key: os.environ.get(key) for key in ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG")}
    torch = sys.modules.get("torch")
    if torch is not None:
        cudnn = torch.backends.cudnn
        flags = cudnn.deterministic, cudnn.benchmark
    seed_run(None)
    try:
        yield
    finally:
        _current_seed = seed
        restore()
        for key, value in environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if torch is not None:
            cudnn.deterministic, cudnn.benchmark = flags


def init_global_random_state(seed: int | None = None, *, loaded_only: bool = False) -> None:
    """Initialize global random state for reproducibility.

    Sets random seeds for numpy, Python's random module, TensorFlow, PyTorch, and sklearn
    to ensure reproducible results across runs.

    Args:
        seed: Random seed value. If None, uses default seed of 42 for TensorFlow and PyTorch.
        loaded_only: Seed TensorFlow and PyTorch only when they are already imported.
    """
    global _current_seed
    if seed is not None:
        _current_seed = seed
        np.random.seed(seed)
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)

    try:
        if loaded_only and "tensorflow" not in sys.modules:
            raise ImportError
        import tensorflow as tf
        tf.random.set_seed(seed if seed is not None else 42)
    except ImportError:
        pass

    try:
        if loaded_only and "torch" not in sys.modules:
            raise ImportError
        import torch
        torch.manual_seed(seed if seed is not None else 42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed if seed is not None else 42)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    except ImportError:
        pass

    try:
        from sklearn.utils import check_random_state
        _ = check_random_state(seed)
    except ImportError:
        pass

    # First-time imports of optional frameworks can consume NumPy/Python RNG
    # draws. Leave both public generators at the requested seed after setup.
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
