"""Built-in adapters and custom Python generator strategies."""

from .base import ExpansionStrategy
from .cartesian_strategy import CartesianStrategy
from .chain_strategy import ChainStrategy
from .grid_strategy import GridStrategy
from .log_range_strategy import LogRangeStrategy
from .or_strategy import OrStrategy
from .range_strategy import RangeStrategy
from .registry import get_strategy, register_strategy
from .sample_strategy import SampleStrategy
from .zip_strategy import ZipStrategy

BUILTINS = frozenset({
    CartesianStrategy, ChainStrategy, GridStrategy, LogRangeStrategy,
    OrStrategy, RangeStrategy, SampleStrategy, ZipStrategy,
})

__all__ = [
    "ExpansionStrategy",
    "get_strategy",
    "register_strategy",
    "RangeStrategy",
    "OrStrategy",
    "LogRangeStrategy",
    "GridStrategy",
    "ZipStrategy",
    "ChainStrategy",
    "SampleStrategy",
    "CartesianStrategy",
]
