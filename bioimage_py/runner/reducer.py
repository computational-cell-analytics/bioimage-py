"""Protocols and validation for bounded associative reductions."""
from __future__ import annotations

import numbers
from typing import Generic, Optional, Protocol, TypeVar


ValueT = TypeVar("ValueT")
AccumulatorT = TypeVar("AccumulatorT")
ResultT = TypeVar("ResultT")

MAX_DEFAULT_REDUCTION_BATCH_SIZE = 1_000
# The default batch count does not depend on the worker count. The merge order, and thus a
# floating-point result, is then the same for each worker count.
DEFAULT_REDUCTION_BATCH_COUNT = 256


class Reducer(Protocol, Generic[ValueT, AccumulatorT, ResultT]):
    """Combine logical results through a bounded accumulator.

    The runner calls ``initial`` once for each batch and once for the final fold. It processes
    values and batch accumulators in logical order. Implementations can mutate an accumulator,
    but each method must return the accumulator that subsequent calls use. Methods must not mutate
    the reducer object because local workers can call them concurrently. Distributed reducers and
    accumulators must support ``cloudpickle`` serialization.
    """

    def initial(self) -> AccumulatorT:
        """Return a new identity accumulator."""
        ...

    def update(self, accumulator: AccumulatorT, value: ValueT) -> AccumulatorT:
        """Add one logical result to an accumulator."""
        ...

    def merge(self, left: AccumulatorT, right: AccumulatorT) -> AccumulatorT:
        """Merge two accumulators and preserve their logical order."""
        ...

    def finalize(self, accumulator: AccumulatorT) -> ResultT:
        """Convert the complete accumulator to the public result."""
        ...


def _normalize_reduction_batch_size(value: Optional[int]) -> Optional[int]:
    """Validate an optional reduction batch size."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError("reduction_batch_size must be an integer.")
    value = int(value)
    if value <= 0:
        raise ValueError("reduction_batch_size must be positive.")
    return value


def _resolve_reduction_batch_size(value: Optional[int], n_items: int) -> int:
    """Validate a reduction batch size and derive the default from the item count."""
    value = _normalize_reduction_batch_size(value)
    if value is not None:
        return value
    batch_size = -(-int(n_items) // DEFAULT_REDUCTION_BATCH_COUNT)
    return min(MAX_DEFAULT_REDUCTION_BATCH_SIZE, max(1, batch_size))
