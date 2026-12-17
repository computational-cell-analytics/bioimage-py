"""Shared progress reporting for the runners and the block-wise operations.

All progress display goes through `progress_bar`. The ``progress`` argument of the runners and the
operations selects the display:

- ``None`` or ``True``: show a bar. The bar is a ``napari.utils.progress`` bar if napari is loaded
  and the caller is on the main thread, otherwise a ``tqdm`` bar.
- ``False``: show nothing.
- A `Progress` object: call the object and show no bar.
"""
from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Protocol, Union

from tqdm import tqdm

__all__ = ["Progress", "ProgressLike", "ProgressReporter", "progress_bar"]


class Progress(Protocol):
    """Receiver for progress reports, for example an adapter to a GUI progress bar.

    The runner calls both methods on the thread that called the runner. A multi-stage operation
    calls `start` once for each runner pass.
    """

    def start(self, total: int, name: str) -> None:
        """Start a pass with ``total`` work items and the display name ``name``."""
        ...

    def update(self, increment: int) -> None:
        """Report ``increment`` newly completed work items."""
        ...


ProgressLike = Union[None, bool, Progress]


class ProgressReporter:
    """Report progress to a bar, to a `Progress` object, or to nothing."""

    def __init__(self, total: int, bar: Optional[Any] = None, target: Optional[Progress] = None):
        self._total = int(total)
        self._bar = bar
        self._target = target
        self._completed = 0

    def update(self, increment: int) -> None:
        """Report ``increment`` newly completed work items."""
        increment = int(increment)
        if increment <= 0:
            return
        self._completed += increment
        if self._bar is not None:
            self._bar.update(increment)
        elif self._target is not None:
            self._target.update(increment)

    def advance_to(self, completed: int) -> None:
        """Report the absolute count ``completed``; ignore a count below the reported one.

        The count is clamped to the total. Use this for a polled counter that can repeat or drop.
        """
        self.update(min(int(completed), self._total) - self._completed)

    def set_status(self, **fields: Any) -> None:
        """Show ``fields`` next to the bar. A `Progress` object does not receive them."""
        if self._bar is not None:
            self._bar.set_postfix(refresh=True, **fields)


def _bar_class() -> Any:
    """Return ``napari.utils.progress`` if napari is loaded and usable here, otherwise ``tqdm``.

    The napari bar is a GUI object, so only the main thread can use it. This function never
    starts the napari import.
    """
    if "napari" in sys.modules and threading.current_thread() is threading.main_thread():
        try:
            from napari.utils import progress as napari_progress
        except ImportError:
            return tqdm
        return napari_progress
    return tqdm


@contextmanager
def progress_bar(total: int, name: str, progress: ProgressLike = None,
                 unit: str = "block") -> Iterator[ProgressReporter]:
    """Open the progress display for one pass over ``total`` work items.

    Create and use the reporter on one thread. The display closes when the context exits, also
    after an error.

    Args:
        total: The number of work items in the pass.
        name: The display name of the pass.
        progress: The display selection. ``None`` or ``True`` shows a bar, ``False`` shows
            nothing, and a `Progress` object receives the reports in place of a bar.
        unit: The name of one work item, shown by the bar.

    Yields:
        The reporter for the pass.

    Raises:
        TypeError: If ``progress`` is not ``None``, a bool, or an object with ``start`` and
            ``update`` methods.
    """
    total = int(total)
    if progress is False:
        yield ProgressReporter(total)
        return
    if progress is None or progress is True:
        with _bar_class()(total=total, desc=name or None, unit=unit) as bar:
            yield ProgressReporter(total, bar=bar)
        return
    if not (callable(getattr(progress, "start", None)) and callable(getattr(progress, "update", None))):
        raise TypeError(
            "progress must be None, a bool, or an object with 'start' and 'update' methods, "
            f"got {type(progress).__name__}."
        )
    progress.start(total, name)
    yield ProgressReporter(total, target=progress)
