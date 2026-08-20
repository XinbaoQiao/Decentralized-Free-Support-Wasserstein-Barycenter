from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


def validate_num_workers(num_workers: int) -> int:
    workers = int(num_workers)
    if workers <= 0:
        raise ValueError("num_workers must be positive")
    return workers


def ordered_agent_map(
    function: Callable[[InputT], OutputT],
    items: Iterable[InputT],
    *,
    num_workers: int = 1,
) -> list[OutputT]:
    """Evaluate independent agent-local work and return agent-index order.

    The one-worker path intentionally uses the original serial evaluation
    order.  The threaded path submits work in that same order and resolves
    futures by index, so downstream reductions are independent of completion
    timing.  Exceptions are propagated to the caller.
    """

    workers = validate_num_workers(num_workers)
    work_items = list(items)
    if workers == 1:
        return [function(item) for item in work_items]

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="wb-agent") as executor:
        futures = [executor.submit(function, item) for item in work_items]
        try:
            return [future.result() for future in futures]
        except BaseException:
            for future in futures:
                future.cancel()
            raise
