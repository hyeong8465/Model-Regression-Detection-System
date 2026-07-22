import asyncio
import time
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")

DEFAULT_BACKOFF_SECONDS = (1.0, 2.0, 4.0)


def with_retry(
    func: Callable[[], T],
    exceptions: tuple[type[BaseException], ...],
    max_retries: int = 3,
    backoff_seconds: tuple[float, ...] = DEFAULT_BACKOFF_SECONDS,
) -> T:
    last_exc: BaseException | None = None
    for attempt in range(max_retries):
        try:
            return func()
        except exceptions as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                time.sleep(backoff_seconds[attempt])
    assert last_exc is not None
    raise last_exc


async def with_retry_async(
    func: Callable[[], Awaitable[T]],
    exceptions: tuple[type[BaseException], ...],
    max_retries: int = 3,
    backoff_seconds: tuple[float, ...] = DEFAULT_BACKOFF_SECONDS,
) -> T:
    last_exc: BaseException | None = None
    for attempt in range(max_retries):
        try:
            return await func()
        except exceptions as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                await asyncio.sleep(backoff_seconds[attempt])
    assert last_exc is not None
    raise last_exc
