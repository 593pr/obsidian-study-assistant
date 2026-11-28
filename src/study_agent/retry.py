from __future__ import annotations

import asyncio
import functools
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from .errors import RetryableError
from .obs import get_logger

logger = get_logger("retry")

T = TypeVar("T")


def async_retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    jitter: float = 0.3,
) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    def decorator(func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except RetryableError as exc:
                    if attempt == max_attempts:
                        logger.error(
                            f"{func.__name__} 第 {attempt} 次尝试仍失败",
                            extra={"fields": {"attempt": attempt, "status": exc.status_code}},
                        )
                        raise
                    delay = min(base_delay * 2 ** (attempt - 1), max_delay)
                    delay += random.uniform(0, jitter)
                    logger.warning(
                        f"{func.__name__} 第 {attempt} 次失败，{delay:.2f}s 后重试",
                        extra={"fields": {"attempt": attempt, "delay_s": round(delay, 2)}},
                    )
                    await asyncio.sleep(delay)
            raise RetryableError("重试逻辑异常：未执行的代码路径")

        return wrapper

    return decorator
