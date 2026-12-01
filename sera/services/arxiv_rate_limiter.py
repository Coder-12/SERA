"""Process-local admission for actual arXiv HTTP attempts."""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from time import monotonic
from typing import Any, TypeVar

import httpx

logger = logging.getLogger(__name__)

_MIN_INTERVAL = 3.0
# A completed response must not leave an idle connection open during another request.
ARXIV_HTTP_LIMITS = httpx.Limits(max_keepalive_connections=0)


class ArxivRateLimiter:
    def __init__(
        self,
        *,
        clock: Callable[[], float] = monotonic,
        pause: Callable[[float], Coroutine[Any, Any, None]] = asyncio.sleep,
    ) -> None:
        self._clock = clock
        self._pause = pause
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = asyncio.Lock()
        self._last_start: float | None = None
        self._release_uncertain = False

    def mark_release_uncertain(self) -> None:
        # Called under admission. Keep the block across sequential event loops.
        self._release_uncertain = True

    @asynccontextmanager
    async def admit(self) -> AsyncIterator[None]:
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            if self._loop is not None and not self._loop.is_closed():
                raise RuntimeError("arXiv admission requires a single active event loop")
            self._loop = loop
            self._lock = asyncio.Lock()

        async with self._lock:
            if self._release_uncertain:
                raise RuntimeError(
                    "arXiv admission blocked: previous connection release could not be confirmed"
                )
            if self._last_start is not None:
                deadline = self._last_start + _MIN_INTERVAL
                while (remaining := deadline - self._clock()) > 0:
                    await self._pause(remaining)
            self._last_start = self._clock()
            yield


_limiter = ArxivRateLimiter()


def is_arxiv_url(url: httpx.URL) -> bool:
    host = url.host.lower().rstrip(".")
    return host == "arxiv.org" or host.endswith(".arxiv.org")


_T = TypeVar("_T")


async def _drain(task: asyncio.Task[_T]) -> _T:
    """Wait for a child without forwarding any more cancellation to it."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled and not task.cancelled():
        task.result()
        raise asyncio.CancelledError
    return task.result()


async def _finish_cleanup(cleanup: Coroutine[Any, Any, None], limiter: ArxivRateLimiter) -> None:
    async def close() -> None:
        try:
            await cleanup
        except BaseException:
            limiter.mark_release_uncertain()
            raise

    await _drain(asyncio.create_task(close()))


class _CancellationSafeStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, limiter: ArxivRateLimiter) -> None:
        self._stream = stream
        self._limiter = limiter

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._stream.__aiter__()

    async def aclose(self) -> None:
        await _finish_cleanup(self._stream.aclose(), self._limiter)


async def _send_one(
    client: httpx.AsyncClient,
    request: httpx.Request,
    consume: Callable[[httpx.Response], Coroutine[Any, Any, _T]],
    *,
    limiter: ArxivRateLimiter | None,
) -> _T:
    response: httpx.Response | None = None
    try:
        response = await client.send(request, stream=True, follow_redirects=False)
        if limiter is not None:
            # HTTPX also calls aclose() automatically at EOF.
            assert isinstance(response.stream, httpx.AsyncByteStream)
            response.stream = _CancellationSafeStream(response.stream, limiter)
        try:
            return await consume(response)
        finally:
            await response.aclose()
    except BaseException as exc:
        if limiter is not None:
            task = asyncio.current_task()
            # On the pinned transport, an unclassified error before response handoff
            # can be a raw close error that replaced the original request failure.
            opaque_send_failure = response is None and not isinstance(
                exc, (httpx.HTTPError, httpx.InvalidURL)
            )
            if isinstance(exc, httpx.CloseError) or (
                isinstance(exc, Exception)
                and (opaque_send_failure or (task is not None and task.cancelling()))
            ):
                # A pool may drop a connection before its close completes.
                # A later successful client close cannot resolve that ambiguity.
                limiter.mark_release_uncertain()
            # A send failure may have no Response to close.
            await _finish_cleanup(client.aclose(), limiter)
        raise


async def send_one(
    client: httpx.AsyncClient,
    request: httpx.Request,
    consume: Callable[[httpx.Response], Coroutine[Any, Any, _T]],
    *,
    metered: bool = True,
) -> _T:
    """Send and consume one HTTP attempt, including its resource cleanup."""
    if not metered:
        return await _send_one(client, request, consume, limiter=None)

    limiter = _limiter

    async def admitted() -> _T:
        async with limiter.admit():
            return await _send_one(client, request, consume, limiter=limiter)

    task = asyncio.create_task(admitted())
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Let I/O abort promptly, but never repeatedly cancel transport
        # cleanup or hand admission to another caller while it is running.
        task.cancel()
        try:
            await _drain(task)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.warning("arXiv attempt failed while settling caller cancellation", exc_info=True)
        raise
