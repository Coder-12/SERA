import asyncio

import httpx
import pytest

from sera.ingestion.arxiv_retriever import ArxivRetriever
from sera.services.pdf_downloader import PDFDownloader
from tests.ingestion import test_arxiv_rate_limiter as limiter_tests
from tests.ingestion.test_arxiv_rate_limiter import (
    ATOM,
    PDF,
    PDF_BYTES,
    HeldStream,
    tick,
)

pytestmark = pytest.mark.asyncio
clock = limiter_tests.clock
transport = limiter_tests.transport


class ReleaseThenRaise(HeldStream):
    async def aclose(self):
        await super().aclose()
        # The fixture knows it released the stream. HTTPX gets only the error.
        raise OSError("stream cleanup failed after release")


@pytest.mark.parametrize("existing_target", [False, True], ids=["new", "force"])
async def test_cancelled_pdf_cleanup_error_is_not_retried(
    clock, transport, tmp_path, caplog, existing_target
):
    stream = ReleaseThenRaise(hold_body=True)
    starts = []
    target = tmp_path / "cancelled.pdf"
    prior = b"%PDF-existing evidence"
    if existing_target:
        target.write_bytes(prior)

    async def handle(request):
        starts.append((clock.now, request.url))
        if request.url == httpx.URL(PDF):
            if len(starts) == 1:
                return httpx.Response(200, stream=stream)
            return httpx.Response(200, content=PDF_BYTES)
        assert stream.closed
        return httpx.Response(200, text=ATOM)

    transport(handle)
    downloader = PDFDownloader(tmp_path, max_retries=2, backoff_factor=0)
    retriever = ArxivRetriever(max_retries=1, backoff_factor=0)
    async with asyncio.timeout(3):
        cancelled = asyncio.create_task(downloader.fetch("cancelled", PDF, force=existing_target))
        await stream.reading.wait()
        cancelled.cancel("original PDF cancellation")
        await stream.closing.wait()
        next_request = asyncio.create_task(retriever.search("wait for cleanup"))
        try:
            await tick()
            assert len(starts) == 1 and not cancelled.done()
        finally:
            stream.release_close.set()
            outcome, after = await asyncio.gather(cancelled, next_request, return_exceptions=True)

    assert isinstance(outcome, asyncio.CancelledError), (outcome, starts, target.exists())
    assert stream.closed and starts == [(0, httpx.URL(PDF))]
    if existing_target:
        assert target.read_bytes() == prior
    else:
        assert not target.exists()
    assert isinstance(after, RuntimeError) and "release could not be confirmed" in str(after)
    assert "stream cleanup failed after release" in caplog.text


async def test_cancelled_metadata_cleanup_error_is_not_retried(clock, transport, caplog):
    started, cleaning, release = (asyncio.Event() for _ in range(3))
    starts = []

    async def handle(request):
        starts.append((clock.now, request.url.params["search_query"]))
        if len(starts) == 1:
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cleaning.set()
                await release.wait()
                raise OSError("pre-header cleanup failed")
        return httpx.Response(200, text=ATOM)

    transport(handle)
    retriever = ArxivRetriever(max_retries=2, backoff_factor=0)
    async with asyncio.timeout(3):
        cancelled = asyncio.create_task(retriever.search("cancelled"))
        await started.wait()
        cancelled.cancel("original metadata cancellation")
        await cleaning.wait()
        next_request = asyncio.create_task(retriever.search("wait for cleanup"))
        try:
            cancelled.cancel("repeated cancellation")
            await tick()
            assert starts == [(0, "cancelled")] and not cancelled.done()
        finally:
            release.set()
            outcome, after = await asyncio.gather(cancelled, next_request, return_exceptions=True)

    assert isinstance(outcome, asyncio.CancelledError), (outcome, starts)
    assert starts == [(0, "cancelled")]
    assert isinstance(after, RuntimeError) and "release could not be confirmed" in str(after)
    assert "pre-header cleanup failed" in caplog.text


async def test_cancelled_metadata_with_confirmed_cleanup_allows_spaced_request(clock, transport):
    started, cleaning, release, closed = (asyncio.Event() for _ in range(4))
    starts = []

    async def handle(request):
        starts.append((clock.now, request.url.params["search_query"]))
        if len(starts) == 1:
            started.set()
            try:
                await asyncio.Future()
            finally:
                cleaning.set()
                await release.wait()
                closed.set()
        assert closed.is_set()
        return httpx.Response(200, text=ATOM)

    transport(handle)
    retriever = ArxivRetriever(max_retries=1, backoff_factor=0)
    async with asyncio.timeout(3):
        cancelled = asyncio.create_task(retriever.search("cancelled"))
        await started.wait()
        cancelled.cancel()
        await cleaning.wait()
        following = asyncio.create_task(retriever.search("healthy"))
        try:
            await tick()
            assert starts == [(0, "cancelled")]
        finally:
            release.set()
            outcome, healthy = await asyncio.gather(cancelled, following, return_exceptions=True)
    assert isinstance(outcome, asyncio.CancelledError)
    assert healthy[0].title == "Offline title"
    assert starts == [(0, "cancelled"), (3, "healthy")]


async def test_uncancelled_errors_retry_and_propagate(clock, transport):
    starts = []
    failures = [httpx.ReadTimeout("mock timeout"), httpx.ConnectError("ordinary failure")]

    async def handle(request):
        starts.append(clock.now)
        if len(starts) <= 2:
            raise failures[len(starts) - 1]
        return httpx.Response(200, text=ATOM)

    transport(handle)
    retriever = ArxivRetriever(max_retries=2, backoff_factor=0)
    with pytest.raises(httpx.ConnectError) as caught:
        await retriever.search("uncancelled")
    assert caught.value is failures[1]
    assert await retriever.search("healthy")
    assert starts == [0, 3, 6]


async def test_failed_client_shutdown_preserves_cancellation_and_blocks_admission(
    clock, monkeypatch, caplog
):
    started = asyncio.Event()
    starts = []
    shutdowns = 0
    client = httpx.AsyncClient

    async def handle(request):
        starts.append(clock.now)
        started.set()
        await asyncio.Future()

    class FailingShutdown(httpx.MockTransport):
        async def aclose(self):
            nonlocal shutdowns
            shutdowns += 1
            raise OSError("client shutdown failed")

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: client(transport=FailingShutdown(handle), **kwargs)
    )
    retriever = ArxivRetriever(max_retries=1, backoff_factor=0)
    async with asyncio.timeout(3):
        cancelled = asyncio.create_task(retriever.search("cancelled"))
        await started.wait()
        cancelled.cancel("cancel before headers")
        with pytest.raises(asyncio.CancelledError, match="cancel before headers"):
            await cancelled
        # The rejected operation uses an unused client with ordinary cleanup.
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs),
        )
        with pytest.raises(RuntimeError, match="release could not be confirmed"):
            await retriever.search("blocked")
    assert starts == [0] and shutdowns == 1
    assert "client shutdown failed" in caplog.text
