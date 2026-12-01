import asyncio

import httpx
import pytest

from sera.ingestion.arxiv_retriever import ArxivRetriever
from sera.services import arxiv_rate_limiter as rate
from sera.services.pdf_downloader import DownloadError, PDFDownloader

pytestmark = pytest.mark.asyncio

API = "https://export.arxiv.org/api/query"
PDF = "https://arxiv.org/pdf/1234.5678"
PDF_BYTES = b"%PDF-1.4\nbody"
ATOM = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>https://arxiv.org/abs/1234.5678</id><title>Offline title</title>
<summary>Offline abstract</summary><link href="https://arxiv.org/pdf/1234.5678"/>
</entry></feed>"""


class Clock:
    def __init__(self):
        self.now = 0.0

    def read(self):
        return self.now

    async def pause(self, delay):
        # Wake early until the requested start time is within one step.
        self.now += min(delay, 0.75)
        await asyncio.sleep(0)


@pytest.fixture
def clock(monkeypatch):
    fake = Clock()
    monkeypatch.setattr(rate, "_limiter", rate.ArxivRateLimiter(clock=fake.read, pause=fake.pause))
    return fake


@pytest.fixture
def transport(monkeypatch):
    client = httpx.AsyncClient

    def install(handler):
        mock = httpx.MockTransport(handler)
        monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(transport=mock, **kwargs))

    return install


class HeldStream(httpx.AsyncByteStream):
    def __init__(self, *, hold_body=False):
        self.hold_body = hold_body
        self.reading = asyncio.Event()
        self.closing = asyncio.Event()
        self.release_body = asyncio.Event()
        self.release_close = asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        self.reading.set()
        if self.hold_body:
            await self.release_body.wait()
        yield PDF_BYTES

    async def aclose(self):
        self.closing.set()
        await self.release_close.wait()
        self.closed = True


async def tick():
    for _ in range(5):
        await asyncio.sleep(0)


async def test_concurrent_retriever_instances_share_starts_and_retry_free_policy(clock, transport):
    starts = []
    active = peak = 0

    async def handle(request):
        nonlocal active, peak
        starts.append((clock.now, request.url))
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return httpx.Response(200, text=ATOM)

    transport(handle)
    # A configured endpoint is still a metadata request and shares admission.
    first = ArxivRetriever()
    second = ArxivRetriever(base_url="https://metadata.example/test")
    search, metadata, other = await asyncio.gather(
        first.search("topic"), second.fetch_metadata("1234.5678"), first.search("other")
    )
    assert search[0].paper_id == metadata.paper_id == other[0].paper_id
    assert any(url.params.get("id_list") == "1234.5678" for _, url in starts)
    assert [at for at, _ in starts] == [0, 3, 6]
    assert peak == 1


async def test_stream_holds_admission_through_slow_close_and_idle_is_free(
    clock, transport, tmp_path
):
    starts = []
    stream = HeldStream()

    async def handle(request):
        starts.append(clock.now)
        if request.url.path.startswith("/pdf"):
            return httpx.Response(200, stream=stream)
        assert stream.closed
        return httpx.Response(200, text=ATOM)

    transport(handle)
    async with asyncio.timeout(3):
        download = asyncio.create_task(PDFDownloader(tmp_path, max_retries=1).fetch("p", PDF))
        await stream.closing.wait()
        assert not (tmp_path / "p.pdf").exists()
        metadata = asyncio.create_task(ArxivRetriever(max_retries=1, backoff_factor=0).search("q"))
        try:
            await tick()
            assert starts == [0]
            clock.now = 5
        finally:
            stream.release_close.set()
            path, _ = await asyncio.gather(download, metadata, return_exceptions=True)
        assert path.read_bytes() == PDF_BYTES
        assert not (tmp_path / "p.pdf.part").exists()
        assert starts == [0, 5]
        clock.now = 20
        await ArxivRetriever().search("idle")
        assert starts == [0, 5, 20]


async def test_redirect_hops_meter_destination_and_preserve_httpx_cookies(
    clock, transport, tmp_path
):
    starts = []

    async def handle(request):
        starts.append((clock.now, request.url.host, request.url.path))
        if request.url.path == "/pdf/1234.5678":
            return httpx.Response(
                302, headers={"Location": "/redirect", "Set-Cookie": "test=offline; Path=/"}
            )
        if request.url.path == "/redirect":
            assert request.headers.get("Cookie") == "test=offline"
            return httpx.Response(307, headers={"Location": "https://cdn.example/hop"})
        if request.url.host == "cdn.example":
            return httpx.Response(302, headers={"Location": "https://export.arxiv.org/final"})
        return httpx.Response(200, content=PDF_BYTES)

    transport(handle)
    path = await PDFDownloader(tmp_path, max_retries=1, backoff_factor=0).fetch("p", PDF)
    assert path.read_bytes() == PDF_BYTES
    assert starts == [
        (0, "arxiv.org", "/pdf/1234.5678"),
        (3, "arxiv.org", "/redirect"),
        (3, "cdn.example", "/hop"),
        (6, "export.arxiv.org", "/final"),
    ]


async def test_redirect_limit_is_preserved(clock, transport, tmp_path):
    starts = []

    async def handle(request):
        starts.append(clock.now)
        return httpx.Response(302, headers={"Location": "/loop"})

    transport(handle)
    with pytest.raises(DownloadError) as caught:
        await PDFDownloader(tmp_path, max_retries=1, backoff_factor=0).fetch("p", PDF)
    assert isinstance(caught.value.__cause__, httpx.TooManyRedirects)
    assert starts == list(range(0, 63, 3))


async def test_timeouts_status_errors_and_retries_are_individually_admitted(
    clock, transport, tmp_path
):
    starts = []

    async def handle(request):
        starts.append(clock.now)
        match len(starts):
            case 1:
                raise httpx.ReadTimeout("offline timeout", request=request)
            case 2:
                return httpx.Response(503)
            case 3:
                return httpx.Response(200, text=ATOM)
            case 4:
                raise httpx.ConnectError("offline failure", request=request)
            case _:
                return httpx.Response(200, content=PDF_BYTES)

    transport(handle)
    assert await ArxivRetriever(backoff_factor=0).search("retry")
    path = await PDFDownloader(tmp_path, backoff_factor=0).fetch("retry", PDF)
    assert path.read_bytes() == PDF_BYTES
    assert starts == [0, 3, 6, 9, 12]


async def test_waiting_task_cancellation_allows_next_without_burst(clock, transport):
    sleeping = asyncio.Event()
    hold = asyncio.Event()
    starts = []

    async def pause(delay):
        sleeping.set()
        await hold.wait()
        await clock.pause(delay)

    rate._limiter = rate.ArxivRateLimiter(clock=clock.read, pause=pause)

    async def handle(request):
        starts.append(clock.now)
        return httpx.Response(200, text=ATOM)

    transport(handle)
    retriever = ArxivRetriever()
    await retriever.search("first")
    waiting = asyncio.create_task(retriever.search("cancel while waiting"))
    try:
        await tick()
        assert sleeping.is_set()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
    finally:
        if not waiting.done():
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)
        hold.set()
    await retriever.search("healthy")
    assert starts == [0, 3]


@pytest.mark.parametrize("during_body", [True, False], ids=["body", "eof-close"])
async def test_cancelled_stream_keeps_admission_until_close_finishes(
    clock, transport, tmp_path, during_body
):
    starts = []
    stream = HeldStream(hold_body=during_body)

    async def handle(request):
        starts.append(clock.now)
        if request.url == httpx.URL(PDF):
            return httpx.Response(200, stream=stream)
        assert stream.closed
        return httpx.Response(200, text=ATOM)

    transport(handle)
    async with asyncio.timeout(3):
        download = asyncio.create_task(PDFDownloader(tmp_path).fetch("p", PDF))
        event = stream.reading if during_body else stream.closing
        await event.wait()
        download.cancel()
        # In the body case cancellation must begin resource cleanup.
        await stream.closing.wait()
        metadata = asyncio.create_task(
            ArxivRetriever(max_retries=1, backoff_factor=0).search("next")
        )
        try:
            await tick()
            download.cancel()
            await tick()
            assert starts == [0]
            assert not download.done()
        finally:
            stream.release_close.set()
            outcomes = await asyncio.gather(download, metadata, return_exceptions=True)
        assert isinstance(outcomes[0], asyncio.CancelledError)
        assert isinstance(outcomes[1], list)
        assert stream.closed and starts == [0, 3]
        assert not (tmp_path / "p.pdf").exists()


async def test_cached_pdf_avoids_network_admission_and_bad_pdf_is_not_published(
    clock, transport, tmp_path
):
    starts = []

    async def handle(request):
        starts.append(clock.now)
        if request.url.path == "/invalid":
            return httpx.Response(200, content=b"not a PDF")
        return httpx.Response(200, text=ATOM)

    transport(handle)
    downloader = PDFDownloader(tmp_path, max_retries=1, backoff_factor=0)
    cached = tmp_path / "cached.pdf"
    cached.write_bytes(PDF_BYTES)
    assert await downloader.fetch("cached", PDF) == cached
    assert not starts and clock.now == 0
    with pytest.raises(DownloadError):
        await downloader.fetch("invalid", "https://arxiv.org/invalid")
    assert not (tmp_path / "invalid.pdf").exists()
    assert not (tmp_path / "invalid.pdf.part").exists()
    await ArxivRetriever().search("after invalid PDF")
    assert starts == [0, 3]


async def test_declared_oversize_preserves_existing_published_pdf(clock, transport, tmp_path):
    async def handle(request):
        return httpx.Response(200, headers={"Content-Length": str(1024**2 + 1)}, content=PDF_BYTES)

    transport(handle)
    target = tmp_path / "p.pdf"
    target.write_bytes(PDF_BYTES)
    with pytest.raises(DownloadError):
        await PDFDownloader(tmp_path, max_size_mb=1, max_retries=1, backoff_factor=0).fetch(
            "p", PDF, force=True
        )
    assert target.read_bytes() == PDF_BYTES
    assert not (tmp_path / "p.pdf.part").exists()


async def test_active_send_drains_transport_cleanup_under_repeated_cancel(clock, transport):
    started = asyncio.Event()
    cleaning = asyncio.Event()
    release = asyncio.Event()
    starts = []
    closed = False

    async def handle(request):
        nonlocal closed
        starts.append(clock.now)
        if len(starts) != 1:
            assert closed
            return httpx.Response(200, text=ATOM)
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cleaning.set()
            await release.wait()
            closed = True
            raise

    transport(handle)
    async with asyncio.timeout(3):
        retriever = ArxivRetriever(max_retries=1, backoff_factor=0)
        first = asyncio.create_task(retriever.search("cancel during send"))
        await started.wait()
        first.cancel()
        await cleaning.wait()
        second = asyncio.create_task(retriever.search("next"))
        try:
            first.cancel()
            await tick()
            assert not first.done()
            assert starts == [0]
        finally:
            release.set()
            outcomes = await asyncio.gather(first, second, return_exceptions=True)
        assert isinstance(outcomes[0], asyncio.CancelledError)
        assert isinstance(outcomes[1], list)
        assert closed and starts == [0, 3]
