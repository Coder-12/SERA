import asyncio

import httpcore
import httpx
import pytest

from sera.ingestion.arxiv_retriever import ArxivRetriever
from sera.services.pdf_downloader import DownloadError, PDFDownloader
from tests.ingestion import test_arxiv_rate_limiter as limiter_tests
from tests.ingestion.test_arxiv_rate_limiter import ATOM, PDF

clock = limiter_tests.clock


class SyntheticStream(httpcore.AsyncNetworkStream):
    def __init__(self, network, resource):
        self.network = network
        self.resource = resource
        self.sent_body = False

    async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        return self

    async def write(self, buffer, timeout=None):
        if buffer.startswith(b"GET "):
            self.network.request_lines.append(buffer.split(b"\r\n", 1)[0])

    async def read(self, max_bytes, timeout=None):
        if self.resource == 1:
            raise httpcore.ReadTimeout("synthetic timeout before headers")
        if self.sent_body:
            return b""
        self.sent_body = True
        body = ATOM.encode()
        return b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body)

    async def aclose(self):
        self.network.close_attempts.append(self.resource)
        if self.resource == 1 and self.network.fail_close:
            raise OSError("synthetic opaque close failure")
        self.network.active.remove(self.resource)


class SyntheticNetwork(httpcore.AsyncNetworkBackend):
    def __init__(self, clock, fail_close):
        self.clock = clock
        self.fail_close = fail_close
        self.active = set()
        self.starts = []
        self.request_lines = []
        self.close_attempts = []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.starts.append((self.clock.now, tuple(sorted(self.active))))
        resource = len(self.starts)
        self.active.add(resource)
        return SyntheticStream(self, resource)


def install_network(monkeypatch, network):
    client_type = httpx.AsyncClient

    def client_for_test(**kwargs):
        transport = httpx.AsyncHTTPTransport(limits=kwargs["limits"], trust_env=False)
        # Only the network backend is synthetic. Connection lifecycle and exception
        # mapping run through the pinned HTTPX/httpcore transport and pool.
        transport._pool._network_backend = network
        return client_type(transport=transport, trust_env=False, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_for_test)


@pytest.mark.asyncio
async def test_opaque_preheader_close_error_blocks_retry_and_later_requests(
    clock, monkeypatch, tmp_path, caplog
):
    network = SyntheticNetwork(clock, fail_close=True)
    install_network(monkeypatch, network)
    retriever = ArxivRetriever(max_retries=2, backoff_factor=0)
    async with asyncio.timeout(3):
        outcome = (
            await asyncio.gather(retriever.search("preheader timeout"), return_exceptions=True)
        )[0]
        assert (network.starts, network.active) == ([(0, ())], {1}), (
            f"Start and earlier active resources: {network.starts}; "
            f"active: {network.active}; outcome: {outcome!r}"
        )
        assert isinstance(outcome, RuntimeError)
        assert "release could not be confirmed" in str(outcome)
        assert "synthetic opaque close failure" in caplog.text
        # A different client and an applicable PDF request must also be rejected.
        clock.now = 20
        assert (
            await ArxivRetriever(max_retries=1, backoff_factor=0).fetch_metadata("1234.5678")
            is None
        )
        with pytest.raises(DownloadError) as caught:
            await PDFDownloader(tmp_path, max_retries=1, backoff_factor=0).fetch("blocked", PDF)
        assert "release could not be confirmed" in str(caught.value.__cause__)
    assert network.starts == [(0, ())]
    assert len(network.request_lines) == 1 and network.close_attempts == [1]
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_typed_preheader_timeout_with_successful_close_retries_at_deadline(
    clock, monkeypatch
):
    network = SyntheticNetwork(clock, fail_close=False)
    install_network(monkeypatch, network)
    async with asyncio.timeout(3):
        metadata = await ArxivRetriever(max_retries=2, backoff_factor=0).search(
            "timeout then retry"
        )
    assert metadata[0].title == "Offline title"
    assert network.starts == [(0, ()), (3, ())]
    assert len(network.request_lines) == 2 and network.close_attempts == [1, 2]
    assert not network.active
