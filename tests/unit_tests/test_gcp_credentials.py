import asyncio
import datetime

import pytest
from google.auth.credentials import Credentials

from aidial_adapter_vertexai import gcp_credentials
from aidial_adapter_vertexai.clients import (
    get_anthropic_vertex_client,
    get_genai_client,
    get_httpx_client,
    get_mistral_gcp_client,
)
from aidial_adapter_vertexai.gcp_credentials import (
    close_gcp_credentials,
    get_gcp_credentials,
)


class _FakeCredentials(Credentials):
    def __init__(self, lifetime: datetime.timedelta, failures: int = 0):
        super().__init__()
        self.lifetime = lifetime
        self.failures = failures
        self.refresh_count = 0

    def refresh(self, request) -> None:
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("IAM is down")
        self.refresh_count += 1
        self.token = f"token-{self.refresh_count}"
        self.expiry = gcp_credentials._utcnow() + self.lifetime


@pytest.fixture
async def fake_creds(monkeypatch: pytest.MonkeyPatch):
    await close_gcp_credentials()
    creds = _FakeCredentials(lifetime=datetime.timedelta(hours=1))
    monkeypatch.setattr(gcp_credentials, "_load_credentials", lambda: creds)
    yield creds
    await get_genai_client.clear()
    await get_anthropic_vertex_client.clear()
    await get_mistral_gcp_client.clear()
    await close_gcp_credentials()
    await get_httpx_client.clear()


async def _wait_for(predicate, timeout: float = 5.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.01)


async def test_credentials_are_loaded_once(fake_creds: _FakeCredentials):
    results = await asyncio.gather(*(get_gcp_credentials() for _ in range(10)))

    assert all(creds is fake_creds for creds in results)
    assert fake_creds.refresh_count == 1


async def test_all_clients_share_the_credentials(fake_creds: _FakeCredentials):
    genai = await get_genai_client("project-a", "us-central1")
    anthropic = await get_anthropic_vertex_client("project-b", "us-east5")
    mistral = await get_mistral_gcp_client("project-c", "europe-west4")

    assert genai._api_client._credentials is fake_creds
    assert anthropic.credentials is fake_creds
    assert mistral.sdk_configuration.security().api_key == "token-1"  # type: ignore
    assert fake_creds.refresh_count == 1


async def test_anthropic_client_copies_reuse_the_credentials(
    fake_creds: _FakeCredentials,
):
    # Every request carrying GCP labels uses a with_options() copy
    client = await get_anthropic_vertex_client("project", "us-east5")
    copies = [
        client.with_options(default_headers={"X-Vertex-AI-Labels": str(i)})
        for i in range(20)
    ]

    tokens = await asyncio.gather(
        *(copy._ensure_access_token() for copy in copies)
    )

    assert set(tokens) == {"token-1"}
    assert all(copy.credentials is fake_creds for copy in copies)
    assert fake_creds.refresh_count == 1


async def test_credentials_are_refreshed_ahead_of_expiry(
    monkeypatch: pytest.MonkeyPatch, fake_creds: _FakeCredentials
):
    monkeypatch.setattr(
        gcp_credentials, "_MIN_REFRESH_DELAY", datetime.timedelta(0)
    )
    # The first token is due for refresh right away, the next one in 45 min
    fake_creds.lifetime = gcp_credentials.REFRESH_LEAD

    await get_gcp_credentials()
    fake_creds.lifetime = datetime.timedelta(hours=1)
    await _wait_for(lambda: fake_creds.refresh_count == 2)

    assert fake_creds.token == "token-2"  # noqa: S105
    assert not fake_creds.expired


async def test_failed_refresh_is_retried(
    monkeypatch: pytest.MonkeyPatch, fake_creds: _FakeCredentials
):
    monkeypatch.setattr(
        gcp_credentials, "_MIN_REFRESH_DELAY", datetime.timedelta(0)
    )
    monkeypatch.setattr(gcp_credentials, "_RETRY_DELAYS", (0.0,))
    fake_creds.lifetime = gcp_credentials.REFRESH_LEAD

    await get_gcp_credentials()
    fake_creds.lifetime = datetime.timedelta(hours=1)
    fake_creds.failures = 3
    await _wait_for(lambda: fake_creds.refresh_count == 2)

    assert fake_creds.failures == 0
    assert fake_creds.token == "token-2"  # noqa: S105


async def test_close_stops_the_refresher(fake_creds: _FakeCredentials):
    await get_gcp_credentials()
    shared = await gcp_credentials._get_shared_credentials()
    assert shared.refresher is not None

    await close_gcp_credentials()
    await asyncio.sleep(0)

    assert shared.refresher.cancelled()
