import os

import anthropic
import httpx
from aidial_client import AsyncDialClientPool
from anthropic import AsyncAnthropicFoundry, AsyncAnthropicVertex
from google.genai.client import Client as GenAIClient
from google.genai.types import HttpOptions, HttpRetryOptions
from mistralai.gcp.client import MistralGCP

from aidial_adapter_vertexai.gcp_credentials import get_gcp_credentials
from aidial_adapter_vertexai.utils.azure_auth import get_azure_access_token
from aidial_adapter_vertexai.utils.cache import cache
from aidial_adapter_vertexai.utils.constants import (
    ANTHROPIC_MAX_RETRY_ATTEMPTS,
    DEFAULT_PROJECT_ENV_VAR,
    DEFAULT_REGION_ENV_VAR,
    DEPRECATED_DEFAULT_REGION_ENV_VAR,
    GOOGLE_GENAI_MAX_RETRY_ATTEMPTS,
    HTTP_CONNECT_TIMEOUT,
    HTTP_MAX_CONNECTIONS,
    HTTP_MAX_KEEPALIVE_CONNECTIONS,
    HTTP_POOL_TIMEOUT,
    HTTP_READ_TIMEOUT,
    HTTP_TRANSPORT,
    HTTP_WRITE_TIMEOUT,
)
from aidial_adapter_vertexai.utils.httpx import (
    SharedAiohttpClient,
    SharedAiohttpTransport,
    SharedAsyncClient,
)
from aidial_adapter_vertexai.utils.log_config import app_logger as log


def get_default_region() -> str | None:
    return os.getenv(DEFAULT_REGION_ENV_VAR) or os.getenv(
        DEPRECATED_DEFAULT_REGION_ENV_VAR
    )


def get_default_project() -> str | None:
    return os.getenv(DEFAULT_PROJECT_ENV_VAR)


def check_default_config():
    if os.getenv(DEPRECATED_DEFAULT_REGION_ENV_VAR):
        log.warning(
            f"{DEPRECATED_DEFAULT_REGION_ENV_VAR!r} is deprecated, "
            f"use {DEFAULT_REGION_ENV_VAR!r} instead."
        )


async def _close_genai_client(client: GenAIClient) -> None:
    await client.aio.aclose()


@cache(_close_genai_client)
async def get_genai_client(project: str, location: str) -> GenAIClient:
    opts = HttpOptions(
        httpx_async_client=await get_httpx_client(),
        retry_options=HttpRetryOptions(
            attempts=1 + GOOGLE_GENAI_MAX_RETRY_ATTEMPTS
        ),
    )
    return GenAIClient(
        vertexai=True,
        project=project,
        location=location,
        credentials=await get_gcp_credentials(),
        http_options=opts,
    )


async def _close_anthropic_client(client: AsyncAnthropicVertex) -> None:
    await client.close()


@cache(_close_anthropic_client)
async def get_anthropic_vertex_client(
    project: str, region: str
) -> AsyncAnthropicVertex:
    # The copies made by with_options() inherit these credentials;
    # left unset, every copy would load and refresh its own.
    return AsyncAnthropicVertex(
        project_id=project,
        region=region,
        http_client=await get_httpx_client(),
        max_retries=ANTHROPIC_MAX_RETRY_ATTEMPTS,
        credentials=await get_gcp_credentials(),
    )


async def _close_httpx_client(client: httpx.AsyncClient) -> None:
    await client.aclose()


@cache(_close_httpx_client)
async def get_httpx_client() -> httpx.AsyncClient:
    log.info(f"Upstream HTTP transport: {HTTP_TRANSPORT}")
    if HTTP_TRANSPORT == "aiohttp":
        return SharedAiohttpClient(
            follow_redirects=True,
            timeout=_get_http_timeouts(),
            limits=_get_http_limits(),
            transport=SharedAiohttpTransport(limits=_get_http_limits()),
        )
    return SharedAsyncClient(
        follow_redirects=True,
        timeout=_get_http_timeouts(),
        limits=_get_http_limits(),
    )


async def get_anthropic_foundry_client(
    api_key: str | None, base_url: str
) -> AsyncAnthropicFoundry:
    token_provider = get_azure_access_token if api_key is None else None
    return AsyncAnthropicFoundry(
        api_key=api_key,
        base_url=base_url,
        azure_ad_token_provider=token_provider,
        http_client=await get_httpx_client(),
        max_retries=ANTHROPIC_MAX_RETRY_ATTEMPTS,
    )


async def _close_mistral_gcp_client(client: MistralGCP):
    if client.sdk_configuration.async_client:
        await client.sdk_configuration.async_client.aclose()


@cache(_close_mistral_gcp_client)
async def get_mistral_gcp_client(project_id: str, region: str) -> MistralGCP:
    # MistralGCP takes no credentials: an empty access token skips loading
    # its own ones (blocking, on the event loop) and lets it fall back on
    # the shared ones set below.
    client = MistralGCP(
        project_id=project_id,
        region=region,
        access_token="",
        async_client=await get_httpx_client(),
    )
    client._credentials = await get_gcp_credentials()
    return client


async def _close_dial_client_pool(pool: AsyncDialClientPool) -> None:
    await pool.aclose()


@cache(_close_dial_client_pool)
async def get_dial_client_pool() -> AsyncDialClientPool:
    return AsyncDialClientPool()


def _get_http_limits() -> httpx.Limits:
    return httpx.Limits(
        max_connections=HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=HTTP_MAX_KEEPALIVE_CONNECTIONS,
    )


def _get_http_timeouts() -> httpx.Timeout:
    timeout = httpx.Timeout(
        connect=HTTP_CONNECT_TIMEOUT,
        read=HTTP_READ_TIMEOUT,
        write=HTTP_WRITE_TIMEOUT,
        pool=HTTP_POOL_TIMEOUT,
    )

    if timeout == anthropic._constants.DEFAULT_TIMEOUT:
        # Providing a timeout marginally different from the default Anthropic timeout
        # in order to disable the check that throws an error when
        # stream=False & max_tokens>=128K/6:
        # https://github.com/anthropics/anthropic-sdk-python/blob/f5bdf5137cc3da4d3663aedb8c63d54652981c3b/src/anthropic/resources/beta/messages/messages.py#L2175-L2176
        timeout_dict = timeout.as_dict()
        timeout_dict["connect"] *= 1.0001  # type: ignore
        timeout = httpx.Timeout(**timeout_dict)

    return timeout
