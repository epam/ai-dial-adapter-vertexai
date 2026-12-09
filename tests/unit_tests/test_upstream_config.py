import asyncio
import json

import anthropic
import httpx
import pytest
from aidial_sdk.chat_completion.request import ChatCompletionRequest
from aiohttp import web
from anthropic import AsyncAnthropic, AsyncAnthropicVertex
from google.genai.client import Client as GenAIClient
from google.genai.types import HttpOptions
from google.oauth2.credentials import Credentials
from httpx_aiohttp import AiohttpTransport
from mistralai.client import Mistral

import aidial_adapter_vertexai.anthropic_passthrough as passthrough_module
import aidial_adapter_vertexai.upstream_config as upstream_config_module
from aidial_adapter_vertexai.chat.claude.adapter import (
    ClaudeChatCompletionAdapter,
)
from aidial_adapter_vertexai.chat.errors import UserError
from aidial_adapter_vertexai.chat.gemini.adapter import (
    GeminiGenAIChatCompletionAdapter,
)
from aidial_adapter_vertexai.chat.gemini.generation_config import (
    to_genai_http_options,
)
from aidial_adapter_vertexai.chat.static_tools import StaticToolsConfig
from aidial_adapter_vertexai.chat.tools import ToolsConfig
from aidial_adapter_vertexai.clients import get_httpx_client
from aidial_adapter_vertexai.deployments import ChatCompletionDeployment
from aidial_adapter_vertexai.dial_api.exceptions import to_dial_exception
from aidial_adapter_vertexai.dial_api.request import ModelParameters
from aidial_adapter_vertexai.upstream_config import (
    _ApiKeyUpstreamConfig,
    _CloudUpstreamConfig,
    parse_upstream_config,
)
from aidial_adapter_vertexai.utils.adapter_deployment import AdapterDeployment
from aidial_adapter_vertexai.utils.constants import (
    HTTP_MAX_CONNECTIONS,
    HTTP_MAX_KEEPALIVE_CONNECTIONS,
    HTTP_POOL_TIMEOUT,
    HTTP_TRANSPORT,
)
from aidial_adapter_vertexai.utils.httpx import SharedAiohttpTransport


class _RequestStub:
    def __init__(self, headers: dict[str, str], body: dict | None = None):
        self.headers = headers
        self.body = body

    async def json(self) -> dict | None:
        return self.body


def _fake_get_genai_client(called: dict[str, str]):
    async def _wrapped(project: str, location: str):
        called["project"] = project
        called["location"] = location
        return object()

    return _wrapped


async def test_parse_upstream_config_returns_mistral_client_for_api_key():
    request = _RequestStub(headers={"x-upstream-key": "test-key"})

    config = parse_upstream_config(request)  # type: ignore[arg-type]
    client = await config.get_mistral_client()

    assert isinstance(client, Mistral)


async def test_parse_upstream_config_uses_region_and_project_from_header(
    monkeypatch,
):
    called: dict[str, str] = {}

    monkeypatch.setattr(
        upstream_config_module,
        "get_genai_client",
        _fake_get_genai_client(called),
    )
    request = _RequestStub(
        headers={
            "x-upstream-extra-data": '{"region":"eu","project":"my-project"}'
        }
    )

    config = parse_upstream_config(request)  # type: ignore[arg-type]
    await config.get_genai_client()

    assert called == {"project": "my-project", "location": "eu"}


async def test_parse_upstream_config_falls_back_to_default_env(
    monkeypatch,
):
    called: dict[str, str] = {}

    monkeypatch.setenv("GCP_DEFAULT_REGION", "global")
    monkeypatch.setenv("GCP_PROJECT_ID", "project_id")
    monkeypatch.setattr(
        upstream_config_module,
        "get_genai_client",
        _fake_get_genai_client(called),
    )
    request = _RequestStub(headers={})

    config = parse_upstream_config(request)  # type: ignore[arg-type]
    await config.get_genai_client()

    assert called == {"project": "project_id", "location": "global"}


async def test_api_key_anthropic_client_uses_shared_httpx_client():
    config = _ApiKeyUpstreamConfig(api_key="test-key")
    client: AsyncAnthropic = await config.get_anthropic_client()
    assert client._client is await get_httpx_client()


async def test_api_key_genai_client_uses_shared_httpx_client():
    config = _ApiKeyUpstreamConfig(api_key="test-key")
    client: GenAIClient = await config.get_genai_client()
    assert client._api_client._async_httpx_client is await get_httpx_client()


async def test_api_key_mistral_client_uses_shared_httpx_client():
    config = _ApiKeyUpstreamConfig(api_key="test-key")
    client: Mistral = await config.get_mistral_client()
    assert client.sdk_configuration.async_client is await get_httpx_client()


async def test_genai_client_doesnt_disable_shared_httpx_timeouts():
    # The GenAI SDK explicitly passes `timeout=None` to the httpx client,
    # which would otherwise disable all the timeouts of the shared client.
    timeouts: list[dict | None] = []

    class _SpyTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(
            self, request: httpx.Request
        ) -> httpx.Response:
            timeouts.append(request.extensions.get("timeout"))
            return httpx.Response(200, json={"candidates": []})

    shared_client = await get_httpx_client()
    client = GenAIClient(
        api_key="test-key",
        http_options=HttpOptions(
            httpx_async_client=type(shared_client)(
                transport=_SpyTransport(), timeout=shared_client.timeout
            )
        ),
    )

    await client.aio.models.generate_content(
        model="gemini-2.5-flash", contents="hello"
    )

    assert timeouts == [shared_client.timeout.as_dict()]


async def test_shared_httpx_client_uses_configured_connection_limits():
    client = await get_httpx_client()
    transport = client._transport  # type: ignore[attr-defined]
    if HTTP_TRANSPORT == "aiohttp":
        assert isinstance(transport, SharedAiohttpTransport)
        assert transport.limits.max_connections == HTTP_MAX_CONNECTIONS
    else:
        pool = transport._pool  # type: ignore[attr-defined]
        assert pool._max_connections == HTTP_MAX_CONNECTIONS
        assert pool._max_keepalive_connections == HTTP_MAX_KEEPALIVE_CONNECTIONS


async def test_aiohttp_pool_exhaustion_is_pool_timeout(unused_tcp_port: int):
    release = asyncio.Event()

    async def slow(_: web.Request) -> web.Response:
        await release.wait()
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/", slow)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()

    client = httpx.AsyncClient(
        transport=SharedAiohttpTransport(
            limits=httpx.Limits(max_connections=1)
        ),
        timeout=httpx.Timeout(5.0, pool=0.2),
    )
    url = f"http://127.0.0.1:{unused_tcp_port}/"
    holder = asyncio.create_task(client.get(url))
    try:
        await asyncio.sleep(0.1)  # the only connection is now in use

        with pytest.raises(httpx.PoolTimeout) as exc_info:
            await client.get(url)
        assert to_dial_exception(exc_info.value).status_code == 503
    finally:
        release.set()
        assert (await holder).status_code == 200
        await client.aclose()
        await runner.cleanup()


async def test_aiohttp_honors_proxy_env_vars(
    unused_tcp_port: int, monkeypatch: pytest.MonkeyPatch
):
    async def proxy(request: web.Request) -> web.Response:
        return web.Response(text=f"proxied {request.url}")

    app = web.Application()
    app.router.add_get("/", proxy)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()

    for name in ["NO_PROXY", "no_proxy", "http_proxy"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{unused_tcp_port}")

    client = httpx.AsyncClient(transport=SharedAiohttpTransport())
    try:
        response = await client.get("http://upstream.invalid/")
    finally:
        await client.aclose()
        await runner.cleanup()

    assert response.text == "proxied http://upstream.invalid/"


async def test_aiohttp_connect_timeout_without_queueing_stays_connect_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    async def _connect_timeout(self, request: httpx.Request):
        raise httpx.ConnectTimeout("slow connect", request=request)

    monkeypatch.setattr(
        AiohttpTransport, "handle_async_request", _connect_timeout
    )
    transport = SharedAiohttpTransport()
    with pytest.raises(httpx.ConnectTimeout) as exc_info:
        await transport.handle_async_request(
            httpx.Request("GET", "http://example.com")
        )
    assert not isinstance(exc_info.value, httpx.PoolTimeout)


async def test_shared_httpx_client_uses_configured_pool_timeout():
    client = await get_httpx_client()
    assert client.timeout.pool == HTTP_POOL_TIMEOUT


def test_pool_timeout_maps_to_503():
    request = httpx.Request("POST", "https://example.com")
    pool_timeout = httpx.PoolTimeout("pool exhausted", request=request)
    try:
        raise anthropic.APITimeoutError(request=request) from pool_timeout
    except anthropic.APITimeoutError as wrapped:
        anthropic_error = wrapped

    for e in [pool_timeout, anthropic_error]:
        assert to_dial_exception(e).status_code == 503


async def test_vertex_ai_headers_are_passed_on_to_genai():
    config = parse_upstream_config(
        _RequestStub(  # type: ignore[arg-type]
            headers={
                "x-upstream-extra-data": '{"region":"eu","project":"p"}',
                "X-Vertex-AI-LLM-Request-Type": "shared",
                "authorization": "secret",
            }
        )
    )

    sent: list[httpx.Headers] = []

    class _SpyTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(
            self, request: httpx.Request
        ) -> httpx.Response:
            sent.append(request.headers)
            return httpx.Response(200, json={"candidates": []})

    client = GenAIClient(
        api_key="test-key",
        http_options=HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=_SpyTransport())
        ),
    )

    await client.aio.models.generate_content(
        model="gemini-2.5-flash",
        contents="hello",
        config={"http_options": to_genai_http_options(config.get_headers())},
    )

    assert sent[0]["x-vertex-ai-llm-request-type"] == "shared"
    assert "authorization" not in sent[0]


async def test_vertex_ai_headers_arent_passed_on_to_other_upstreams():
    config = parse_upstream_config(
        _RequestStub(  # type: ignore[arg-type]
            headers={
                "x-upstream-key": "test-key",
                "X-Vertex-AI-LLM-Request-Type": "shared",
            }
        )
    )

    assert config.get_headers() == {}


class _BodySpyTransport(httpx.AsyncBaseTransport):
    def __init__(self, response: dict):
        self.response = response
        self.requests: list[httpx.Request] = []

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json=self.response)


_CLOUD_HEADERS = {
    "x-upstream-extra-data": '{"region":"us-east5","project":"p"}'
}
_API_KEY_HEADERS = {"x-upstream-key": "test-key"}
_AZURE_FOUNDRY_HEADERS = {
    "x-upstream-key": "test-key",
    "x-upstream-endpoint": "https://foundry/anthropic/v1/messages",
}


def _cloud_config() -> _CloudUpstreamConfig:
    return _CloudUpstreamConfig(region="us-east5", project="p")


@pytest.mark.parametrize(
    ("headers", "supported"),
    [
        (_CLOUD_HEADERS, True),
        (_API_KEY_HEADERS, False),
        (_AZURE_FOUNDRY_HEADERS, False),
    ],
    ids=["cloud", "api_key", "azure_foundry"],
)
def test_only_the_cloud_upstream_supports_labels(
    headers: dict[str, str], supported: bool
):
    config = parse_upstream_config(_RequestStub(headers=headers))  # type: ignore[arg-type]

    assert config.supports_labels() is supported


async def test_gemini_sends_the_labels_in_the_generation_body(
    monkeypatch: pytest.MonkeyPatch,
):
    transport = _BodySpyTransport({"candidates": [], "totalTokens": 1})

    async def _get_genai_client(project: str, location: str) -> GenAIClient:
        return GenAIClient(
            vertexai=True,
            project=project,
            location=location,
            credentials=Credentials(token="test-token"),  # noqa: S106
            http_options=HttpOptions(
                httpx_async_client=httpx.AsyncClient(transport=transport)
            ),
        )

    monkeypatch.setattr(
        upstream_config_module, "get_genai_client", _get_genai_client
    )
    adapter = await GeminiGenAIChatCompletionAdapter.create(
        None,
        AdapterDeployment(
            upstream_deployment_id="gemini-2.5-flash",
            reference_deployment_id=ChatCompletionDeployment.GEMINI_2_5_FLASH,
        ),
        _cloud_config(),
        labels={"project": "acme"},
    )
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hello"}]  # type: ignore
    )
    prompt = await adapter.parse_prompt(
        ModelParameters.create(request),
        ToolsConfig.from_request(request),
        StaticToolsConfig.from_request(request),
        request,
    )
    assert not isinstance(prompt, UserError)

    async for _ in adapter.send_message_async(ModelParameters(), prompt):
        pass
    await adapter.count_prompt_tokens(prompt)

    generate, count_tokens = (
        json.loads(request.content) for request in transport.requests
    )
    assert generate["labels"] == {"project": "acme"}
    # countTokens isn't billed, nor documented to accept labels
    assert "labels" not in count_tokens


_CLAUDE_RESPONSE = {
    "id": "msg",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-4-5",
    "content": [],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
    "input_tokens": 1,
}


def _mock_anthropic_vertex_client(
    monkeypatch: pytest.MonkeyPatch, transport: httpx.AsyncBaseTransport
) -> AsyncAnthropicVertex:
    cached = AsyncAnthropicVertex(
        project_id="p",
        region="us-east5",
        access_token="test-token",  # noqa: S106
        http_client=httpx.AsyncClient(transport=transport),
    )

    async def _get_anthropic_vertex_client(project: str, region: str):
        return cached

    monkeypatch.setattr(
        upstream_config_module,
        "get_anthropic_vertex_client",
        _get_anthropic_vertex_client,
    )
    return cached


@pytest.mark.parametrize(
    ("labels", "header"),
    [
        ({}, None),
        ({"project": "acme"}, "eyJwcm9qZWN0IjogImFjbWUifQ=="),
    ],
)
async def test_claude_sends_the_labels_header(
    monkeypatch: pytest.MonkeyPatch, labels: dict[str, str], header: str | None
):
    transport = _BodySpyTransport(_CLAUDE_RESPONSE)
    cached = _mock_anthropic_vertex_client(monkeypatch, transport)
    adapter = await ClaudeChatCompletionAdapter.create(
        None,
        AdapterDeployment(
            upstream_deployment_id="claude-haiku-4-5@20251001",
            reference_deployment_id=ChatCompletionDeployment.CLAUDE_4_5_HAIKU,
        ),
        _cloud_config(),
        labels=labels,
    )
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hello"}]  # type: ignore
    )
    prompt = await adapter.parse_prompt(
        ModelParameters.create(request),
        ToolsConfig.from_request(request),
        StaticToolsConfig.from_request(request),
        request,
    )
    assert not isinstance(prompt, UserError)

    await adapter.count_prompt_tokens(prompt)

    [request] = transport.requests
    assert request.headers.get("x-vertex-ai-labels") == header
    # The cached client is shared by the requests of all the users
    assert "X-Vertex-AI-Labels" not in cached.default_headers


@pytest.mark.parametrize(
    ("headers", "header"),
    [
        (_CLOUD_HEADERS, "eyJtb2RlbCI6ICJjbGF1ZGUifQ=="),
        (_API_KEY_HEADERS, None),
    ],
    ids=["cloud", "api_key"],
)
async def test_passthrough_sends_the_labels_header(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str], header: str | None
):
    transport = _BodySpyTransport(_CLAUDE_RESPONSE)
    cached = _mock_anthropic_vertex_client(monkeypatch, transport)
    calls: list[tuple] = []

    async def _resolve_labels(api_key, model_id):
        calls.append((api_key, model_id))
        return {"model": model_id}

    monkeypatch.setattr(passthrough_module, "GCP_LABELS", {"model": "x"})
    monkeypatch.setattr(passthrough_module, "resolve_labels", _resolve_labels)
    request = _RequestStub(
        headers={**headers, "Api-Key": "dial-key"}, body={"model": "claude"}
    )

    client = await passthrough_module.get_anthropic_client(request)  # type: ignore[arg-type]

    if header is None:
        # The other upstreams neither resolve the labels nor send them
        assert calls == []
        assert isinstance(client, AsyncAnthropic)
        return

    assert calls == [("dial-key", "claude")]
    await client.messages.create(
        model="claude",
        max_tokens=1,
        messages=[{"role": "user", "content": "hello"}],
    )
    [sent] = transport.requests
    assert sent.headers.get("x-vertex-ai-labels") == header
    # The cached client is shared by the requests of all the users
    assert "X-Vertex-AI-Labels" not in cached.default_headers
