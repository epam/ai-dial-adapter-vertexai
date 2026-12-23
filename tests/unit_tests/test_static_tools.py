import json
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from aidial_sdk.chat_completion.request import (
    AzureChatCompletionRequest,
    ChatCompletionRequest,
    Function,
    StaticFunction,
    StaticTool,
    Tool,
)
from google.genai.client import Client as GenAIClient
from google.genai.types import Candidate as GenAICandidate
from google.genai.types import Content as GenAIContent
from google.genai.types import FunctionCall as GenAIFunctionCall
from google.genai.types import (
    GenerateContentResponse as GenAIGenerateContentResponse,
)
from google.genai.types import HttpOptions
from google.genai.types import Part as GenAIPart
from google.genai.types import ToolCall as GenAIToolCall
from google.genai.types import ToolResponse as GenAIToolResponse
from google.oauth2.credentials import Credentials

from aidial_adapter_vertexai.chat.consumer import Consumer
from aidial_adapter_vertexai.chat.errors import UserError
from aidial_adapter_vertexai.chat.gemini.adapter import (
    GeminiGenAIChatCompletionAdapter,
)
from aidial_adapter_vertexai.chat.gemini.prompt.base import GeminiPromptGenAI
from aidial_adapter_vertexai.chat.gemini.state import MessageState
from aidial_adapter_vertexai.chat.static_tools import StaticToolsConfig
from aidial_adapter_vertexai.chat.tools import ToolsConfig
from aidial_adapter_vertexai.deployments import ChatCompletionDeployment
from aidial_adapter_vertexai.dial_api.request import ModelParameters
from aidial_adapter_vertexai.utils.adapter_deployment import AdapterDeployment


def test_no_tools():
    request = AzureChatCompletionRequest(messages=[])
    config = StaticToolsConfig.from_request(request)
    assert config.functions == []


class _SpyTransport(httpx.AsyncBaseTransport):
    def __init__(self):
        self.bodies: list[dict[str, Any]] = []

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"candidates": [], "totalTokens": 1})


def _http_options(transport: _SpyTransport) -> HttpOptions:
    return HttpOptions(
        httpx_async_client=httpx.AsyncClient(transport=transport)
    )


def _gemini_api_client(transport: _SpyTransport) -> GenAIClient:
    return GenAIClient(
        api_key="test-key", http_options=_http_options(transport)
    )


def _vertex_ai_client(transport: _SpyTransport) -> GenAIClient:
    return GenAIClient(
        vertexai=True,
        project="test-project",
        location="us-central1",
        credentials=Credentials(token="test-token"),  # noqa: S106
        http_options=_http_options(transport),
    )


async def _parse(
    client: GenAIClient, function_names: list[str], static_names: list[str]
) -> tuple[GeminiGenAIChatCompletionAdapter, GeminiPromptGenAI]:
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hello"}],  # type: ignore
        tools=[
            *[
                Tool(type="function", function=Function(name=name))
                for name in function_names
            ],
            *[
                StaticTool(
                    type="static_function",
                    static_function=StaticFunction(name=name),
                )
                for name in static_names
            ],
        ]
        or None,
    )
    adapter = GeminiGenAIChatCompletionAdapter(
        file_storage=None,
        deployment=AdapterDeployment(
            upstream_deployment_id="gemini-2.5-flash",
            reference_deployment_id=ChatCompletionDeployment.GEMINI_2_5_FLASH,
        ),
        client=client,
        headers={},
        labels={},
    )
    prompt = await adapter.parse_prompt(
        ModelParameters.create(request),
        ToolsConfig.from_request(request),
        StaticToolsConfig.from_request(request),
        request,
    )
    assert not isinstance(prompt, UserError)
    return adapter, prompt


def _sent_tools(body: dict[str, Any]) -> list[dict[str, Any]]:
    # The order of tools doesn't matter, function declarations are compared by name
    tools = [
        {
            key: (
                [decl["name"] for decl in value]
                if key == "functionDeclarations"
                else value
            )
            for key, value in tool.items()
        }
        for tool in body.get("tools", [])
    ]
    return sorted(tools, key=json.dumps)


_TOOLS_CASES = pytest.mark.parametrize(
    ("function_names", "static_names", "expected_tools"),
    [
        pytest.param([], [], [], id="no_tools"),
        pytest.param(
            ["weather"],
            [],
            [{"functionDeclarations": ["weather"]}],
            id="function",
        ),
        pytest.param(
            [], ["google_search"], [{"googleSearch": {}}], id="static"
        ),
        pytest.param(
            [],
            ["google_search", "code_execution"],
            [{"googleSearch": {}}, {"codeExecution": {}}],
            id="statics",
        ),
        pytest.param(
            ["weather"],
            ["google_search"],
            [{"functionDeclarations": ["weather"]}, {"googleSearch": {}}],
            id="function+google_search",
        ),
        pytest.param(
            ["weather"],
            ["code_execution"],
            [{"codeExecution": {}}, {"functionDeclarations": ["weather"]}],
            id="function+code_execution",
        ),
        pytest.param(
            ["weather", "news"],
            ["google_search", "code_execution"],
            [
                {"functionDeclarations": ["weather", "news"]},
                {"googleSearch": {}},
                {"codeExecution": {}},
            ],
            id="functions+statics",
        ),
    ],
)


@_TOOLS_CASES
@pytest.mark.parametrize(
    "make_client",
    [_gemini_api_client, _vertex_ai_client],
    ids=["gemini_api", "vertex_ai"],
)
async def test_tools_sent_to_generate_content(
    make_client: Callable[[_SpyTransport], GenAIClient],
    function_names: list[str],
    static_names: list[str],
    expected_tools: list[dict[str, Any]],
):
    transport = _SpyTransport()
    adapter, prompt = await _parse(
        make_client(transport), function_names, static_names
    )
    params = ModelParameters()

    async for _ in adapter.send_message_async(params, prompt):
        pass

    [body] = transport.bodies
    assert _sent_tools(body) == sorted(expected_tools, key=json.dumps)


@_TOOLS_CASES
@pytest.mark.parametrize(
    ("make_client", "vertexai"),
    [(_gemini_api_client, False), (_vertex_ai_client, True)],
    ids=["gemini_api", "vertex_ai"],
)
async def test_server_side_tool_invocations_flag(
    make_client: Callable[[_SpyTransport], GenAIClient],
    vertexai: bool,
    function_names: list[str],
    static_names: list[str],
    expected_tools: list[dict[str, Any]],
):
    transport = _SpyTransport()
    adapter, prompt = await _parse(
        make_client(transport), function_names, static_names
    )

    async for _ in adapter.send_message_async(ModelParameters(), prompt):
        pass

    [body] = transport.bodies
    # Gemini API requires the flag to combine built-in tools with function calling,
    # Vertex AI doesn't support it.
    expected = not vertexai and bool(function_names) and bool(static_names)
    flag = body.get("toolConfig", {}).get("includeServerSideToolInvocations")
    assert bool(flag) == expected


async def test_server_side_tool_signatures_are_not_saved_in_state():
    adapter, _ = await _parse(
        _gemini_api_client(_SpyTransport()), ["weather"], ["google_search"]
    )
    response = GenAIGenerateContentResponse(
        candidates=[
            GenAICandidate(
                content=GenAIContent(
                    role="model",
                    parts=[
                        GenAIPart(
                            tool_call=GenAIToolCall(id="1"),
                            thought_signature=b"tool_call",
                        ),
                        GenAIPart(
                            tool_response=GenAIToolResponse(id="1"),
                            thought_signature=b"tool_response",
                        ),
                        GenAIPart(
                            function_call=GenAIFunctionCall(
                                name="weather", args={}
                            ),
                            thought_signature=b"function_call",
                        ),
                    ],
                )
            )
        ]
    )

    async def generator():
        yield response

    consumer = AsyncMock(spec=Consumer)
    request = ChatCompletionRequest(
        messages=[],
        tools=[Tool(type="function", function=Function(name="weather"))],
    )
    async for _ in adapter.process_chunks(
        consumer, ToolsConfig.from_request(request), generator
    ):
        pass

    [state] = consumer.set_state.call_args.args
    content = MessageState.model_validate(state).gemini_message_content
    assert content is not None
    assert [part.thought_signature for part in content.parts or []] == [
        b"function_call"
    ]


# The Gemini API doesn't support tools in count_tokens
@_TOOLS_CASES
async def test_tools_sent_to_count_tokens(
    function_names: list[str],
    static_names: list[str],
    expected_tools: list[dict[str, Any]],
):
    transport = _SpyTransport()
    adapter, prompt = await _parse(
        _vertex_ai_client(transport), function_names, static_names
    )

    await adapter.count_prompt_tokens(prompt)

    [body] = transport.bodies
    assert _sent_tools(body) == sorted(expected_tools, key=json.dumps)
