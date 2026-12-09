from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import TracebackType

from aidial_adapter_anthropic.adapter import (
    ChatCompletionAdapter as AnthropicClaudeAdapter,
)
from aidial_adapter_anthropic.adapter.claude import (
    create_adapter as anthropic_create_adapter,
)
from aidial_adapter_anthropic.dial.consumer import Consumer as AnthropicConsumer
from aidial_adapter_anthropic.dial.consumer import ToolUseMessage
from aidial_adapter_anthropic.dial.request import (
    AdapterRequest as AnthropicAdapterRequest,
)
from aidial_adapter_anthropic.dial.request import ListProjection
from aidial_adapter_anthropic.dial.storage import (
    FileStorage as AnthropicFileStorage,
)
from aidial_adapter_anthropic.dial.token_usage import (
    TokenUsage as AnthropicTokenUsage,
)
from aidial_sdk.chat_completion import (
    Attachment,
    FinishReason,
    FunctionCall,
    Response,
    ToolCall,
)
from aidial_sdk.chat_completion.request import (
    ChatCompletionRequest,
)
from pydantic import BaseModel

from aidial_adapter_vertexai.chat.chat_completion_adapter import (
    ChatCompletionAdapter,
)
from aidial_adapter_vertexai.chat.consumer import Consumer
from aidial_adapter_vertexai.chat.errors import UserError
from aidial_adapter_vertexai.chat.static_tools import StaticToolsConfig
from aidial_adapter_vertexai.chat.tools import ToolsConfig
from aidial_adapter_vertexai.chat.truncate_prompt import TruncatedPrompt
from aidial_adapter_vertexai.deployments import ClaudeDeployment
from aidial_adapter_vertexai.dial_api.request import ModelParameters
from aidial_adapter_vertexai.dial_api.storage import FileStorage
from aidial_adapter_vertexai.dial_api.token_usage import TokenUsage
from aidial_adapter_vertexai.upstream_config import UpstreamConfig
from aidial_adapter_vertexai.utils.adapter_deployment import AdapterDeployment
from aidial_adapter_vertexai.utils.env import get_env_int
from aidial_adapter_vertexai.utils.gcp_labels import to_labels_header

_CLAUDE_DEFAULT_MAX_TOKENS = get_env_int("CLAUDE_DEFAULT_MAX_TOKENS", 1536)


@dataclass
class _ConsumerAdapter(AnthropicConsumer):
    consumer: Consumer
    tool_calls: list[ToolUseMessage] = field(default_factory=list)

    def fork(self):
        return _ConsumerAdapter(self.consumer.fork())

    def get_response(self) -> Response:
        return self.consumer.get_response()

    @property
    def choice(self):
        return self.consumer.choice

    async def close_content(self, finish_reason: FinishReason | None = None):
        if finish_reason is not None:
            await self.consumer.set_finish_reason(finish_reason)

    async def append_content(self, content: str):
        await self.consumer.append_content(content)

    async def add_attachment(self, attachment: Attachment):
        await self.consumer.add_attachment(attachment)

    async def add_citation_attachment(
        self, document_id: int, document: Attachment | None
    ) -> int:
        return await self.consumer.add_citation_attachment(
            document_id, document
        )

    async def add_usage(self, usage: AnthropicTokenUsage):
        await self.consumer.set_usage(
            TokenUsage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                prompt_cached_tokens=usage.cache_read_input_tokens,
                prompt_cache_write_tokens=usage.cache_write_input_tokens,
                completion_reasoning_tokens=usage.reasoning_tokens,
            )
        )

    async def set_discarded_messages(
        self, discarded_messages: list[int] | None
    ):
        # Discarded message are tracked on the top-level
        pass

    async def get_discarded_messages(self) -> list[int] | None:
        # Discarded message are tracked on the top-level
        pass

    async def create_function_tool_call(self, call: ToolCall) -> ToolUseMessage:
        tool_call = ToolUseMessage(
            call=self.choice.create_function_tool_call(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments,
            ),
            snapshot=call.function.arguments,
        )
        self.tool_calls.append(tool_call)
        return tool_call

    async def create_function_call(self, call: FunctionCall) -> ToolUseMessage:
        tool_call = ToolUseMessage(
            call=self.choice.create_function_call(
                name=call.name,
                arguments=call.arguments,
            ),
            snapshot=call.arguments,
        )
        self.tool_calls.append(tool_call)
        return tool_call

    @property
    def has_function_call(self) -> bool:
        return self.consumer.has_function_call

    async def __aenter__(self) -> _ConsumerAdapter:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        for tool_call in self.tool_calls:
            tool_call.close()

        return self.consumer.__exit__(exc_type, exc, traceback)


ClaudePrompt = AnthropicAdapterRequest


@dataclass
class ClaudeChatCompletionAdapter(ChatCompletionAdapter[ClaudePrompt]):
    claude_adapter: AnthropicClaudeAdapter

    @classmethod
    async def create(
        cls,
        file_storage: FileStorage | None,
        deployment: AdapterDeployment[ClaudeDeployment],
        config: UpstreamConfig,
        labels: dict[str, str],
    ) -> ClaudeChatCompletionAdapter:
        if file_storage is not None:
            storage = AnthropicFileStorage(
                dial_url=file_storage.dial_url,
                api_key=file_storage.api_key,
            )
        else:
            storage = None

        client = await config.get_anthropic_client()

        if headers := to_labels_header(labels):
            client = client.with_options(default_headers=headers)
        claude_adapter = await anthropic_create_adapter(
            deployment=deployment.upstream_deployment_id,
            storage=storage,
            client=client,
            default_max_tokens=_CLAUDE_DEFAULT_MAX_TOKENS,
            supports_documents=True,
            supports_thinking=True,
        )
        return cls(claude_adapter=claude_adapter)

    async def parse_prompt(
        self,
        params: ModelParameters,
        tools: ToolsConfig,
        static_tools: StaticToolsConfig,
        request: ChatCompletionRequest,
    ) -> ClaudePrompt | UserError:
        # `n` and `max_prompt_tokens` are handled by the caller:
        # n>1 is emulated by calling the model n times and
        # the truncation is driven via `truncate_prompt`.
        return replace(
            AnthropicAdapterRequest.create(request),
            n=params.n or 1,
            max_prompt_tokens=params.max_prompt_tokens,
        )

    async def chat(
        self, params: ModelParameters, consumer: Consumer, prompt: ClaudePrompt
    ) -> None:
        await self.claude_adapter.chat(_ConsumerAdapter(consumer), prompt)

    async def configuration(self) -> type[BaseModel] | None:
        return await self.claude_adapter.configuration()

    async def truncate_prompt(
        self, prompt: ClaudePrompt, max_prompt_tokens: int
    ) -> TruncatedPrompt[ClaudePrompt]:
        discarded_indices = (
            await self.claude_adapter.compute_discarded_messages(
                replace(prompt, max_prompt_tokens=max_prompt_tokens)
            )
        ) or []

        truncated = _truncate_adapter_request(prompt, discarded_indices)

        return TruncatedPrompt(
            prompt=truncated, discarded_messages=discarded_indices
        )

    async def count_prompt_tokens(self, prompt: ClaudePrompt) -> int:
        return await self.claude_adapter.count_prompt_tokens(prompt)

    async def count_completion_tokens(self, string: str) -> int:
        return await self.claude_adapter.count_completion_tokens(string)


def _truncate_adapter_request(
    request: ClaudePrompt, discarded_indices: list[int]
) -> ClaudePrompt:
    discarded = set(discarded_indices)
    return replace(
        request,
        messages=ListProjection(
            [
                (message, indices)
                for message, indices in request.messages.lst
                if not indices & discarded
            ]
        ),
    )
