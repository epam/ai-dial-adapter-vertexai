from contextlib import asynccontextmanager

import httpx
from aidial_adapter_anthropic.passthrough import mount_anthropic_api
from aidial_sdk import DIALApp
from aidial_sdk.telemetry.types import TelemetryConfig
from aidial_sdk.translators.messages_to_chat_completions import (
    mount_translator,
)
from fastapi import Request

from aidial_adapter_vertexai.anthropic_passthrough import get_anthropic_client
from aidial_adapter_vertexai.chat_completion import VertexAIChatCompletion
from aidial_adapter_vertexai.clients import (
    check_default_config,
    get_anthropic_vertex_client,
    get_dial_client_pool,
    get_genai_client,
    get_httpx_client,
    get_mistral_gcp_client,
)
from aidial_adapter_vertexai.dial_api.exceptions import dial_exception_decorator
from aidial_adapter_vertexai.dial_api.response import (
    ModelObject,
    ModelsResponse,
)
from aidial_adapter_vertexai.embeddings import VertexAIEmbeddings
from aidial_adapter_vertexai.gcp_credentials import close_gcp_credentials
from aidial_adapter_vertexai.utils.adapter_deployments import (
    get_static_deployments,
)
from aidial_adapter_vertexai.utils.azure_auth import close_azure_credential
from aidial_adapter_vertexai.utils.log_config import configure_loggers


@asynccontextmanager
async def lifespan(_: DIALApp):
    check_default_config()
    yield
    await get_httpx_client.clear()
    await get_genai_client.clear()
    await get_anthropic_vertex_client.clear()
    await get_mistral_gcp_client.clear()
    await close_gcp_credentials()
    await get_dial_client_pool.clear()
    await close_azure_credential()


app = DIALApp(
    description="Google VertexAI adapter for DIAL API",
    telemetry_config=TelemetryConfig(),
    add_healthcheck=True,
    lifespan=lifespan,
)

# NOTE: configuring logger after the DIAL telemetry is initialized,
# because it may have configured the root logger on its own.
configure_loggers()

deployments = get_static_deployments()


@app.get("/openai/models")
@dial_exception_decorator
async def models():
    return ModelsResponse(
        data=list(map(ModelObject.chat_completions, deployments.chat))
        + list(map(ModelObject.embeddings, deployments.embeddings))
    )


app.add_chat_completion("{deployment_id}", VertexAIChatCompletion())
app.add_embeddings("{deployment_id}", VertexAIEmbeddings())


async def get_dial_client(_: Request) -> httpx.AsyncClient:
    return await get_httpx_client()


mount_anthropic_api(app, get_anthropic_client, path="/anthropic")
mount_translator(app, get_dial_client, path="/openaiChatCompletions")
