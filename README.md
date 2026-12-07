<h1 align="center">
  DIAL VertexAI Adapter
</h1>
<p align="center">
  <p align="center">
  <a href="https://dialx.ai/">
    <img src="https://dialx.ai/logo/dialx_logo.svg" alt="About DIALX">
  </a>
</p>
<h4 align="center">
  <a href="https://discord.gg/ukzj9U9tEe">
    <img src="https://img.shields.io/static/v1?label=DIALX%20Community%20on&message=Discord&color=blue&logo=Discord&style=flat-square" alt="Discord">
  </a>
</h4>

- [Overview](#overview)
  - [Supported models](#supported-models)
    - [Chat completion models](#chat-completion-models)
      - [Audio transcription in Gemini 3.5 Transcribe](#audio-transcription-in-gemini-35-transcribe)
      - [Image editing in Gemini 2.5 Flash Image](#image-editing-in-gemini-25-flash-image)
      - [Configurable models](#configurable-models)
        - [Imagen models](#imagen-models)
        - [Veo models](#veo-models)
        - [Gemini 2.5, Gemini 3 models](#gemini-25-gemini-3-models)
        - [Gemini safety settings](#gemini-safety-settings)
        - [Gemini 2.5 Flash Image model](#gemini-25-flash-image-model)
        - [Claude models](#claude-models)
      - [Google Search grounding](#google-search-grounding)
      - [Code Interpreter tool](#code-interpreter-tool)
    - [Embedding models](#embedding-models)
      - [Gemini Embedding 2](#gemini-embedding-2)
  - [Environment variables](#environment-variables)
    - [Keep-alive timeout](#keep-alive-timeout)
    - [Logging](#logging)
    - [Default `max_tokens` for Claude models](#default-max_tokens-for-claude-models)
  - [Compatibility mode](#compatibility-mode)
    - [Compatibility configuration in DIAL Core config](#compatibility-configuration-in-dial-core-config)
    - [Compatibility configuration in Adapter](#compatibility-configuration-in-adapter)
  - [Load balancing](#load-balancing)
    - [Global endpoint](#global-endpoint)
    - [Multi-region endpoints](#multi-region-endpoints)
  - [Prompt caching](#prompt-caching)
    - [Implicit caching](#implicit-caching)
  - [GCP labels](#gcp-labels)
  - [Authentication](#authentication)
    - [GCP Vertex AI](#gcp-vertex-ai)
      - [Workload Identity Federation on AWS container runtimes](#workload-identity-federation-on-aws-container-runtimes)
    - [Anthropic API / Mistral API / Google AI Platform](#anthropic-api--mistral-api--google-ai-platform)
    - [Anthropic Foundry](#anthropic-foundry)
  - [Anthropic API Passthrough](#anthropic-api-passthrough)
    - [Using Claude Code with the adapter](#using-claude-code-with-the-adapter)
  - [Anthropic Messages to Chat Completions translator](#anthropic-messages-to-chat-completions-translator)
  - [Development](#development)
    - [Development Environment](#development-environment)
    - [Setup](#setup)
    - [IDE configuration](#ide-configuration)
    - [Make on Windows](#make-on-windows)
    - [Run](#run)
    - [Lint](#lint)
    - [Test](#test)
    - [Clean](#clean)
    - [Git hooks](#git-hooks)

---

# Overview

LLM Adapters unify the APIs of respective LLMs to align with the Unified Protocol of DIAL Core. Each Adapter operates within a dedicated container. Multi-modality allows supporting non-textual communications such as image-to-text, text-to-image, file transfers and more.

The project implements [AI DIAL API](https://dialx.ai/dial_api) for language models and embedding models from [Vertex AI](https://console.cloud.google.com/vertex-ai).

Claude models are served by the [aidial-adapter-anthropic](https://github.com/epam/ai-dial-adapter-anthropic/blob/0.16.0/README.md). Its README documents the Claude-specific request/response API and is referenced throughout this document instead of being duplicated here.

---

## Supported models

### Chat completion models

The following models support `POST $SERVER_ORIGIN/openai/deployments/$MODEL_ID/chat/completions` endpoint along with an optional support of the feature endpoints:

- `POST $SERVER_ORIGIN/openai/deployments/$MODEL_ID/tokenize`
- `POST $SERVER_ORIGIN/openai/deployments/$MODEL_ID/truncate_prompt`
- `POST $SERVER_ORIGIN/openai/deployments/$MODEL_ID/configuration`

|Model|Model ID| Modality                                     |`/tokenize`|`/truncate_prompt`|tools/functions support|`/configuration`|
|---|---|----------------------------------------------|---|---|---|---|
|[Gemini 3.8 Flash](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-8-flash)|gemini-3.8-flash| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 3.5 Flash](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-5-flash)|gemini-3.5-flash| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 3.5 Flash Lite](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-5-flash-lite)|gemini-3.5-flash-lite| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 3.5 Transcribe](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-5-transcribe)|gemini-3.5-transcribe-preview| audio-to-text                                |✅|✅|❌|❌|
|[Gemini 3.1 Pro](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-1-pro)|gemini-3.1-pro-preview| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 3.1 Flash Lite](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-1-flash-lite)|gemini-3.1-flash-lite[-preview]| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 3.1 Flash Image](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-1-flash-image)|gemini-3.1-flash-image-preview| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 3 Pro](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-pro)|gemini-3-pro[-preview]| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 3 Flash](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-flash)|gemini-3-flash-preview| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 3 Pro Image](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/3-pro-image)|gemini-3-pro-image-preview| (text/image)-to-(text/image)                 |✅|✅|✅|✅|
|[Gemini 2.5 Flash](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-flash)|gemini-2.5-flash| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 2.5 Flash Image](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-flash-image)|gemini-2.5-flash-image| (text/image)-to-(text/image)                 |✅|✅|✅|✅|
|[Gemini 2.5 Pro](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-pro)|gemini-2.5-pro| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|✅|
|[Gemini 2.0 Flash Lite](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-0-flash-lite)|gemini-2.0-flash-lite-001| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|❌|
|[Gemini 2.0 Flash](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-0-flash)|gemini-2.0-flash-exp| (text/pdf/image/audio/video)-to-(text/image) |✅|✅|✅|❌|
|[Gemini 2.0 Flash](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-0-flash)|gemini-2.0-flash-001| (text/pdf/image/audio/video)-to-text         |✅|✅|✅|❌|
|[Claude 5.5 Opus](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/opus-5-5)|claude-opus-5-5@default| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 5.5 Sonnet](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/sonnet-5-5)|claude-sonnet-5-5@default| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 5.5 Haiku](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/haiku-5-5)|claude-haiku-5-5@default| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 5 Opus](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/opus-5)|claude-opus-5@default| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 5 Sonnet](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/sonnet-5)|claude-sonnet-5@default| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 4.6 Opus](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/opus-4-6)|claude-opus-4-6[@default]| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 4.6 Sonnet](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/sonnet-4-6)|claude-sonnet-4-6| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 4.5 Opus](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/opus-4-5)|claude-opus-4-5@20251101| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 4.5 Sonnet](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/sonnet-4-5)|claude-sonnet-4-5@20250929| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 4.5 Haiku](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/haiku-4-5)|claude-haiku-4-5@20251001| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 4.1 Opus](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/opus-4-1)|claude-opus-4-1@20250805| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 4 Opus](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/opus-4)|claude-opus-4@20250514| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 4 Sonnet](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/sonnet-4)|claude-sonnet-4@20250514| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|Claude 3.7 Sonnet|claude-3-7-sonnet@20250219| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|Claude 3 Opus|claude-3-opus@20240229| (text/image)-to-text                         |✅|✅|✅|✅|
|Claude 3.5 Sonnet v2|claude-3-5-sonnet-v2@20241022| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|Claude 3.5 Sonnet|claude-3-5-sonnet@20240620| (pdf/text/image)-to-text                     |✅|✅|✅|✅|
|[Claude 3.5 Haiku](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude#claude-3-5-haiku)|claude-3-5-haiku@20241022| (pdf/text)-to-text                           |✅|✅|✅|✅|
|Claude 3 Haiku|claude-3-haiku@20240307| (text/image)-to-text                         |✅|✅|✅|✅|
|[Imagen 4](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/imagen/4-0-generate)|imagen-4.0-(generate-preview-06-06\|fast-generate-preview-06-06\|ultra-generate-preview-06-06\|generate-001\|fast-generate-001\|ultra-generate-001)| text-to-image                                |✅|✅|❌|✅|
|[Imagen 3](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/imagen/3-0-generate)|imagen-3.0-(generate-001\|generate-002\|fast-generate-001)| text-to-image                                |✅|✅|❌|✅|
|Imagen 2|imagegeneration@005| text-to-image                                |✅|✅|❌|✅|
|[Veo 3.1 Fast Generate](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/veo/3-1-generate#3.1-fast-generate-001)|veo-3.1-fast-generate-(001\|preview)| (text/image/video)-to-video                  |✅|✅|❌|✅|
|[Veo 3.1 Generate](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/veo/3-1-generate#3.1-generate-001)|veo-3.1-generate-(001\|preview)| (text/image/video)-to-video                  |✅|✅|❌|✅|
|[Veo 3.0 Fast Generate](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/veo/3-0-generate#3.0-generate-001)|veo-3.0-fast-generate-(001\|preview)| (text/image)-to-video                        |✅|✅|❌|✅|
|[Veo 3.0 Generate](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/veo/3-0-generate#3.0-fast-generate-001)|veo-3.0-generate-(001\|preview)| (text/image)-to-video                        |✅|✅|❌|✅|
|[Mistral Medium 3](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/mistral/mistral-medium-3)|mistral-medium-3| (text/image)-to-text                         |❌|❌|✅|❌|
|[Mistral Small 2503](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/mistral/mistral-small-3-1)|mistral-small-2503| (text/image)-to-text                         |❌|❌|✅|❌|
|[Codestral 2](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/mistral/codestral-2)|codestral-2| text-to-text                                 |❌|❌|✅|❌|

The models that support `/truncate_prompt` do also support `max_prompt_tokens` chat completion request parameter.

#### Audio transcription in Gemini 3.5 Transcribe

Gemini 3.5 Transcribe accepts audio attachments only.

The model supports neither system messages nor multi-turn chat. Therefore, the adapter:

* rejects requests with system messages,
* rejects messages with text input, since the model doesn't follow text instructions,
* sends only the last message of the chat history to the model, so that every message in a DIAL Chat conversation is transcribed independently of the previous ones.

#### Image editing in Gemini 2.5 Flash Image

Gemini 2.5 Flash Image and Gemini 3 Pro Image models support both image generation and image editing.
This enables the following use case:

```txt
user: generate an image of a cat sitting on a sofa
assistant: <image attachment #1>
user: replace the cat with a dog
assistant: <image attachment #2>
```

This scenario works out of the box with API integrations.

However, it wouldn't work for interactions via [DIAL Chat](https://github.com/epam/ai-dial-chat/tree/0.40.0), since it removes all attachments from the assistant messages by default. To change this default behavior, set the `assistantAttachmentsInRequestSupported` flag to `true` in the [DIAL Core configuration](https://github.com/epam/ai-dial-core/blob/0.37.0/docs/dynamic-settings/models.md#modelsmodel_namefeatures) for the Gemini deployment in question:

```json
{
  "models": {
    "dial-gemini-deployment-id": {
      "type": "chat",
      "endpoint": "${VERTEXAI_ADAPTER_ORIGIN}/openai/deployments/gemini-2.5-flash-image/chat/completions",
      "features": {
        "assistantAttachmentsInRequestSupported": true
      }
    }
  }
}
```

#### Configurable models

Certain models support configuration via the `/configuration` endpoint.
GET request to this endpoint returns the schema of the model configuration in [JSON Schema](https://json-schema.org/) format.
Such models expect that `custom_fields.configuration` field of the `chat/completions` request will contain a JSON value that conforms to the schema.
The `custom_fields.configuration` field is optional iff each field in the schema is optional too.

##### Imagen models

The Imagen models support configuration of parameters specific for image-generation such as negative prompt, aspect ratio and watermarking. See the complete list of configurable parameters at the [Imagen API documentation](https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/imagen-api#python_1).

```json
{
  "messages": [{"role": "user", "content": "forest meadow"}],
  "custom_fields": {
    "configuration": {
      "add_watermark": false,
      "negative_prompt": "trees",
      "aspect_ratio": "16:9"
    }
  }
}
```

##### Veo models

The Veo models support configuration of parameters specific for video-generation such as aspect ratio, compression quality and duration seconds. See the complete list of configurable parameters at the [Veo API documentation](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/veo-video-generation#parameters).

Besides text-only requests, the adapter also supports [image-to-video](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/video/generate-videos-from-an-image) and [video-to-video](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/video/extend-a-veo-video) modalities.

The image may be provided as either an image content part or as a DIAL attachment.
The video may be provided as a DIAL attachment.

<details>
<summary>Text-to-video request</summary>

```json
{
  "messages": [{"role": "user", "content": "forest meadow"}],
  "custom_fields": {
    "configuration": {
      "aspect_ratio": "16:9",
      "compression_quality": "optimized",
      "duration_seconds": 4
    }
  }
}
```

</details>

<details>
<summary>Image-to-video request with an image content part</summary>

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Animate this image"},
        {
          "type": "image_url",
          "image_url": {"url": "data:image/jpeg;base64,..."}
        }
      ]
    }
  ],
  "custom_fields": {
    "configuration": {
      "aspect_ratio": "16:9",
      "duration_seconds": 4
    }
  }
}
```

</details>

<details>
<summary>Image-to-video request with an image attachment</summary>

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Animate this image",
      "custom_content": {
        "attachments": [
          {
            "type": "image/png",
            "url": "data:image/png;base64,..."
          }
        ]
      }
    }
  ],
  "custom_fields": {
    "configuration": {
      "aspect_ratio": "16:9",
      "duration_seconds": 4
    }
  }
}
```

</details>

<details>
<summary>Video-to-video request with a video attachment</summary>

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Add human diver and fish to this video.",
      "custom_content": {
        "attachments": [
          {
            "type": "video/mp4",
            "url": "data:video/mp4;base64,..."
          }
        ]
      }
    }
  ],
  "custom_fields": {
    "configuration": {
      "aspect_ratio": "16:9",
      "duration_seconds": 7
    }
  }
}
```

</details>

> [!NOTE]
> Only the text content and files from the last user message are taken into account.

##### Gemini 2.5, Gemini 3 models

The Gemini 2.5 and Gemini 3 series models support configuration of the [thinking parameters](https://ai.google.dev/gemini-api/docs/thinking):

```json
{
  "custom_fields": {
    "configuration": {
      "thinking": {
        "include_thoughts": true,
        "thinking_budget": 2048
      }
    }
  }
}
```

The thought summaries are printed into a dedicated `Thinking` stage given that `include_thoughts` is set to `true`.

The token budget for thinking may be set to be unlimited via `thinking_budget=-1`.

The Gemini 3 series model also supports [thinking_level](https://ai.google.dev/gemini-api/docs/gemini-3?thinking=low#thinking_level) parameter that could be set via the [reasoning_effort](https://platform.openai.com/docs/api-reference/chat/create#chat_create-reasoning_effort) field from the OpenAI API:

```json
{
  "messages": [{"role": "user", "content": "Explain quantum computing in simple terms."}],
  "reasoning_effort": "none|minimum|low|medium|high"
}
```

> [!NOTE]
> You cannot use both `reasoning_effort` and the `thinking_budget` parameters in the same request.

##### Gemini safety settings

The Gemini models accept [safety settings](https://ai.google.dev/gemini-api/docs/safety-settings) that control content filtering per harm category:

```json
{
  "custom_fields": {
    "configuration": {
      "safety_settings": [
        {
          "category": "HARM_CATEGORY_HARASSMENT",
          "threshold": "BLOCK_ONLY_HIGH"
        },
        {
          "category": "HARM_CATEGORY_HATE_SPEECH",
          "threshold": "BLOCK_NONE"
        }
      ]
    }
  }
}
```

Consult the [documentation](https://ai.google.dev/gemini-api/docs/safety-settings) for the supported harm categories and block thresholds.

##### Gemini 2.5 Flash Image model

The Gemini 2.5 Flash Image support configuration of parameters controlling generation of images:

```json
{
  "custom_fields": {
    "configuration": {
      "image_config": {
        "aspect_ratio": "21:9",
        "image_size": "4K"
      }
    }
  }
}
```

Consult the [documentation](https://ai.google.dev/gemini-api/docs/image-generation#aspect_ratios_and_image_size) for the possible values of these parameters and their defaults.

##### Claude models

The configuration of the Claude models _(extended thinking, reasoning level, beta feature flags, citations)_ is documented in the [Anthropic adapter README](https://github.com/epam/ai-dial-adapter-anthropic/blob/0.16.0/README.md#configuration).

Claude models also support [web search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool). See the [Web search](https://github.com/epam/ai-dial-adapter-anthropic/blob/0.16.0/README.md#web-search) section of the Anthropic adapter README for the request signature and optional fields.

#### Google Search grounding

Gemini models support [Grounding with Google Search](https://ai.google.dev/gemini-api/docs/google-search?lang=python#google-search-retrieval). It's enabled by the `google_search` static tool:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "What are the latest GenAI news?"
    }
  ],
  "tools": [
    {
      "type": "static_function",
      "static_function": {
        "name": "google_search"
      }
    }
  ]
}
```

The response will include DIAL attachments with citations from relevant URLs fetched by Google Search.

Refer to the official [documentation](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/grounding#supported_models) for the list of models supporting Google Search grounding.

#### Code Interpreter tool

Gemini models support [Code Interpreter tool](https://ai.google.dev/gemini-api/docs/code-execution?lang=python). It's enabled by the `code_execution` static tool:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "What is the sum of the first 50 prime numbers? Generate and run code for the calculation, and make sure you get all 50."
    }
  ],
  "tools": [
    {
      "type": "static_function",
      "static_function": {
        "name": "code_execution"
      }
    }
  ]
}
```

The response will include stage titled `Code execution` for the code generated by the model and the result of its execution.

---

### Embedding models

The following models support `$SERVER_ORIGIN/openai/deployments/$MODEL_ID/embeddings` endpoint:

|Model|Model ID|Language support|Modality|
|---|---|---|---|
|[Gemini Embedding 2](https://ai.google.dev/gemini-api/docs/models/gemini-embedding-2-preview)|gemini-embedding-2[-preview]|English|(text/image/video/audio/pdf)-to-embedding|
|[Gemini Embeddings](https://ai.google.dev/gemini-api/docs/embeddings#model-versions)|gemini-embedding-001|Multilingual|text-to-embedding|
|[Multimodal embeddings](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-embeddings-api)|multimodalembedding@001|English|(text/image)-to-embedding|
|[Embeddings for Text](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/text-embeddings-api)|text-embedding-(004\|005)|English|text-to-embedding|
|[Embeddings for Text Multilingual](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/text-embeddings-api)|text-multilingual-embedding-002|Multilingual|text-to-embedding|
|Gecko Embeddings for Text V1|textembedding-gecko@001|English|text-to-embedding|
|Gecko Embeddings for Text V3|textembedding-gecko@003|English|text-to-embedding|
|Gecko Embeddings for Text Multilingual|textembedding-gecko-multilingual@001|Multilingual|text-to-embedding|

#### Gemini Embedding 2

Gemini Embedding 2 model [provides](https://ai.google.dev/gemini-api/docs/models/gemini-embedding-2-preview) embeddings for text, image, video, audio and PDFs. Instruction prompts are not permitted for this family, so keep `custom_fields.instruction` unset.

The following example requests demonstrate how to express different modalities when calling
`POST /openai/deployments/gemini-embedding-2-preview/embeddings`:

<details>
<summary>Single text (resulting in one embedding vector)</summary>

```json
{
  "input": "Describe how solar panels generate electricity."
}
```

</details>

<details>
<summary>Two text strings (two vectors)</summary>

```json
{
  "input": [
    "Explain transformers in one paragraph.",
    "Write a limerick about embeddings."
  ]
}
```

</details>

Multi-modal inputs are expressed as DIAL attachments placed inside the `custom_input` array. Each attachment object must supply a MIME `type` and either `url` (leading to DIAL Storage, public URL or base64 encoded data as [data URL](https://developer.mozilla.org/en-US/docs/Web/URI/Reference/Schemes/data#syntax)) or `data` (containing base64 encoded data).

<details>
<summary>Image attachment (one vector)</summary>

```json
{
  "input": [],
  "custom_input": [
    {
      "type": "image/jpeg",
      "url": "https://example.com/media/robot.jpg"
    }
  ]
}
```

</details>

<details>
<summary>Video attachment (one vector)</summary>

```json
{
  "input": [],
  "custom_input": [
    {
      "type": "video/mp4",
      "url": "https://example.com/media/product-demo.mp4"
    }
  ]
}
```

</details>

<details>
<summary>Audio attachment (one vector)</summary>

```json
{
  "input": [],
  "custom_input": [
    {
      "type": "audio/mpeg",
      "url": "https://example.com/media/podcast-intro.mp3"
    }
  ]
}
```

</details>

<details>
<summary>PDF attachment (one vector)</summary>

```json
{
  "input": [],
  "custom_input": [
    {
      "type": "application/pdf",
      "url": "https://example.com/media/security-whitepaper.pdf"
    }
  ]
}
```

</details>

<details>
<summary>Image and audio attachments separately (two vectors)</summary>

```json
{
  "input": [],
  "custom_input": [
    {
      "type": "image/png",
      "url": "https://example.com/media/dog.png"
    },
    {
      "type": "audio/mpeg",
      "url": "https://example.com/media/dog-bark.mp3"
    }
  ]
}
```

</details>

Multiple multi-modal components could be used as single composite input for the embedding model:

<details>
<summary>Audio and PDF attachments together (one vector)</summary>

```json
{
  "input": [],
  "custom_input": [
    [
      {
        "type": "audio/mpeg",
        "url": "https://example.com/media/meeting-recording.mp3"
      },
      {
        "type": "application/pdf",
        "url": "https://example.com/media/meeting-summary.pdf"
      }
    ]
  ]
}
```

</details>

The first text string in a multi-components input is interpreted as a [title](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/text-embeddings-api#parameter-list). The title could only be used when `type` is equal to `RETRIEVAL_DOCUMENT`:

<details>
<summary>Text with a title (one vector)</summary>

```json
{
  "input": [],
  "custom_input": [
    [
      "Incident response playbook",
      "Step 1: Notify on-call.",
      "Step 2: Capture relevant logs."
    ]
  ],
  "custom_fields": {
    "type": "RETRIEVAL_DOCUMENT"
  }
}
```

</details>

<details>
<summary>Image with a title (one vector)</summary>

```json
{
  "input": [],
  "custom_input": [
    [
      "Device schematic",
      {
        "type": "image/png",
        "url": "https://example.com/media/schematic.png"
      }
    ]
  ],
  "custom_fields": {
    "type": "RETRIEVAL_DOCUMENT"
  }
}
```

</details>

The model supports configurable [dimensions](https://ai.google.dev/gemini-api/docs/embeddings#control-embedding-size) parameter which equals 3072 by default.

<details>
<summary>Text (one vector of the specified length)</summary>

```json
{
  "input": "Summarize reinforcement learning in two sentences.",
  "dimensions": 768
}
```

</details>

The model supports various [task types](https://ai.google.dev/gemini-api/docs/embeddings#supported-task-types):

<details>
<summary>Text with task type equal SEMANTIC_SIMILARITY (one vector)</summary>

```json
{
  "input": "List practical uses for cosine similarity.",
  "custom_fields": {
    "type": "SEMANTIC_SIMILARITY"
  }
}
```

</details>

The model returns normalized embedding vectors.

---

## Environment variables

Copy `.env.example` to `.env` and customize it for your environment:

|Variable|Default|Description|
|---|---|---|
|GOOGLE_APPLICATION_CREDENTIALS||Filepath to JSON with [credentials](https://cloud.google.com/docs/authentication/application-default-credentials#GAC)|
|GCP_DEFAULT_REGION||Default region for Vertex AI (e.g. "us-central1")|
|DEFAULT_REGION||**Deprecated**. Use `GCP_DEFAULT_REGION` instead. Ignored when `GCP_DEFAULT_REGION` is set|
|GCP_PROJECT_ID||GCP project ID|
|LOG_LEVEL|INFO|Application log level. Use DEBUG for dev purposes and INFO in prod|
|WEB_CONCURRENCY|1|Number of workers for the server|
|TIMEOUT_KEEP_ALIVE|70|How long in seconds the server keeps an idle HTTP keep-alive connection open before closing it. Must be greater than the caller's pooled-connection timeout — see [Keep-alive timeout](#keep-alive-timeout)|
|DIAL_URL||URL of the core DIAL server. Optional. Used to access images stored in the DIAL File storage. The same URL is called back by the [Anthropic Messages to Chat Completions translator](#anthropic-messages-to-chat-completions-translator), which is unavailable when the variable is unset. Also used to fetch the DIAL user info for the [GCP labels](#gcp-labels).|
|GCP_LABELS||A JSON dictionary of the [GCP labels](#gcp-labels) to pass on with the requests to Vertex AI, mapping the label key to the value source to take it from, e.g. `{"model":"VertexAI.modelId","project":"UserInfo.project"}`. Unset to disable.|
|DIAL_API_VERSION|2025-01-01-preview|The `api-version` query parameter that the [translator](#anthropic-messages-to-chat-completions-translator) sends to DIAL Core on its legacy `/openaiChatCompletions/legacy` endpoint|
|COMPATIBILITY_MAPPING|{}|**Deprecated** in favour of [compatibility configuration in DIAL Core config](#compatibility-configuration-in-dial-core-config). A JSON dictionary that maps VertexAI deployments that **aren't supported** by the Adapter to the VertexAI deployments that **are supported** by the Adapter _(see the [Supported models](#supported-models)_ section). Find more details in the [compatibility mode](#compatibility-configuration-in-adapter) section.|
|CLAUDE_DEFAULT_MAX_TOKENS|1536|The default value of `max_tokens` chat completion parameter if it is not provided in the request.<br>**:warning: Using the variable is discouraged**.<br>Consider configuring the default in the DIAL Core Config instead as demonstrated in the [example below](#default-max_tokens-for-claude-models).|
|GOOGLE_GENAI_MAX_RETRY_ATTEMPTS|0|How many times to retry Google GenAI chat model requests when the provider returns a retriable error|
|ANTHROPIC_MAX_RETRY_ATTEMPTS|0|How many times to retry Anthropic chat model requests when the provider returns a retriable error|
|HTTP_MAX_CONNECTIONS|250|Maximum number of concurrent connections the adapter opens to the upstreams. All the SDK clients *(Anthropic, Mistral and Google GenAI)* share a single connection pool, so the limit caps the total upstream concurrency of the process. Requests above the limit wait for a free connection|
|HTTP_MAX_KEEPALIVE_CONNECTIONS|75|Maximum number of idle connections the shared pool keeps open for reuse. Ignored if `HTTP_TRANSPORT=aiohttp`|
|HTTP_POOL_TIMEOUT|10|How long in seconds a request waits for a free upstream connection when `HTTP_MAX_CONNECTIONS` is reached. On timeout the adapter returns 503|
|HTTP_TRANSPORT|aiohttp|The connection pool behind the shared upstream client: `aiohttp` (aiohttp's pool, as in the Anthropic SDK's `DefaultAioHttpClient`) or `httpx` (httpcore's pool). httpcore checks every pooled connection on each request event, which costs a lot of CPU with many concurrent streams. Both transports honor the `HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY` environment variables; `aiohttp` doesn't support `ALL_PROXY` and SOCKS proxies|

### Keep-alive timeout

`TIMEOUT_KEEP_ALIVE` is passed to uvicorn as [`--timeout-keep-alive`](https://www.uvicorn.org/settings/#timeouts). It sets how long, in seconds, the adapter keeps an idle HTTP keep-alive connection open before closing it.

The caller must give up on an idle connection *before* the adapter closes it. On the DIAL Core side the matching setting is `client.keepAliveTimeout` — the [Vert.x HTTP client option](https://vertx.io/docs/apidocs/io/vertx/core/http/HttpClientOptions.html) that controls how long Core keeps an idle connection in its pool. It is also expressed in seconds and defaults to **60**.

**Keep `TIMEOUT_KEEP_ALIVE` at DIAL Core's `client.keepAliveTimeout` plus 10 seconds:**

|DIAL Core `client.keepAliveTimeout`|`TIMEOUT_KEEP_ALIVE`|
|---|---|
|60 _(default)_|70 _(default)_|

The default of 70 already covers an unmodified DIAL Core, so change it only if you have changed `client.keepAliveTimeout`.

Note that uvicorn's own default of 5 seconds is **not** safe here. The adapter would close idle connections long before Core expires them; Core would eventually hand a request to a connection the adapter had already closed; and that request — written into a half-closed socket and never read — would fail with `Connection was closed`. The 10 second margin keeps Core the side that always closes first, which removes the race.

### Logging

Logging is provided by the DIAL SDK. The `LOG_LEVEL` variable sets the severity threshold for the adapter's logs (`INFO` by default; use `DEBUG` for development).

Everything else — the log format _(human-readable text or structured JSON)_, the `DIAL_SDK_*` variables controlling it, the trace/span id correlation and the OTel log export — is documented in the [DIAL SDK logging documentation](https://github.com/epam/ai-dial-sdk/blob/0.39.0/docs/logging.md).

To enable logs from the underlying Anthropic SDK, set:

```txt
ANTHROPIC_LOG=debug
```

### Default `max_tokens` for Claude models

Unlike Gemini models, Claude models require the `max_tokens` parameter in the chat completion request.

We recommend configuring `max_tokens` default value on a per-model basis in the DIAL Core Config, for example:

```json
{
    "models": {
        "dial-claude-deployment-id": {
            "type": "chat",
            "description": "...",
            "endpoint": "...",
            "defaults": {
                "max_tokens": 2048
            }
        }
    }
}
```

If the default is missing in the DIAL Core Config, it will be taken from the `CLAUDE_DEFAULT_MAX_TOKENS` environment variable.
However, we strongly recommend not to rely on this variable and instead configure the defaults in the DIAL Core Config.
Such a **per-model** configuration is operationally cleaner since all the information relevant to tokens _(like pricing and token limits)_ is kept in the same place.

The default value set in the DIAL Core Config takes precedence over the one configured in the adapter.

Make sure the default doesn't exceed Claude's [max output tokens](https://docs.anthropic.com/en/docs/about-claude/models/all-models#model-comparison-table), otherwise, you will receive an error like this one: `max_tokens: 10000 > 8192, which is the maximum allowed number of output tokens for claude-3...)`.

## Compatibility mode

The Adapter supports a predefined list of VertexAI deployments. The [Supported models](#supported-models) section lists the models. These models could be accessed via `/openai/deployments/$MODEL_ID/(chat_completions|embeddings)` endpoints. The Adapter won't recognize any other deployment name and will result in `404` error.

Now, suppose VertexAI has just released a new version of a model, e.g. `gemini-2.0-flash-006` that is a better version of an older `gemini-2.0-flash-001` model.

Immediately after the release, the former model is **unsupported** by the Adapter, but the latter is **supported**.
Therefore, the request to `openai/deployments/gemini-2.0-flash-006/chat/completions` will result in 404 error.

It will take some time for the Adapter to catch up with VertexAI - support the v6 model and publish the release with the fix.

What to do in the meantime? Presumably, the v6 model is backward compatible with v1, so we may try to run v6 in **the compatibility mode** - that is to convince the Adapter to process v6 request as if it's v1 request with the only difference that the final upstream request to GCP VertexAI will be to v6 and not v1.

There are two way to enable compatibility mode in the adapter.

### Compatibility configuration in DIAL Core config

**Since:** 0.32.0

It's possible to define compatible model on per-upstream basis in the DIAL Core configuration.

E.g. the following configuration enables `gemini-2.0-flash-006` model _(a hypothetical model that isn't supported by the Adapter natively)_ via `gemini-2.0-flash-001` model _(that is supported by the Adapter natively)_:

```json
{
  "models": {
    "dial-deployment-id-for-gemini-2": {
      "type": "chat",
      "endpoint": "${ADAPTER_ORIGIN}/deployments/gemini-2.0-flash-006/chat/completions",
      "upstreams": [
        {
          "extraData": {
            "compatible_model_id": "gemini-2.0-flash-001"
          }
        }
      ]
    }
  }
}
```

The given configuration enables the adapter to handle requests to the `gemini-2.0-flash-006` deployment.
The requests will be processed by the same pipeline as `gemini-2.0-flash-001`, but the call to GCP VertexAI will be done to `gemini-2.0-flash-006` deployment name.

Naturally, this will only work if the APIs of v1 and v6 deployments are compatible:

1. The requests utilizing the modalities supported by both v1 and v6 will work just fine.
2. However, the requests with modalities that are supported by v6 and aren't supported by v1, won't be processed correctly. You will have to wait until the adapter supports the v6 deployment natively.

When a version of the adapter supporting the v6 model is released, you may migrate to it and safely remove the `compatible_model_id` from the DIAL Core config.

Note that setting `compatible_model_id=imagen-4.0-generate-001` will be ineffectual, since the APIs of the two model and their capabilities are drastically different.

> [!IMPORTANT]
> If the DIAL deployment has many upstreams, the `compatible_model_id` field should be set in all of the upstreams.

### Compatibility configuration in Adapter

`COMPATIBILITY_MAPPING` env variable enables compatibility mode on the adapter level.
It hold a mapping from unsupported deployment ids to supported deployment ids.

E.g. the following mapping enables `gemini-2.0-flash-006` via `gemini-2.0-flash-001`:

```ini
COMPATIBILITY_MAPPING={"gemini-2.0-flash-006": "gemini-2.0-flash-001"}
```

> [!IMPORTANT]
> Model compatibility configuration using the `COMPATIBILITY_MAPPING` environment variable has been **deprecated since 0.32.0** in favor of [configuration in DIAL Core](#compatibility-configuration-in-dial-core-config).
> While still supported for now, its use is discouraged and it may be removed in a future release.

## Load balancing

If you use DIAL Core load balancing mechanism, you can provide `extraData` upstream setting the region and the project to use for a particular upstream:

```json
{
  "upstreams": [
    {
      "extraData": {
        "project": "project1",
        "region": "us-central1"
      }
    },
    {
      "extraData": {
        "project": "project1",
        "region": "us-east5"
      }
    },
    {
      "extraData": {
        "project": "project2"
      }
    },
    {
      "key": "api-key"
    }
  ]
}
```

The fields in the extra data override the corresponding environment variables:

|`extraData` field|Env variable|
|---|---|
|`region`|`GCP_DEFAULT_REGION`|
|`project`|`GCP_PROJECT_ID`|

> [!NOTE]
> The region and project configuration is only supported for Gemini>=2 and Anthropic models.

### Global endpoint

Use the `global` region to enable the [global endpoint](https://cloud.google.com/vertex-ai/generative-ai/docs/learn/locations#global-endpoint):

```json
{
  "upstreams": [
    {
      "extraData": {
        "region": "global"
      }
    }
  ]
}
```

> [!NOTE]
> The global endpoint is supported only for [certain models](https://cloud.google.com/vertex-ai/generative-ai/docs/learn/locations#supported_models) and has a few other [limitations](https://cloud.google.com/vertex-ai/generative-ai/docs/learn/locations#limitations).

### Multi-region endpoints

Use the `us` or `eu` regions to route requests through [multi-region endpoints](https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/locations#multi-region_endpoints):

```json
{
  "upstreams": [
    {
      "extraData": {
        "region": "us"
      }
    }
  ]
}
```

## Prompt caching

### Implicit caching

Gemini 2.5 models support [implicit context caching](https://ai.google.dev/gemini-api/docs/caching?lang=python#implicit-caching).

Any request over a certain amount of tokens will be automatically cached. The token threshold triggering caching for Gemini 2.5 Flash is 1024 and for Gemini 2.5 Pro - 4096.

Set `autoCachingSupported` flag in the DIAL Core config for a deployment of interest to enable this feature:

```json
{
  "models": {
    "my-dial-gemini-deployment": {
      "type": "chat",
      "displayName": "Gemini 2.5 Flash",
      "endpoint": "${VERTEXAI_ADAPTER_ORIGIN}/openai/deployments/gemini-2.5-flash/chat/completions",
      "upstreams": [
        {
          "extraData": {
            "region": "us-central1"
          }
        },
        {
          "extraData": {
            "region": "us-east5"
          }
        }
      ],
      "features": {
        "autoCachingSupported": true
      }
    }
  }
}
```

On a cache hit, `usage.prompt_tokens_details.cached_tokens` field reports the number of cached prompt tokens.

## Vertex AI headers

The request headers prefixed with `X-Vertex-AI-` are passed on to Vertex AI as is. Only the Gemini models support it, since they are the only ones the headers are meaningful for — see [provisioned throughput](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/priority-paygo):

|Header|Comment|
|---|---|
|`X-Vertex-AI-LLM-Request-Type`|`dedicated` to use the provisioned throughput quota, `shared` to use the pay-as-you-go quota|
|`X-Vertex-AI-LLM-Shared-Request-Type`|`priority` to use the priority pay-as-you-go quota|

The headers are only sent when the model is accessed via Google Cloud credentials: the other upstreams (Platform API key, Azure Foundry) never receive them.

## GCP labels

`GCP_LABELS` declares the [custom metadata labels](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/add-labels-to-api-calls) to pass on with the requests to Vertex AI. The labels reach the Cloud Billing export to BigQuery, which lets you attribute the Vertex AI costs to DIAL projects, users and models. Setting the variable enables the feature; unsetting it disables it.

```ini
GCP_LABELS={"project":"UserInfo.project","user":"UserInfo.userClaims.email","model":"VertexAI.modelId"}
```

The variable is a JSON dictionary of `<label key>: <value source>` entries. The **key** is the name the label is passed to GCP under. The **value source** names where the value comes from:

|Value source|Provides|
|---|---|
|`VertexAI.modelId`|The requested model|
|`UserInfo.<path>`|A field of the DIAL `GET /v1/user/info` response|

Entries whose value source is unknown (`Nope.project`, `Bedrock.modelId`, or an unprefixed `project`) are skipped with a warning.

The labels are passed on with the requests generating content, the only requests that are billed:

|Model|Endpoint|How the labels are sent|
|---|---|---|
|Gemini|Chat completions|`labels` field of the request body|
|Veo|Chat completions|`labels` field of the request body|
|Claude|Chat completions, [Anthropic API passthrough](#anthropic-api-passthrough)|`X-Vertex-AI-Labels` header, base64-encoded JSON|
|Mistral|Chat completions|`X-Vertex-AI-Labels` header, base64-encoded JSON|

Imagen and embedding models never receive the labels, since GCP doesn't document labels for them, and it rejects requests that carry labels to the models that don't support them. The tokenization, prompt truncation and configuration endpoints don't send the labels either.

The labels are only sent when the model is accessed via Google Cloud credentials: the other upstreams (Platform API key, Azure Foundry) never receive them.

Failing to retrieve a label never fails the request: the failure is logged as a warning and the label is ignored, while the remaining labels are still passed.

> [!IMPORTANT]
> Mind the following GCP restrictions when choosing the labels:
>
> - The labels reach Cloud Billing only for the pay-as-you-go requests. The [provisioned throughput](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/priority-paygo) requests silently ignore them.
> - Each label key may take up to 1000 unique values over the lifetime of the billing account. Beyond that, GCP may drop the key without notice — keep it in mind for a per-user label in a large DIAL installation.
> - GCP advises against putting sensitive information, including personally identifiable information such as emails, in labels.

### Label constraints

The adapter fits the labels to the [GCP constraints](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/add-labels-to-api-calls), logging every adjustment it makes:

- Keys and values are lowercased, `@` is replaced with `_at_` and every other character besides letters, digits, `_` and `-` with `_`, e.g. `Alex.Chernyshov@test.com` becomes `alex_chernyshov_at_test_com`.
- Keys and values are truncated to 63 characters.
- A label whose key doesn't start with a letter is dropped.
- A key colliding with an earlier one after the adjustments is postfixed with `_1`, `_2`, etc.
- Up to 32 labels are passed, the limit of the partner models. The `VertexAI.modelId` labels go first.

### The DIAL UserInfo source

The `UserInfo.<path>` value source takes the value at `<path>` from the JSON response to the DIAL `GET /v1/user/info` [request](https://dialx.ai/dial_api#operation/getUserInfo), made with the API key of the request. It requires the `DIAL_URL` variable to be set.

`<path>` is a dot-separated path into that JSON response, which has the following fields:

|Field|Type|Description|
|---|---|---|
|`roles`|array of strings|User roles, addressable by list index, e.g. `UserInfo.roles.0`|
|`project`|string or null|User project|
|`userClaims`|object or null|User claims, addressable by nested paths, e.g. `UserInfo.userClaims.email`|

Paths use object keys and integer list indices, for example `UserInfo.userClaims.access.0`. Unresolvable paths are skipped with a warning.

String values are used as-is. All other values are JSON-serialized before the adjustments above, e.g. numbers, booleans, `null`, objects and arrays.

### Querying the costs

With the detailed usage cost export to BigQuery enabled, the costs can be grouped by the labels (see more [query examples](https://docs.cloud.google.com/billing/docs/how-to/bq-examples)), e.g.:

```sql
SELECT
  (SELECT value FROM UNNEST(labels) WHERE key = 'project') AS project,
  (SELECT value FROM UNNEST(labels) WHERE key = 'user') AS user,
  (SELECT value FROM UNNEST(labels) WHERE key = 'model') AS model,
  SUM(cost) + SUM(IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) c), 0)) AS net_cost
FROM `billing_dataset.gcp_billing_export_resource_v1_XXXXXX`
WHERE usage_start_time >= TIMESTAMP('2026-10-01')
  AND EXISTS (SELECT 1 FROM UNNEST(labels) WHERE key = 'project')
GROUP BY project, user, model
ORDER BY net_cost DESC
```

The query filters on the label presence rather than on the service, because the partner model charges may appear under a service other than Vertex AI.

## Authentication

### GCP Vertex AI

Access to GCP Vertex AI is authenticated via Application Default Credentials ([ADC](https://cloud.google.com/docs/authentication/application-default-credentials)) with region and project configured either:

1. globally via `GCP_DEFAULT_REGION` and `GCP_PROJECT_ID` environment vars, or
2. on a [per upstream basis](#load-balancing) via `upstreams.extraData` fields in DIAL Core Config.

#### Workload Identity Federation on AWS container runtimes

When the adapter container is deployed on AWS ECS Fargate, ECS EC2 with task roles, or EKS Pod Identity, it uses the following [environment variables](https://docs.aws.amazon.com/sdkref/latest/guide/feature-container-credentials.html) for authentication with GCP:

|Name|Comment|
|---|---|
|`AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`|Set by the ECS runtime for task roles. Combined with `http://169.254.170.2` to fetch credentials.|
|`AWS_CONTAINER_CREDENTIALS_FULL_URI`|Set by EKS Pod Identity (and similar non-loopback runtimes). Used as-is to fetch credentials.|
|`AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE`|Set by EKS Pod Identity. Points to the token file whose content is sent in the `Authorization` header. Re-read on every credentials refresh, since the token is rotated.|
|`AWS_CONTAINER_AUTHORIZATION_TOKEN`|Alternative to the `_FILE` variant: the token value itself. Ignored when `AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE` is set.|
|`GOOGLE_APPLICATION_CREDENTIALS`|Points to a Workload Identity Federation credential configuration file with `type=external_account`.|

At least one of `AWS_CONTAINER_CREDENTIALS_*_URI` must be set, as well as `GOOGLE_APPLICATION_CREDENTIALS`. Otherwise, the adapter fails with the 401 authentication error:

> `google.auth.exceptions.RefreshError: Unable to determine the AWS metadata server security credentials endpoint`

### Anthropic API / Mistral API / Google AI Platform

Gemini>=2, Anthropic and Mistral deployments could be accessed via API key. The API keys should be configured per-upstream in the DIAL Core config:

```json
{
  "models": {
    "gemini-dial-deployment-id": {
      "endpoint": "${ADAPTER_ORIGIN}/deployments/gemini-2.0-flash-lite-001/chat/completions",
      "upstreams": [
        {
          "key": "gemini-api-key"
        }
      ]
    },
    "claude-dial-deployment-id": {
      "endpoint": "${ADAPTER_ORIGIN}/deployments/claude-3-5-sonnet-20241022/chat/completions",
      "upstreams": [
        {
          "key": "anthropic-api-key",
          "extraData": {
            "compatible_model_id": "claude-3-5-sonnet-v2@20241022"
          }
        }
      ]
    }
  }
}
```

Keep in mind that the same Anthropic models have [different identifiers](https://docs.anthropic.com/en/docs/about-claude/models/overview#model-names) in Anthropic API and GPC Vertex AI.

E.g. `claude-3-5-sonnet-v2@20241022` in GCP Vertex AI corresponds to `claude-3-5-sonnet-20241022` in Anthropic API.

The VertexAI adapter uses model names from **GCP Vertex AI**. Therefore, in order to use **Anthropic API** model name you need to specify the corresponding name from **GCP Vertex AI** in the [compatible_model_id](#compatibility-configuration-in-dial-core-config) field. Otherwise, the adapter returns 404.

### Anthropic Foundry

The adapter supports access to Claude models from [Azure](https://learn.microsoft.com/en-us/azure/ai-foundry/foundry-models/how-to/use-foundry-models-claude?view=foundry&preserve-view=true&tabs=python) [Foundry](https://platform.claude.com/docs/en/build-with-claude/claude-in-microsoft-foundry) service.

```json
{
  "models": {
    "claude-dial-deployment-id": {
      "endpoint": "${VERTEXAI_ADAPTER_ORIGIN}/openai/deployments/claude-sonnet-4-520250929/chat/completions",
      "upstreams": [
        {
          "endpoint": "https://${AZURE_FOUNDRY_RESOURCE_NAME1}.services.ai.azure.com/anthropic/v1/messages",
          "key": "optional-azure-foundry-api-key1"
        },
        {
          "endpoint": "https://${AZURE_FOUNDRY_RESOURCE_NAME2}.services.ai.azure.com/anthropic/v1/messages",
          "key": "optional-azure-foundry-api-key2"
        }
      ]
    }
  }
}
```

The [DefaultAzureCredential](https://learn.microsoft.com/en-us/python/api/azure-identity/azure.identity.defaultazurecredential?view=azure-python) is used to authenticate requests to Azure when an API key is not provided in the upstream configuration.

Since the models names in Azure Foundry are different from the ones in GCP Vertex AI, you need to map them onto supported [deployment names](#supported-models) using the [compatibility mapping](#compatibility-mode):

```txt
COMPATIBILITY_MAPPING={"claude-sonnet-4-520250929":"claude-sonnet-4-5@20250929"}
```

---

## Anthropic API Passthrough

The adapter exposes the native [Claude API](https://platform.claude.com/docs/en/api/overview#available-apis) at the `/anthropic` path, proxying requests transparently to the corresponding model vendor. This allows applications built against the Anthropic SDK or the native Anthropic HTTP API to route through the adapter without protocol translation.

The passthrough itself — the list of the proxied endpoints, the error schema and the client compatibility — is documented in the [Anthropic adapter README](https://github.com/epam/ai-dial-adapter-anthropic/blob/0.16.0/README.md#anthropic-api).

The upstream is selected per request the same way as for chat completions (see [Authentication](#authentication)): Google Cloud credentials by default, a Platform API key via the `x-upstream-key` header, or Azure Foundry via the `x-upstream-endpoint` header.

### Using Claude Code with the adapter

Because the passthrough exposes the native `/v1/messages` endpoint, [Claude Code](https://docs.claude.com/en/docs/claude-code/overview) can talk to Claude models running on GCP Vertex AI by pointing it at the adapter — no Anthropic API key or direct Anthropic access required.

Copy [`.env.claude.example`](./.env.claude.example) to `.env.claude` and adjust it for your setup:

```ini
# Point Claude Code at the adapter's Anthropic passthrough.
# Claude Code appends /v1/messages, so this must be the /anthropic base path.
ANTHROPIC_BASE_URL="http://localhost:5001/anthropic"

# Sent to the adapter as the X-Api-Key header. When calling the adapter
# directly (as here), any placeholder works, because the adapter authenticates
# to GCP Vertex AI with its own credentials. When routing through DIAL Core,
# set this to your DIAL API key instead.
ANTHROPIC_API_KEY="dummy-api-key"

# Add a ready-to-pick entry to the Claude Code `/model` selector. The value is
# a GCP Vertex AI Claude model name.
ANTHROPIC_CUSTOM_MODEL_OPTION="claude-opus-4-6"
ANTHROPIC_CUSTOM_MODEL_OPTION_NAME="Opus via VertexAI adapter"
ANTHROPIC_CUSTOM_MODEL_OPTION_DESCRIPTION="Custom deployment routed through DIAL VertexAI adapter"

# The "small/fast" model Claude Code uses for lightweight background tasks.
# Also given as a GCP Vertex AI Claude model name.
ANTHROPIC_DEFAULT_HAIKU_MODEL="claude-haiku-4-5@20251001"
```

Notes:

- `ANTHROPIC_BASE_URL` must match the host and port the adapter is served on (the `make serve` default is `5001`; adjust the port accordingly).
- The model passed to the adapter is a **GCP Vertex AI** model name (see [Supported models](#supported-models)), _not_ a Claude API alias.
- The default project and region are taken from the `GCP_PROJECT_ID` and `GCP_DEFAULT_REGION` environment variables; override them per request via the `x-upstream-extra-data` header (see [Load balancing](#load-balancing)).
- `ANTHROPIC_DEFAULT_HAIKU_MODEL` sets a lightweight model Claude Code uses for background tasks. Point it at a fast Claude model the adapter serves.

Export the variables into your shell and start Claude Code:

```sh
set -a & source .env.claude & set +a
claude --model claude-opus-4-6
```

---

## Anthropic Messages to Chat Completions translator

The `${ADAPTER_ORIGIN}/openaiChatCompletions` base URL exposes the [Anthropic Messages API](https://platform.claude.com/docs/en/api/messages) on top of any Chat Completions model available in DIAL Core, so it can be used in the DIAL Core config like so:

<details>
<summary>DIAL Core config</summary>

```json
{
  "models": {
    "gemini-3.1-pro-preview": {
      "type": "chat",
      "interfaces": {
        "openaiChatCompletions": {
          "base_url": "${ADAPTER_ORIGIN}"
        },
        "anthropicMessages": {
          "base_url": "${ADAPTER_ORIGIN}/openaiChatCompletions"
        }
      }
    }
  }
}
```

</details>

Set `LOG_LEVEL=DEBUG` to log inbound requests and outgoing responses or SSE chunks through the SDK's `aidial_sdk` logger.

See the [translation guide](https://github.com/epam/ai-dial-sdk/blob/0.47.0/docs/messages-to-chat-translation.md) for the details and limitations.

---

## Development

### Development Environment

This project requires [Python ≥3.11](https://www.python.org/downloads/) and [Poetry ≥2.1.1](https://python-poetry.org/) for dependency management.

### Setup

1. Install Poetry. See the official [installation guide](https://python-poetry.org/docs/#installation).

2. *(Optional)* Specify custom Python or Poetry executables in `.env.dev`. This is useful if multiple versions are installed. By default, `python` and `poetry` are used.

   ```sh
   POETRY_PYTHON=path-to-python-exe
   POETRY=path-to-poetry-exe
   ```

3. Create and activate the virtual environment:

   ```sh
   make init_env
   source .venv/bin/activate
   ```

4. Install project dependencies (including linting, formatting, and test tools):

   ```sh
   make install
   ```

### IDE configuration

The recommended IDE is [VS Code](https://code.visualstudio.com/).
Open the project in VS Code and install the recommended extensions.
VS Code is configured to use the [Ruff formatter](https://docs.astral.sh/ruff/formatter/).

Alternatively you can use [PyCharm](https://www.jetbrains.com/pycharm/) that has built-in [Ruff support](https://www.jetbrains.com/help/pycharm/lsp-tools.html#ruff).

### Make on Windows

As of now, Windows distributions do not include the make tool. To run make commands, the tool can be installed using
the following command (since [Windows 10](https://learn.microsoft.com/en-us/windows/package-manager/winget/)):

```sh
winget install GnuWin32.Make
```

For convenience, the tool folder can be added to the PATH environment variable as `C:\Program Files (x86)\GnuWin32\bin`.
The command definitions inside Makefile should be cross-platform to keep the development environment setup simple.

### Run

Run the development server locally:

```sh
make serve
```

Run the server from a Docker container:

```sh
make docker_serve
```

### Lint

Don't forget to run the linting before committing:

```sh
make lint
```

To auto-fix formatting issues run:

```sh
make format
```

### Test

To run the unit tests locally:

```sh
make test
```

To run the unit tests from the Docker container:

```sh
make docker_test
```

To run the integration tests locally:

```sh
make integration_tests
```

### Clean

To remove the virtual environment and build artifacts:

```sh
make clean
```

### Git hooks

You may optionally install Git hooks that will automatically run the linting step on Git push. You only need to do it once for the given repository.

```sh
make install_git_hooks
```

> [!IMPORTANT]
> This command doesn't work if you have already installed Git hooks locally or globally.
