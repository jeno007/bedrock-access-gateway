import base64
import json
import logging
import re
import time
import uuid
from abc import ABC
from typing import Any, AsyncIterable, Iterable, Literal

import boto3
import numpy as np
import requests
import tiktoken
from botocore.config import Config
from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

from api.models.base import BaseChatModel, BaseEmbeddingsModel
from api.schema import (
    AssistantMessage,
    ChatRequest,
    ChatResponse,
    ChatResponseMessage,
    ChatStreamResponse,
    Choice,
    ChoiceDelta,
    CompletionTokensDetails,
    DeveloperMessage,
    Embedding,
    EmbeddingsRequest,
    EmbeddingsResponse,
    EmbeddingsUsage,
    Error,
    ErrorMessage,
    Function,
    ImageContent,
    PromptTokensDetails,
    ResponseFunction,
    ResponsesFunctionCallInputItem,
    ResponsesFunctionCallOutputInputItem,
    ResponsesFunctionTool,
    ResponsesInputImagePart,
    ResponsesInputTextPart,
    ResponsesMessageInputItem,
    ResponsesRequest,
    ResponsesToolChoiceFunction,
    TextContent,
    ToolCall,
    ToolContent,
    ToolMessage,
    Usage,
    UserMessage,
)
from api.setting import (
    AWS_REGION,
    DEBUG,
    DEFAULT_MODEL,
    ENABLE_CROSS_REGION_INFERENCE,
    ENABLE_APPLICATION_INFERENCE_PROFILES,
    ENABLE_PROMPT_CACHING,
)

logger = logging.getLogger(__name__)

config = Config(
            connect_timeout=60,      # Connection timeout: 60 seconds
            read_timeout=900,        # Read timeout: 15 minutes (suitable for long streaming responses)
            retries={
                'max_attempts': 8,   # Maximum retry attempts
                'mode': 'adaptive'   # Adaptive retry mode
            },
            max_pool_connections=50  # Maximum connection pool size
        )

bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION,
    config=config,
)
bedrock_client = boto3.client(
    service_name="bedrock",
    region_name=AWS_REGION,
    config=config,
)

SUPPORTED_BEDROCK_EMBEDDING_MODELS = {
    "cohere.embed-multilingual-v3": "Cohere Embed Multilingual",
    "cohere.embed-english-v3": "Cohere Embed English",
    "amazon.titan-embed-text-v1": "Titan Embeddings G1 - Text",
    "amazon.titan-embed-text-v2:0": "Titan Embeddings G2 - Text",
    # Disable Titan embedding.
    # "amazon.titan-embed-image-v1": "Titan Multimodal Embeddings G1"
}

ENCODER = tiktoken.get_encoding("cl100k_base")

# Global mapping: Profile ID/ARN → Foundation Model ID
# Handles both SYSTEM_DEFINED (cross-region) and APPLICATION profiles
# This enables feature detection for all profile types without pattern matching
profile_metadata = {}

# Models that don't support both temperature and topP simultaneously
# When both are provided, temperature takes precedence and topP is removed
TEMPERATURE_TOPP_CONFLICT_MODELS = {
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
    "claude-opus-4-5",
}


def list_bedrock_models() -> dict:
    """Automatically getting a list of supported models.

    Returns a model list combines:
        - ON_DEMAND models.
        - Cross-Region Inference Profiles (if enabled via Env)
        - Application Inference Profiles (if enabled via Env)
    """
    model_list = {}
    try:
        if ENABLE_CROSS_REGION_INFERENCE:
            # List system defined inference profile IDs and store underlying model mapping
            paginator = bedrock_client.get_paginator('list_inference_profiles')
            for page in paginator.paginate(maxResults=1000, typeEquals="SYSTEM_DEFINED"):
                for profile in page["inferenceProfileSummaries"]:
                    profile_id = profile.get("inferenceProfileId")
                    if not profile_id:
                        continue

                    # Extract underlying model from first model in the profile
                    models = profile.get("models", [])
                    if models:
                        model_arn = models[0].get("modelArn", "")
                        if model_arn:
                            # Extract foundation model ID from ARN
                            model_id = model_arn.split('/')[-1]
                            profile_metadata[profile_id] = {
                                "underlying_model_id": model_id,
                                "profile_type": "SYSTEM_DEFINED",
                            }

        if ENABLE_APPLICATION_INFERENCE_PROFILES:
            # List application defined inference profile IDs and create mapping
            paginator = bedrock_client.get_paginator('list_inference_profiles')
            for page in paginator.paginate(maxResults=1000, typeEquals="APPLICATION"):
                for profile in page["inferenceProfileSummaries"]:
                    try:
                        profile_arn = profile.get("inferenceProfileArn")
                        if not profile_arn:
                            continue

                        # Process all models in the profile
                        models = profile.get("models", [])
                        if not models:
                            logger.warning(f"Application profile {profile_arn} has no models")
                            continue

                        # Take first model - all models in array are same type (regional instances)
                        first_model = models[0]
                        model_arn = first_model.get("modelArn", "")
                        if not model_arn:
                            continue

                        # Extract model ID from ARN (works for both foundation models and cross-region profiles)
                        model_id = model_arn.split('/')[-1] if '/' in model_arn else model_arn

                        # Store in unified profile metadata for feature detection
                        profile_metadata[profile_arn] = {
                            "underlying_model_id": model_id,
                            "profile_type": "APPLICATION",
                            "profile_name": profile.get("inferenceProfileName", ""),
                        }
                    except Exception as e:
                        logger.warning(f"Error processing application profile: {e}")
                        continue

        # List foundation models, only cares about text outputs here.
        response = bedrock_client.list_foundation_models(byOutputModality="TEXT")

        for model in response["modelSummaries"]:
            model_id = model.get("modelId", "N/A")
            stream_supported = model.get("responseStreamingSupported", True)
            status = model["modelLifecycle"].get("status", "ACTIVE")

            # currently, use this to filter out rerank models and legacy models
            if not stream_supported or status not in ["ACTIVE", "LEGACY"]:
                continue

            inference_types = model.get("inferenceTypesSupported", [])
            input_modalities = model["inputModalities"]
            # Add on-demand model list
            if "ON_DEMAND" in inference_types:
                model_list[model_id] = {"modalities": input_modalities}

            # Add all inference profiles (cross-region and application) for this model
            for profile_id, metadata in profile_metadata.items():
                if metadata.get("underlying_model_id") == model_id:
                    model_list[profile_id] = {"modalities": input_modalities}

    except Exception as e:
        logger.error(f"Unable to list models: {str(e)}")

    if not model_list:
        # In case stack not updated.
        model_list[DEFAULT_MODEL] = {"modalities": ["TEXT", "IMAGE"]}

    return model_list


# Initialize the model list.
bedrock_model_list = list_bedrock_models()


class BedrockModel(BaseChatModel):
    def list_models(self) -> list[str]:
        """Always refresh the latest model list"""
        global bedrock_model_list
        bedrock_model_list = list_bedrock_models()
        return list(bedrock_model_list.keys())

    def validate(self, chat_request: ChatRequest):
        """Perform basic validation on requests"""
        error = ""
        # check if model is supported
        if chat_request.model not in bedrock_model_list.keys():
            # Provide helpful error for application profiles
            if "application-inference-profile" in chat_request.model:
                error = (
                    f"Application profile {chat_request.model} not found. "
                    f"Available profiles can be listed via GET /models API. "
                    f"Ensure ENABLE_APPLICATION_INFERENCE_PROFILES=true and "
                    f"the profile exists in your AWS account."
                )
            else:
                error = f"Unsupported model {chat_request.model}, please use models API to get a list of supported models"
            logger.error("Unsupported model: %s", chat_request.model)

        # Validate profile has resolvable underlying model
        if not error and chat_request.model in profile_metadata:
            resolved = self._resolve_to_foundation_model(chat_request.model)
            if resolved == chat_request.model:
                logger.warning(
                    f"Could not resolve profile {chat_request.model} "
                    f"to underlying model. Some features may not work correctly."
                )

        if error:
            raise HTTPException(
                status_code=400,
                detail=error,
            )

    @staticmethod
    def _generate_response_id() -> str:
        return "resp_" + str(uuid.uuid4()).replace("-", "")[:24]

    def generate_response_id(self) -> str:
        return self._generate_response_id()

    @staticmethod
    def _generate_response_item_id(prefix: str) -> str:
        return f"{prefix}_{str(uuid.uuid4()).replace('-', '')[:24]}"

    def _coerce_response_input_item_to_dict(self, item: Any) -> dict[str, Any]:
        if isinstance(
            item,
            (
                ResponsesMessageInputItem,
                ResponsesFunctionCallInputItem,
                ResponsesFunctionCallOutputInputItem,
            ),
        ):
            return item.model_dump(exclude_none=True)
        if isinstance(item, str):
            return {"type": "message", "role": "user", "content": item}
        if isinstance(item, dict):
            return item
        raise HTTPException(status_code=400, detail=f"Unsupported input item type: {type(item).__name__}")

    def _normalize_response_message_content(self, content: Any) -> str | list[dict[str, Any]]:
        if isinstance(content, str):
            return content

        if not isinstance(content, list):
            return str(content)

        normalized: list[dict[str, Any]] = []
        for part in content:
            if isinstance(part, (ResponsesInputTextPart, ResponsesInputImagePart)):
                part = part.model_dump(exclude_none=True)

            if isinstance(part, str):
                normalized.append({"type": "text", "text": part})
                continue

            if not isinstance(part, dict):
                normalized.append({"type": "text", "text": str(part)})
                continue

            part_type = part.get("type", "text")
            if part_type in ("input_text", "text", "output_text"):
                normalized.append({"type": "text", "text": str(part.get("text", ""))})
                continue

            if part_type in ("input_image", "image_url"):
                image_url = part.get("image_url")
                detail = part.get("detail")
                if isinstance(image_url, dict):
                    detail = image_url.get("detail", detail)
                    image_url = image_url.get("url")
                if not image_url:
                    raise HTTPException(status_code=400, detail="Image input must include image_url.")

                image_payload: dict[str, Any] = {"url": str(image_url)}
                if detail:
                    image_payload["detail"] = detail
                normalized.append({"type": "image_url", "image_url": image_payload})
                continue

            raise HTTPException(status_code=400, detail=f"Unsupported input content type `{part_type}`.")

        if len(normalized) == 1 and normalized[0].get("type") == "text":
            return normalized[0].get("text", "")
        return normalized

    def _convert_responses_input_to_messages(
        self, response_request: ResponsesRequest
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []

        if response_request.instructions:
            messages.append({"role": "developer", "content": response_request.instructions})

        input_payload = response_request.input
        if isinstance(input_payload, str):
            messages.append({"role": "user", "content": input_payload})
            return messages

        if input_payload is None:
            return messages

        if not isinstance(input_payload, list):
            raise HTTPException(status_code=400, detail="`input` must be a string or an array.")

        for raw_item in input_payload:
            item = self._coerce_response_input_item_to_dict(raw_item)
            item_type = item.get("type")
            item_role = item.get("role")

            if item_type in (None, "message") or item_role:
                role = item.get("role", "user")
                content = self._normalize_response_message_content(item.get("content", ""))

                if role in ("system", "developer"):
                    if isinstance(content, list):
                        if any(part.get("type") != "text" for part in content):
                            raise HTTPException(
                                status_code=400, detail=f"`{role}` messages only support text content."
                            )
                        content = "".join(part.get("text", "") for part in content)
                    messages.append({"role": role, "content": content})
                    continue

                if role in ("user", "assistant"):
                    messages.append({"role": role, "content": content})
                    continue

                raise HTTPException(status_code=400, detail=f"Unsupported message role `{role}`.")

            if item_type == "function_call_output":
                call_id = item.get("call_id")
                if not call_id:
                    raise HTTPException(status_code=400, detail="`function_call_output` requires `call_id`.")
                output = item.get("output", "")
                if not isinstance(output, str):
                    output = json.dumps(output, ensure_ascii=False)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": output,
                    }
                )
                continue

            if item_type == "function_call":
                call_id = item.get("call_id") or item.get("id") or self._generate_response_item_id("call")
                name = item.get("name")
                if not name:
                    raise HTTPException(status_code=400, detail="`function_call` requires `name`.")
                arguments = item.get("arguments", "")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": arguments,
                                },
                            }
                        ],
                    }
                )
                continue

            raise HTTPException(status_code=400, detail=f"Unsupported input item type `{item_type}`.")

        return messages

    def _convert_responses_tools_to_chat_tools(
        self, tools: list[ResponsesFunctionTool | dict[str, Any]] | None
    ) -> list[dict[str, Any]] | None:
        if not tools:
            return None

        converted: list[dict[str, Any]] = []
        for tool in tools:
            if isinstance(tool, ResponsesFunctionTool):
                tool_type = tool.type
                name = tool.name
                description = tool.description
                parameters = tool.parameters
            else:
                tool_type = tool.get("type")
                if tool_type != "function":
                    logger.warning("Ignoring unsupported responses tool type `%s`.", tool_type)
                    continue
                function_spec = tool.get("function") if isinstance(tool.get("function"), dict) else tool
                name = function_spec.get("name")
                description = function_spec.get("description")
                parameters = function_spec.get("parameters")

            if not name:
                raise HTTPException(status_code=400, detail="Function tool requires `name`.")

            if not parameters:
                parameters = {"type": "object", "properties": {}}

            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": parameters,
                    },
                }
            )
        return converted

    def _convert_responses_tool_choice_to_chat(self, tool_choice: Any) -> str | dict[str, Any]:
        if tool_choice is None:
            return "auto"

        if isinstance(tool_choice, ResponsesToolChoiceFunction):
            return {"function": {"name": tool_choice.name}}

        if isinstance(tool_choice, str):
            if tool_choice in ("auto", "required", "none"):
                return tool_choice
            return "auto"

        if isinstance(tool_choice, dict):
            if tool_choice.get("type") == "function":
                return {"function": {"name": tool_choice.get("name", "")}}

            if "function" in tool_choice:
                function = tool_choice.get("function") or {}
                return {"function": {"name": function.get("name", "")}}

        return "auto"

    def _convert_responses_tool_choice_to_wire(self, tool_choice: Any) -> str | dict[str, Any]:
        if tool_choice is None:
            return "auto"

        if isinstance(tool_choice, ResponsesToolChoiceFunction):
            return {"type": "function", "name": tool_choice.name}

        if isinstance(tool_choice, str):
            if tool_choice in ("auto", "required", "none"):
                return tool_choice
            return "auto"

        if isinstance(tool_choice, dict):
            if tool_choice.get("type") == "function":
                return {"type": "function", "name": tool_choice.get("name", "")}

            if "function" in tool_choice:
                function = tool_choice.get("function") or {}
                return {"type": "function", "name": function.get("name", "")}

        return "auto"

    def _convert_responses_tools_to_wire(
        self, tools: list[ResponsesFunctionTool | dict[str, Any]] | None
    ) -> list[dict[str, Any]]:
        if not tools:
            return []

        result: list[dict[str, Any]] = []
        for tool in tools:
            if isinstance(tool, ResponsesFunctionTool):
                params = tool.parameters if tool.parameters else {"type": "object", "properties": {}}
                tool_item: dict[str, Any] = {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": params,
                }
                if tool.strict is not None:
                    tool_item["strict"] = tool.strict
                result.append(tool_item)
                continue

            tool_type = tool.get("type")
            if tool_type == "function":
                function_spec = tool.get("function") if isinstance(tool.get("function"), dict) else tool
                params = function_spec.get("parameters") or {"type": "object", "properties": {}}
                result.append(
                    {
                        "type": "function",
                        "name": function_spec.get("name", ""),
                        "description": function_spec.get("description"),
                        "parameters": params,
                    }
                )
                continue

            # Keep unsupported tool definitions in the response envelope for compatibility,
            # but they are not sent to Bedrock.
            if isinstance(tool, dict):
                result.append(tool)
        return result

    def _normalize_responses_reasoning_effort(
        self,
        effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None,
    ) -> Literal["low", "medium", "high"] | None:
        if effort is None:
            return None

        mapping: dict[str, Literal["low", "medium", "high"] | None] = {
            "none": None,
            "minimal": "low",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "high",
        }
        normalized = mapping.get(effort)
        if effort != normalized:
            logger.warning("Normalized responses.reasoning.effort from `%s` to `%s`.", effort, normalized)
        return normalized

    def build_chat_request_from_responses(self, response_request: ResponsesRequest) -> ChatRequest:
        if response_request.previous_response_id:
            raise HTTPException(
                status_code=400,
                detail="`previous_response_id` is not supported yet. Pass full conversation history via `input`.",
            )

        if response_request.store:
            raise HTTPException(
                status_code=400,
                detail="`store=true` is not supported yet for this proxy.",
            )

        messages = self._convert_responses_input_to_messages(response_request)
        if not messages:
            raise HTTPException(
                status_code=400,
                detail="`input` is required when no `instructions` are provided.",
            )

        tools = self._convert_responses_tools_to_chat_tools(response_request.tools)
        tool_choice = self._convert_responses_tool_choice_to_chat(response_request.tool_choice)

        if tool_choice == "none":
            tools = None
            tool_choice = "auto"

        kwargs: dict[str, Any] = {
            "messages": messages,
            "model": response_request.model,
            "stream": response_request.stream,
            "temperature": response_request.temperature,
            "top_p": response_request.top_p,
            "reasoning_effort": (
                self._normalize_responses_reasoning_effort(response_request.reasoning.effort)
                if response_request.reasoning
                else None
            ),
            "tools": tools,
            "tool_choice": tool_choice,
            "user": response_request.user,
            "extra_body": response_request.extra_body,
        }

        if response_request.max_output_tokens is not None:
            kwargs["max_tokens"] = response_request.max_output_tokens

        return ChatRequest(**kwargs)

    @staticmethod
    def _usage_to_responses_usage(usage: Usage | None) -> dict[str, Any] | None:
        if usage is None:
            return None

        cached_tokens = 0
        if usage.prompt_tokens_details:
            cached_tokens = usage.prompt_tokens_details.cached_tokens

        reasoning_tokens = 0
        if usage.completion_tokens_details:
            reasoning_tokens = usage.completion_tokens_details.reasoning_tokens

        return {
            "input_tokens": usage.prompt_tokens,
            "input_tokens_details": {
                "cached_tokens": cached_tokens,
            },
            "output_tokens": usage.completion_tokens,
            "output_tokens_details": {
                "reasoning_tokens": reasoning_tokens,
            },
            "total_tokens": usage.total_tokens,
        }

    def _build_response_message_item(
        self,
        text: str,
        status: Literal["in_progress", "completed", "incomplete"],
        item_id: str | None = None,
    ) -> dict[str, Any]:
        return {
            "id": item_id or self._generate_response_item_id("msg"),
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                }
            ],
        }

    def _build_response_base(
        self,
        response_id: str,
        model: str,
        output: list[dict[str, Any]],
        response_request: ResponsesRequest,
        status: str,
        created_at: float,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": response_id,
            "object": "response",
            "created_at": created_at,
            "model": model,
            "output": output,
            "parallel_tool_calls": (
                True if response_request.parallel_tool_calls is None else response_request.parallel_tool_calls
            ),
            "tool_choice": self._convert_responses_tool_choice_to_wire(response_request.tool_choice),
            "tools": self._convert_responses_tools_to_wire(response_request.tools),
            "status": status,
            "error": None,
            "incomplete_details": None,
        }

        if response_request.instructions is not None:
            payload["instructions"] = response_request.instructions
        if response_request.metadata is not None:
            payload["metadata"] = response_request.metadata
        if response_request.temperature is not None:
            payload["temperature"] = response_request.temperature
        if response_request.top_p is not None:
            payload["top_p"] = response_request.top_p
        if response_request.max_output_tokens is not None:
            payload["max_output_tokens"] = response_request.max_output_tokens
        if response_request.user is not None:
            payload["user"] = response_request.user
        if response_request.text is not None:
            payload["text"] = response_request.text

        return payload

    def chat_response_to_responses(
        self,
        response_request: ResponsesRequest,
        chat_response: ChatResponse,
        response_id: str,
    ) -> dict[str, Any]:
        output: list[dict[str, Any]] = []
        message = chat_response.choices[0].message if chat_response.choices else ChatResponseMessage()

        if message.content is not None:
            output.append(self._build_response_message_item(text=message.content, status="completed"))

        if message.tool_calls:
            for tool_call in message.tool_calls:
                call_id = tool_call.id or self._generate_response_item_id("call")
                output.append(
                    {
                        "id": self._generate_response_item_id("fc"),
                        "type": "function_call",
                        "status": "completed",
                        "name": tool_call.function.name or "",
                        "arguments": tool_call.function.arguments or "",
                        "call_id": call_id,
                    }
                )

        payload = self._build_response_base(
            response_id=response_id,
            model=chat_response.model,
            output=output,
            response_request=response_request,
            status="completed",
            created_at=float(chat_response.created),
        )
        payload["completed_at"] = time.time()
        payload["usage"] = self._usage_to_responses_usage(chat_response.usage)
        return payload

    @staticmethod
    def _response_event_to_bytes(event: dict[str, Any]) -> bytes:
        return f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")

    async def _iter_chat_stream_responses(
        self,
        chat_request: ChatRequest,
        message_id: str,
    ) -> AsyncIterable[ChatStreamResponse]:
        response = await self._invoke_bedrock(chat_request, stream=True)
        stream = response.get("stream")
        self.think_emitted = False
        try:
            async for chunk in self._async_iterate(stream):
                args = {"model_id": chat_request.model, "message_id": message_id, "chunk": chunk}
                stream_response = self._create_response_stream(**args)
                if not stream_response:
                    continue
                if DEBUG:
                    logger.info("Proxy response :" + stream_response.model_dump_json())
                yield stream_response
        finally:
            self.think_emitted = False

    async def responses_stream(
        self,
        chat_request: ChatRequest,
        response_request: ResponsesRequest,
        response_id: str,
    ) -> AsyncIterable[bytes]:
        created_at = time.time()
        sequence_number = 1

        def next_event(event_type: str, **kwargs: Any) -> dict[str, Any]:
            nonlocal sequence_number
            event: dict[str, Any] = {
                "type": event_type,
                "sequence_number": sequence_number,
            }
            event.update(kwargs)
            sequence_number += 1
            return event

        output_items: list[dict[str, Any]] = []
        message_state: dict[str, Any] | None = None
        tool_states: dict[int, dict[str, Any]] = {}
        usage_payload: dict[str, Any] | None = None

        base_response = self._build_response_base(
            response_id=response_id,
            model=chat_request.model,
            output=[],
            response_request=response_request,
            status="in_progress",
            created_at=created_at,
        )

        try:
            yield self._response_event_to_bytes(next_event("response.created", response=base_response))
            yield self._response_event_to_bytes(next_event("response.in_progress", response=base_response))

            async for stream_response in self._iter_chat_stream_responses(chat_request, response_id):
                if stream_response.choices:
                    choice = stream_response.choices[0]
                    delta = choice.delta

                    if delta.content is not None:
                        if message_state is None:
                            message_item = self._build_response_message_item(text="", status="in_progress")
                            message_state = {
                                "item": message_item,
                                "output_index": len(output_items),
                            }
                            output_items.append(message_item)
                            yield self._response_event_to_bytes(
                                next_event(
                                    "response.output_item.added",
                                    output_index=message_state["output_index"],
                                    item=message_item,
                                )
                            )

                        message_state["item"]["content"][0]["text"] += delta.content
                        yield self._response_event_to_bytes(
                            next_event(
                                "response.output_text.delta",
                                output_index=message_state["output_index"],
                                item_id=message_state["item"]["id"],
                                content_index=0,
                                delta=delta.content,
                                logprobs=[],
                            )
                        )

                    if delta.tool_calls:
                        for tool_call in delta.tool_calls:
                            tool_index = tool_call.index if tool_call.index is not None else len(tool_states)
                            tool_state = tool_states.get(tool_index)

                            if tool_state is None:
                                call_id = tool_call.id or self._generate_response_item_id("call")
                                tool_item = {
                                    "id": self._generate_response_item_id("fc"),
                                    "type": "function_call",
                                    "status": "in_progress",
                                    "name": tool_call.function.name or "",
                                    "arguments": "",
                                    "call_id": call_id,
                                }
                                tool_state = {
                                    "item": tool_item,
                                    "output_index": len(output_items),
                                }
                                tool_states[tool_index] = tool_state
                                output_items.append(tool_item)
                                yield self._response_event_to_bytes(
                                    next_event(
                                        "response.output_item.added",
                                        output_index=tool_state["output_index"],
                                        item=tool_item,
                                    )
                                )

                            if tool_call.function.name and not tool_state["item"]["name"]:
                                tool_state["item"]["name"] = tool_call.function.name

                            args_delta = tool_call.function.arguments or ""
                            if not isinstance(args_delta, str):
                                args_delta = json.dumps(args_delta, ensure_ascii=False)
                            if args_delta:
                                tool_state["item"]["arguments"] += args_delta
                                yield self._response_event_to_bytes(
                                    next_event(
                                        "response.function_call_arguments.delta",
                                        output_index=tool_state["output_index"],
                                        item_id=tool_state["item"]["id"],
                                        delta=args_delta,
                                    )
                                )

                    if choice.finish_reason:
                        if choice.finish_reason == "tool_calls":
                            for key in sorted(tool_states.keys()):
                                tool_state = tool_states[key]
                                if tool_state["item"]["status"] == "completed":
                                    continue
                                tool_state["item"]["status"] = "completed"
                                yield self._response_event_to_bytes(
                                    next_event(
                                        "response.function_call_arguments.done",
                                        output_index=tool_state["output_index"],
                                        item_id=tool_state["item"]["id"],
                                        name=tool_state["item"]["name"],
                                        arguments=tool_state["item"]["arguments"],
                                    )
                                )
                                yield self._response_event_to_bytes(
                                    next_event(
                                        "response.output_item.done",
                                        output_index=tool_state["output_index"],
                                        item=tool_state["item"],
                                    )
                                )
                        elif message_state and message_state["item"]["status"] != "completed":
                            message_state["item"]["status"] = "completed"
                            final_text = message_state["item"]["content"][0]["text"]
                            yield self._response_event_to_bytes(
                                next_event(
                                    "response.output_text.done",
                                    output_index=message_state["output_index"],
                                    item_id=message_state["item"]["id"],
                                    content_index=0,
                                    text=final_text,
                                    logprobs=[],
                                )
                            )
                            yield self._response_event_to_bytes(
                                next_event(
                                    "response.output_item.done",
                                    output_index=message_state["output_index"],
                                    item=message_state["item"],
                                )
                            )

                if stream_response.usage:
                    usage_payload = self._usage_to_responses_usage(stream_response.usage)

            if message_state and message_state["item"]["status"] != "completed":
                message_state["item"]["status"] = "completed"
                final_text = message_state["item"]["content"][0]["text"]
                yield self._response_event_to_bytes(
                    next_event(
                        "response.output_text.done",
                        output_index=message_state["output_index"],
                        item_id=message_state["item"]["id"],
                        content_index=0,
                        text=final_text,
                        logprobs=[],
                    )
                )
                yield self._response_event_to_bytes(
                    next_event(
                        "response.output_item.done",
                        output_index=message_state["output_index"],
                        item=message_state["item"],
                    )
                )

            for key in sorted(tool_states.keys()):
                tool_state = tool_states[key]
                if tool_state["item"]["status"] == "completed":
                    continue
                tool_state["item"]["status"] = "completed"
                yield self._response_event_to_bytes(
                    next_event(
                        "response.function_call_arguments.done",
                        output_index=tool_state["output_index"],
                        item_id=tool_state["item"]["id"],
                        name=tool_state["item"]["name"],
                        arguments=tool_state["item"]["arguments"],
                    )
                )
                yield self._response_event_to_bytes(
                    next_event(
                        "response.output_item.done",
                        output_index=tool_state["output_index"],
                        item=tool_state["item"],
                    )
                )

            completed_response = self._build_response_base(
                response_id=response_id,
                model=chat_request.model,
                output=output_items,
                response_request=response_request,
                status="completed",
                created_at=created_at,
            )
            completed_response["completed_at"] = time.time()
            if usage_payload is not None:
                completed_response["usage"] = usage_payload

            yield self._response_event_to_bytes(next_event("response.completed", response=completed_response))
        except Exception as e:
            logger.error("Responses stream error for model %s: %s", chat_request.model, str(e))
            failed_response = self._build_response_base(
                response_id=response_id,
                model=chat_request.model,
                output=output_items,
                response_request=response_request,
                status="failed",
                created_at=created_at,
            )
            failed_response["error"] = {"code": "server_error", "message": str(e), "param": None}
            yield self._response_event_to_bytes(
                next_event("error", code="server_error", message=str(e), param=None)
            )
            yield self._response_event_to_bytes(next_event("response.failed", response=failed_response))

    def _resolve_to_foundation_model(self, model_id: str) -> str:
        """
        Resolve any model identifier to foundation model ID for feature detection.

        Handles:
        - Cross-region profiles (us.*, eu.*, apac.*, global.*)
        - Application profiles (arn:aws:bedrock:...:application-inference-profile/...)
        - Foundation models (pass through unchanged)

        No pattern matching needed - just dictionary lookup.
        Unknown identifiers pass through unchanged (graceful fallback).

        Args:
            model_id: Can be foundation model ID, cross-region profile, or app profile ARN

        Returns:
            Foundation model ID if mapping exists, otherwise original model_id
        """
        if model_id in profile_metadata:
            return profile_metadata[model_id]["underlying_model_id"]
        return model_id

    def _supports_prompt_caching(self, model_id: str) -> bool:
        """
        Check if model supports prompt caching based on model ID pattern.

        Uses pattern matching instead of hardcoded whitelist for better maintainability.
        Automatically supports new models following the naming convention.

        Supported models:
        - Claude: anthropic.claude-* (excluding very old versions)
        - Nova: amazon.nova-*

        Returns:
            bool: True if model supports prompt caching
        """
        # Resolve profile to underlying model for feature detection
        resolved_model = self._resolve_to_foundation_model(model_id)
        model_lower = resolved_model.lower()

        # Claude models pattern matching
        if "anthropic.claude" in model_lower:
            # Exclude very old models that don't support caching
            excluded_patterns = ["claude-instant", "claude-v1", "claude-v2"]
            if any(pattern in model_lower for pattern in excluded_patterns):
                return False
            return True

        # Nova models pattern matching
        if "amazon.nova" in model_lower:
            return True

        # Future providers can be added here
        # Example: if "provider.model-name" in model_lower: return True

        return False

    def _get_max_cache_tokens(self, model_id: str) -> int | None:
        """
        Get maximum cacheable tokens limit for the model.

        Different models have different caching limits:
        - Claude: No explicit limit mentioned in docs
        - Nova: 20,000 tokens max

        Returns:
            int | None: Max tokens, or None if unlimited
        """
        # Resolve profile to underlying model for feature detection
        resolved_model = self._resolve_to_foundation_model(model_id)
        model_lower = resolved_model.lower()

        # Nova models have 20K limit
        if "amazon.nova" in model_lower:
            return 20_000

        # Claude: No explicit limit
        if "anthropic.claude" in model_lower:
            return None

        return None

    async def _invoke_bedrock(self, chat_request: ChatRequest, stream=False):
        """Common logic for invoke bedrock models"""
        if DEBUG:
            logger.info("Raw request: " + chat_request.model_dump_json())

            # Log profile resolution for debugging
            if chat_request.model in profile_metadata:
                resolved = self._resolve_to_foundation_model(chat_request.model)
                profile_type = profile_metadata[chat_request.model].get("profile_type", "UNKNOWN")
                logger.info(
                    f"Profile resolution: {chat_request.model} ({profile_type}) → {resolved}"
                )

        # convert OpenAI chat request to Bedrock SDK request
        args = self._parse_request(chat_request)
        if DEBUG:
            logger.info("Bedrock request: " + json.dumps(str(args)))

        try:
            if stream:
                # Run the blocking boto3 call in a thread pool
                response = await run_in_threadpool(
                    bedrock_runtime.converse_stream, **args
                )
            else:
                # Run the blocking boto3 call in a thread pool
                response = await run_in_threadpool(bedrock_runtime.converse, **args)
        except bedrock_runtime.exceptions.ValidationException as e:
            logger.error("Bedrock validation error for model %s: %s", chat_request.model, str(e))
            raise HTTPException(status_code=400, detail=str(e))
        except bedrock_runtime.exceptions.ThrottlingException as e:
            logger.warning("Bedrock throttling for model %s: %s", chat_request.model, str(e))
            raise HTTPException(status_code=429, detail=str(e))
        except Exception as e:
            logger.error("Bedrock invocation failed for model %s: %s", chat_request.model, str(e))
            raise HTTPException(status_code=500, detail=str(e))
        return response

    async def chat(self, chat_request: ChatRequest) -> ChatResponse:
        """Default implementation for Chat API."""

        message_id = self.generate_message_id()
        response = await self._invoke_bedrock(chat_request)

        output_message = response["output"]["message"]
        usage = response["usage"]

        # Extract all token counts
        output_tokens = usage["outputTokens"]
        total_tokens = usage["totalTokens"]
        finish_reason = response["stopReason"]

        # Extract prompt caching metrics if available
        cache_read_tokens = usage.get("cacheReadInputTokens", 0)
        cache_creation_tokens = usage.get("cacheWriteInputTokens", 0)

        # Calculate actual prompt tokens
        # Bedrock's totalTokens includes all: inputTokens + cacheRead + cacheWrite + outputTokens
        # So: prompt_tokens = totalTokens - outputTokens
        actual_prompt_tokens = total_tokens - output_tokens

        chat_response = self._create_response(
            model=chat_request.model,
            message_id=message_id,
            content=output_message["content"],
            finish_reason=finish_reason,
            input_tokens=actual_prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
        )
        if DEBUG:
            logger.info("Proxy response :" + chat_response.model_dump_json())
        return chat_response

    async def _async_iterate(self, stream):
        """Helper method to convert sync iterator to async iterator"""
        for chunk in stream:
            await run_in_threadpool(lambda: chunk)
            yield chunk

    async def chat_stream(self, chat_request: ChatRequest) -> AsyncIterable[bytes]:
        """Default implementation for Chat Stream API"""
        try:
            response = await self._invoke_bedrock(chat_request, stream=True)
            message_id = self.generate_message_id()
            stream = response.get("stream")
            self.think_emitted = False
            async for chunk in self._async_iterate(stream):
                args = {"model_id": chat_request.model, "message_id": message_id, "chunk": chunk}
                stream_response = self._create_response_stream(**args)
                if not stream_response:
                    continue
                if DEBUG:
                    logger.info("Proxy response :" + stream_response.model_dump_json())
                if stream_response.choices:
                    yield self.stream_response_to_bytes(stream_response)
                elif chat_request.stream_options and chat_request.stream_options.include_usage:
                    # An empty choices for Usage as per OpenAI doc below:
                    # if you set stream_options: {"include_usage": true}.
                    # an additional chunk will be streamed before the data: [DONE] message.
                    # The usage field on this chunk shows the token usage statistics for the entire request,
                    # and the choices field will always be an empty array.
                    # All other chunks will also include a usage field, but with a null value.
                    yield self.stream_response_to_bytes(stream_response)

            # return an [DONE] message at the end.
            yield self.stream_response_to_bytes()
            self.think_emitted = False  # Cleanup
        except Exception as e:
            logger.error("Stream error for model %s: %s", chat_request.model, str(e))
            error_event = Error(error=ErrorMessage(message=str(e)))
            yield self.stream_response_to_bytes(error_event)

    def _parse_system_prompts(self, chat_request: ChatRequest) -> list[dict[str, str]]:
        """Create system prompts with optional prompt caching support.

        Prompt caching can be enabled via:
        1. ENABLE_PROMPT_CACHING environment variable (global default)
        2. extra_body.prompt_caching.system = True/False (per-request override)

        Only adds cachePoint if:
        - Model supports caching (Claude, Nova)
        - Caching is enabled (ENV or extra_body)
        - System prompts exist and meet minimum token requirements

        Example output: [{"text" : system_prompt}, {"cachePoint": {"type": "default"}}]

        See: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
        """
        system_prompts = []
        for message in chat_request.messages:
            if message.role not in ("system", "developer"):
                continue
            if not isinstance(message.content, str):
                raise TypeError(f"System message content must be a string, got {type(message.content).__name__}")
            system_prompts.append({"text": message.content})

        if not system_prompts:
            return system_prompts

        # Check if model supports prompt caching
        if not self._supports_prompt_caching(chat_request.model):
            return system_prompts

        # Determine if caching should be enabled
        cache_enabled = ENABLE_PROMPT_CACHING  # Default from ENV

        # Check for extra_body override
        if chat_request.extra_body and isinstance(chat_request.extra_body, dict):
            prompt_caching = chat_request.extra_body.get("prompt_caching", {})
            if "system" in prompt_caching:
                # extra_body explicitly controls caching
                cache_enabled = prompt_caching.get("system") is True

        if not cache_enabled:
            return system_prompts

        # Estimate total tokens for limit check
        total_text = " ".join(p.get("text", "") for p in system_prompts)
        estimated_tokens = len(total_text.split()) * 1.3  # Rough estimate

        # Check token limits (Nova has 20K limit)
        max_tokens = self._get_max_cache_tokens(chat_request.model)
        if max_tokens and estimated_tokens > max_tokens:
            logger.warning(
                f"System prompts (~{estimated_tokens:.0f} tokens) exceed model cache limit ({max_tokens} tokens). "
                f"Caching will still be attempted but may not work optimally."
            )
            # Still add cachePoint - let Bedrock handle the limit

        # Add cache checkpoint after system prompts
        system_prompts.append({"cachePoint": {"type": "default"}})

        if DEBUG:
            logger.info(f"Added cachePoint to system prompts for model {chat_request.model}")

        return system_prompts

    def _parse_messages(self, chat_request: ChatRequest) -> list[dict]:
        """
        Converse API only support user and assistant messages.

        example output: [{
            "role": "user",
            "content": [{"text": input_text}]
        }]

        See example:
        https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html#message-inference-examples
        """
        messages = []
        for message in chat_request.messages:
            if isinstance(message, UserMessage):
                messages.append(
                    {
                        "role": message.role,
                        "content": self._parse_content_parts(
                            message, chat_request.model
                        ),
                    }
                )
            elif isinstance(message, AssistantMessage):
                # Check if message has content that's not empty
                has_content = False
                if isinstance(message.content, str):
                    has_content = message.content.strip() != ""
                elif isinstance(message.content, list):
                    has_content = len(message.content) > 0
                elif message.content is not None:
                    has_content = True

                if has_content:
                    # Text message
                    messages.append(
                        {
                            "role": message.role,
                            "content": self._parse_content_parts(
                                message, chat_request.model
                            ),
                        }
                    )
                if message.tool_calls:
                    # Tool use message
                    for tool_call in message.tool_calls:
                        tool_input = json.loads(tool_call.function.arguments)
                        messages.append(
                            {
                                "role": message.role,
                                "content": [
                                    {
                                        "toolUse": {
                                            "toolUseId": tool_call.id,
                                            "name": tool_call.function.name,
                                            "input": tool_input,
                                        }
                                    }
                                ],
                            }
                        )
            elif isinstance(message, ToolMessage):
                # Bedrock does not support tool role,
                # Add toolResult to content
                # https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolResultBlock.html

                # Handle different content formats from OpenAI SDK
                tool_content = self._extract_tool_content(message.content)

                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "toolResult": {
                                    "toolUseId": message.tool_call_id,
                                    "content": [{"text": tool_content}],
                                }
                            }
                        ],
                    }
                )

            else:
                # ignore others, such as system messages
                continue
        return self._reframe_multi_payloard(messages, chat_request)

    def _extract_tool_content(self, content) -> str:
        """Extract text content from various OpenAI SDK tool message formats.

        Handles:
        - String content (legacy format)
        - List of content objects (OpenAI SDK 1.91.0+)
        - Nested JSON structures within text content
        """
        try:
            if isinstance(content, str):
                return content

            if isinstance(content, list):
                text_parts = []
                for i, item in enumerate(content):
                    if isinstance(item, dict):
                        # Handle dict with 'text' field
                        if "text" in item:
                            item_text = item["text"]
                            if isinstance(item_text, str):
                                # Try to parse as JSON if it looks like JSON
                                if item_text.strip().startswith('{') and item_text.strip().endswith('}'):
                                    try:
                                        parsed_json = json.loads(item_text)
                                        # Convert JSON object to readable text
                                        text_parts.append(json.dumps(parsed_json, indent=2))
                                    except json.JSONDecodeError:
                                        # Silently fallback to original text
                                        text_parts.append(item_text)
                                else:
                                    text_parts.append(item_text)
                            else:
                                text_parts.append(str(item_text))
                        else:
                            # Handle other dict formats - convert to JSON string
                            text_parts.append(json.dumps(item, indent=2))
                    elif hasattr(item, 'text'):
                        # Handle ToolContent objects
                        text_parts.append(item.text)
                    else:
                        # Convert any other type to string
                        text_parts.append(str(item))
                return "\n".join(text_parts)

            # Fallback for any other type
            return str(content)
        except Exception as e:
            logger.warning("Tool content extraction failed: %s", str(e))
            # Return a safe fallback
            return str(content) if content is not None else ""

    def _reframe_multi_payloard(self, messages: list, chat_request: ChatRequest = None) -> list:
        """Receive messages and reformat them to comply with the Claude format

        With OpenAI format requests, it's not a problem to repeatedly receive messages from the same role, but
        with Claude format requests, you cannot repeatedly receive messages from the same role.

        This method searches through the OpenAI format messages in order and reformats them to the Claude format.

        ```
        openai_format_messages=[
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": "Who are you?"},
        ]

        bedrock_format_messages=[
            {
                "role": "user",
                "content": [
                    {"text": "Hello"},
                    {"text": "Who are you?"}
                ]
            },
        ]
        """
        reformatted_messages = []
        current_role = None
        current_content = []

        # Search through the list of messages and combine messages from the same role into one list
        for message in messages:
            next_role = message["role"]
            next_content = message["content"]

            # If the next role is different from the previous message, add the previous role's messages to the list
            if next_role != current_role:
                if current_content:
                    reformatted_messages.append(
                        {"role": current_role, "content": current_content}
                    )
                # Switch to the new role
                current_role = next_role
                current_content = []

            # Add the message content to current_content
            if isinstance(next_content, str):
                current_content.append({"text": next_content})
            elif isinstance(next_content, list):
                current_content.extend(next_content)

        # Add the last role's messages to the list
        if current_content:
            reformatted_messages.append(
                {"role": current_role, "content": current_content}
            )

        # Add cachePoint to messages if enabled and supported
        if chat_request and reformatted_messages:
            if not self._supports_prompt_caching(chat_request.model):
                return reformatted_messages

            # Determine if messages caching should be enabled
            cache_enabled = ENABLE_PROMPT_CACHING

            if chat_request.extra_body and isinstance(chat_request.extra_body, dict):
                prompt_caching = chat_request.extra_body.get("prompt_caching", {})
                if "messages" in prompt_caching:
                    cache_enabled = prompt_caching.get("messages") is True

            if cache_enabled:
                # Add cachePoint to the last user message content
                for msg in reversed(reformatted_messages):
                    if msg["role"] == "user" and msg.get("content"):
                        # Add cachePoint at the end of user message content
                        msg["content"].append({"cachePoint": {"type": "default"}})
                        if DEBUG:
                            logger.info(f"Added cachePoint to last user message for model {chat_request.model}")
                        break

        return reformatted_messages

    def _parse_request(self, chat_request: ChatRequest) -> dict:
        """Create default converse request body.

        Also perform validations to tool call etc.

        Ref: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
        """
        messages = self._parse_messages(chat_request)
        system_prompts = self._parse_system_prompts(chat_request)

        # Base inference parameters.
        inference_config = {
            "maxTokens": chat_request.max_tokens,
        }

        # Only include optional parameters when specified
        if chat_request.temperature is not None:
            inference_config["temperature"] = chat_request.temperature
        if chat_request.top_p is not None:
            inference_config["topP"] = chat_request.top_p

        # Some models (Claude Sonnet 4.5, Haiku 4.5) don't support both temperature and topP
        # When both are provided, keep temperature and remove topP
        # Resolve profile to underlying model for feature detection
        resolved_model = self._resolve_to_foundation_model(chat_request.model)
        model_lower = resolved_model.lower()

        # Check if model is in the conflict list and both parameters are present
        if "temperature" in inference_config and "topP" in inference_config:
            if any(conflict_model in model_lower for conflict_model in TEMPERATURE_TOPP_CONFLICT_MODELS):
                inference_config.pop("topP", None)
                if DEBUG:
                    logger.info(f"Removed topP for {chat_request.model} (conflicts with temperature)")

        if chat_request.stop is not None:
            stop = chat_request.stop
            if isinstance(stop, str):
                stop = [stop]
            inference_config["stopSequences"] = stop

        args = {
            "modelId": chat_request.model,
            "messages": messages,
            "system": system_prompts,
            "inferenceConfig": inference_config,
        }
        if chat_request.reasoning_effort:
            # reasoning_effort is supported by Claude and DeepSeek v3
            # Different models use different formats
            # Resolve profile to underlying model for feature detection
            resolved_model = self._resolve_to_foundation_model(chat_request.model)
            model_lower = resolved_model.lower()

            if "anthropic.claude" in model_lower:
                # Claude format: reasoning_config = object with budget_tokens
                max_tokens = (
                    chat_request.max_completion_tokens
                    if chat_request.max_completion_tokens
                    else chat_request.max_tokens
                )
                budget_tokens = self._calc_budget_tokens(
                    max_tokens, chat_request.reasoning_effort
                )
                inference_config["maxTokens"] = max_tokens
                # unset topP - Not supported
                inference_config.pop("topP", None)

                args["additionalModelRequestFields"] = {
                    "reasoning_config": {"type": "enabled", "budget_tokens": budget_tokens}
                }
            elif "deepseek.v3" in model_lower or "deepseek.deepseek-v3" in model_lower:
                # DeepSeek v3 format: reasoning_config = string ('low', 'medium', 'high')
                # From Bedrock Playground: {"reasoning_config": "high"}
                args["additionalModelRequestFields"] = {
                    "reasoning_config": chat_request.reasoning_effort  # Direct string: low/medium/high
                }
                if DEBUG:
                    logger.info(f"Applied reasoning_config={chat_request.reasoning_effort} for DeepSeek v3")
            else:
                # For other models (Qwen, etc.), ignore reasoning_effort parameter
                if DEBUG:
                    logger.info(f"reasoning_effort parameter ignored for model {chat_request.model} (not supported)")
        # add tool config
        if chat_request.tools:
            tool_config = {"tools": [self._convert_tool_spec(t.function) for t in chat_request.tools]}

            if chat_request.tool_choice and not chat_request.model.startswith(
                "meta.llama3-1-"
            ):
                if isinstance(chat_request.tool_choice, str):
                    # auto (default) is mapped to {"auto" : {}}
                    # required is mapped to {"any" : {}}
                    if chat_request.tool_choice == "required":
                        tool_config["toolChoice"] = {"any": {}}
                    else:
                        tool_config["toolChoice"] = {"auto": {}}
                else:
                    # Specific tool to use
                    if "function" not in chat_request.tool_choice:
                        raise ValueError("tool_choice must contain 'function' key when specifying a specific tool")
                    tool_config["toolChoice"] = {"tool": {"name": chat_request.tool_choice["function"].get("name", "")}}
            args["toolConfig"] = tool_config
        # Add additional fields to enable extend thinking or other model-specific features
        if chat_request.extra_body:
            # Filter out prompt_caching (our control field, not for Bedrock)
            additional_fields = {
                k: v for k, v in chat_request.extra_body.items()
                if k != "prompt_caching"
            }

            if additional_fields:
                # Only set additionalModelRequestFields if there are actual fields to pass
                args["additionalModelRequestFields"] = additional_fields

                # Extended thinking doesn't support both temperature and topP
                # Remove topP to avoid validation error
                if "thinking" in additional_fields:
                    inference_config.pop("topP", None)

        return args

    def _estimate_reasoning_tokens(self, content: list[dict]) -> int:
        """
        Estimate reasoning tokens from reasoningContent blocks.

        Bedrock doesn't separately report reasoning tokens, so we estimate
        them using tiktoken to maintain OpenAI API compatibility.
        """
        reasoning_text = ""
        for block in content:
            if "reasoningContent" in block:
                reasoning_text += block["reasoningContent"]["reasoningText"].get("text", "")

        if reasoning_text:
            # Use tiktoken to estimate token count
            return len(ENCODER.encode(reasoning_text))
        return 0

    def _create_response(
        self,
        model: str,
        message_id: str,
        content: list[dict] | None = None,
        finish_reason: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
    ) -> ChatResponse:
        message = ChatResponseMessage(
            role="assistant",
        )
        if finish_reason == "tool_use":
            # https://docs.aws.amazon.com/bedrock/latest/userguide/tool-use.html#tool-use-examples
            tool_calls = []
            for part in content:
                if "toolUse" in part:
                    tool = part["toolUse"]
                    tool_calls.append(
                        ToolCall(
                            id=tool["toolUseId"],
                            type="function",
                            function=ResponseFunction(
                                name=tool["name"],
                                arguments=json.dumps(tool["input"]),
                            ),
                        )
                    )
            message.tool_calls = tool_calls
            message.content = None
        else:
            message.content = ""
            for c in content:
                if "reasoningContent" in c:
                    message.reasoning_content = c["reasoningContent"][
                        "reasoningText"
                    ].get("text", "")
                elif "text" in c:
                    message.content = c["text"]
                else:
                    logger.warning(
                        "Unknown tag in message content " + ",".join(c.keys())
                    )
            if message.reasoning_content:
                message.content = f"<think>{message.reasoning_content}</think>{message.content}"
                message.reasoning_content = None

        # Create prompt_tokens_details if cache metrics are available
        prompt_tokens_details = None
        if cache_read_tokens > 0 or cache_creation_tokens > 0:
            # Map Bedrock cache metrics to OpenAI format
            # cached_tokens represents tokens read from cache (cache hits)
            prompt_tokens_details = PromptTokensDetails(
                cached_tokens=cache_read_tokens,
                audio_tokens=0,
            )

        # Create completion_tokens_details if reasoning content exists
        completion_tokens_details = None
        reasoning_tokens = self._estimate_reasoning_tokens(content) if content else 0
        if reasoning_tokens > 0:
            completion_tokens_details = CompletionTokensDetails(
                reasoning_tokens=reasoning_tokens,
                audio_tokens=0,
            )

        response = ChatResponse(
            id=message_id,
            model=model,
            choices=[
                Choice(
                    index=0,
                    message=message,
                    finish_reason=self._convert_finish_reason(finish_reason),
                    logprobs=None,
                )
            ],
            usage=Usage(
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=total_tokens if total_tokens > 0 else input_tokens + output_tokens,
                prompt_tokens_details=prompt_tokens_details,
                completion_tokens_details=completion_tokens_details,
            ),
        )
        response.system_fingerprint = "fp"
        response.object = "chat.completion"
        response.created = int(time.time())
        return response

    def _create_response_stream(
        self, model_id: str, message_id: str, chunk: dict
    ) -> ChatStreamResponse | None:
        """Parsing the Bedrock stream response chunk.

        Ref: https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html#message-inference-examples
        """
        if DEBUG:
            logger.info("Bedrock response chunk: " + str(chunk))

        finish_reason = None
        message = None
        usage = None

        if "messageStart" in chunk:
            message = ChatResponseMessage(
                role=chunk["messageStart"]["role"],
                content="",
            )

        if "contentBlockStart" in chunk:
            # tool call start
            delta = chunk["contentBlockStart"]["start"]
            if "toolUse" in delta:
                # first index is content
                index = chunk["contentBlockStart"]["contentBlockIndex"] - 1
                message = ChatResponseMessage(
                    tool_calls=[
                        ToolCall(
                            index=index,
                            type="function",
                            id=delta["toolUse"]["toolUseId"],
                            function=ResponseFunction(
                                name=delta["toolUse"]["name"],
                                arguments="",
                            ),
                        )
                    ]
                )

        if "contentBlockDelta" in chunk:
            delta = chunk["contentBlockDelta"]["delta"]
            if "text" in delta:
                # Regular text content - close thinking tag if open
                content = delta["text"]
                if self.think_emitted:
                    # Transition from reasoning to regular text
                    content = "</think>" + content
                    self.think_emitted = False
                message = ChatResponseMessage(content=content)
            elif "reasoningContent" in delta:
                if "text" in delta["reasoningContent"]:
                    content = delta["reasoningContent"]["text"]
                    if not self.think_emitted:
                        # Start of reasoning content
                        content = "<think>" + content
                        self.think_emitted = True
                    message = ChatResponseMessage(content=content)
                elif "signature" in delta["reasoningContent"]:
                    # Port of "signature_delta" (for models that send it)
                    if self.think_emitted:
                        message = ChatResponseMessage(content="</think>")
                        self.think_emitted = False
                    else:
                        return None  # Ignore signature if no <think> started
            else:
                # tool use
                index = chunk["contentBlockDelta"]["contentBlockIndex"] - 1
                message = ChatResponseMessage(
                    tool_calls=[
                        ToolCall(
                            index=index,
                            function=ResponseFunction(
                                arguments=delta["toolUse"]["input"],
                            ),
                        )
                    ]
                )

        if "messageStop" in chunk:
            # Safety check: Close any open thinking tags before message stops
            if self.think_emitted:
                self.think_emitted = False
                return ChatStreamResponse(
                    id=message_id,
                    model=model_id,
                    choices=[
                        ChoiceDelta(
                            index=0,
                            delta=ChatResponseMessage(content="</think>"),
                            logprobs=None,
                            finish_reason=None,
                        )
                    ],
                )
            message = ChatResponseMessage()
            finish_reason = chunk["messageStop"]["stopReason"]

        if "metadata" in chunk:
            # usage information in metadata.
            metadata = chunk["metadata"]
            if "usage" in metadata:
                # token usage
                usage_data = metadata["usage"]

                # Extract prompt caching metrics if available
                cache_read_tokens = usage_data.get("cacheReadInputTokens", 0)
                cache_creation_tokens = usage_data.get("cacheWriteInputTokens", 0)

                # Create prompt_tokens_details if cache metrics are available
                prompt_tokens_details = None
                if cache_read_tokens > 0 or cache_creation_tokens > 0:
                    prompt_tokens_details = PromptTokensDetails(
                        cached_tokens=cache_read_tokens,
                        audio_tokens=0,
                    )

                # Calculate actual prompt tokens
                # Bedrock's totalTokens includes all tokens
                # prompt_tokens = totalTokens - outputTokens
                total_tokens = usage_data["totalTokens"]
                output_tokens = usage_data["outputTokens"]
                actual_prompt_tokens = total_tokens - output_tokens

                return ChatStreamResponse(
                    id=message_id,
                    model=model_id,
                    choices=[],
                    usage=Usage(
                        prompt_tokens=actual_prompt_tokens,
                        completion_tokens=output_tokens,
                        total_tokens=total_tokens,
                        prompt_tokens_details=prompt_tokens_details,
                    ),
                )

        if message:
            return ChatStreamResponse(
                id=message_id,
                model=model_id,
                choices=[
                    ChoiceDelta(
                        index=0,
                        delta=message,
                        logprobs=None,
                        finish_reason=self._convert_finish_reason(finish_reason),
                    )
                ],
                usage=usage,
            )

        return None

    def _parse_image(self, image_url: str) -> tuple[bytes, str]:
        """Try to get the raw data from an image url.

        Ref: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ImageSource.html
        returns a tuple of (Image Data, Content Type)
        """
        pattern = r"^data:(image/[a-z]*);base64,\s*"
        content_type = re.search(pattern, image_url)
        # if already base64 encoded.
        # Only supports 'image/jpeg', 'image/png', 'image/gif' or 'image/webp'
        if content_type:
            image_data = re.sub(pattern, "", image_url)
            return base64.b64decode(image_data), content_type.group(1)

        # Send a request to the image URL
        response = requests.get(image_url, timeout=30)
        # Check if the request was successful
        if response.status_code == 200:
            content_type = response.headers.get("Content-Type")
            if not content_type.startswith("image"):
                content_type = "image/jpeg"
            # Get the image content
            image_content = response.content
            return image_content, content_type
        else:
            raise HTTPException(
                status_code=500, detail="Unable to access the image url"
            )

    def _parse_content_parts(
        self,
        message: UserMessage | AssistantMessage,
        model_id: str,
    ) -> list[dict]:
        if isinstance(message.content, str):
            return [
                {
                    "text": message.content,
                }
            ]
        content_parts = []
        for part in message.content:
            if isinstance(part, TextContent):
                content_parts.append(
                    {
                        "text": part.text,
                    }
                )
            elif isinstance(part, ImageContent):
                if not self.is_supported_modality(model_id, modality="IMAGE"):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Multimodal message is currently not supported by {model_id}",
                    )
                image_data, content_type = self._parse_image(part.image_url.url)
                content_parts.append(
                    {
                        "image": {
                            "format": content_type[6:],  # image/
                            "source": {"bytes": image_data},
                        },
                    }
                )
            else:
                # Ignore..
                continue
        return content_parts

    @staticmethod
    def is_supported_modality(model_id: str, modality: str = "IMAGE") -> bool:
        model = bedrock_model_list.get(model_id, {})
        modalities = model.get("modalities", [])
        if modality in modalities:
            return True
        return False

    def _convert_tool_spec(self, func: Function) -> dict:
        return {
            "toolSpec": {
                "name": func.name,
                "description": func.description,
                "inputSchema": {
                    "json": func.parameters,
                },
            }
        }

    def _calc_budget_tokens(
        self, max_tokens: int, reasoning_effort: Literal["low", "medium", "high"]
    ) -> int:
        # Helper function to calculate budget_tokens based on the max_tokens.
        # Ratio for efforts:  Low - 30%, medium - 60%, High: Max token - 1
        # Note that The minimum budget_tokens is 1,024 tokens so far.
        # But it may be changed for different models in the future.
        if reasoning_effort == "low":
            return int(max_tokens * 0.3)
        elif reasoning_effort == "medium":
            return int(max_tokens * 0.6)
        else:
            return max_tokens - 1

    def _convert_finish_reason(self, finish_reason: str | None) -> str | None:
        """
        Below is a list of finish reason according to OpenAI doc:

        - stop: if the model hit a natural stop point or a provided stop sequence,
        - length: if the maximum number of tokens specified in the request was reached,
        - content_filter: if content was omitted due to a flag from our content filters,
        - tool_calls: if the model called a tool
        """
        if finish_reason:
            finish_reason_mapping = {
                "tool_use": "tool_calls",
                "finished": "stop",
                "end_turn": "stop",
                "max_tokens": "length",
                "stop_sequence": "stop",
                "complete": "stop",
                "content_filtered": "content_filter",
            }
            return finish_reason_mapping.get(
                finish_reason.lower(), finish_reason.lower()
            )
        return None


class BedrockEmbeddingsModel(BaseEmbeddingsModel, ABC):
    accept = "application/json"
    content_type = "application/json"

    def _invoke_model(self, args: dict, model_id: str):
        body = json.dumps(args)
        if DEBUG:
            logger.info("Invoke Bedrock Model: " + model_id)
            logger.info("Bedrock request body: " + body)
        try:
            return bedrock_runtime.invoke_model(
                body=body,
                modelId=model_id,
                accept=self.accept,
                contentType=self.content_type,
            )
        except bedrock_runtime.exceptions.ValidationException as e:
            logger.error("Validation Error: " + str(e))
            raise HTTPException(status_code=400, detail=str(e))
        except bedrock_runtime.exceptions.ThrottlingException as e:
            logger.error("Throttling Error: " + str(e))
            raise HTTPException(status_code=429, detail=str(e))
        except Exception as e:
            logger.error(e)
            raise HTTPException(status_code=500, detail=str(e))

    def _create_response(
        self,
        embeddings: list[float],
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        encoding_format: Literal["float", "base64"] = "float",
    ) -> EmbeddingsResponse:
        data = []
        for i, embedding in enumerate(embeddings):
            if encoding_format == "base64":
                arr = np.array(embedding, dtype=np.float32)
                arr_bytes = arr.tobytes()
                encoded_embedding = base64.b64encode(arr_bytes)
                data.append(Embedding(index=i, embedding=encoded_embedding))
            else:
                data.append(Embedding(index=i, embedding=embedding))
        response = EmbeddingsResponse(
            data=data,
            model=model,
            usage=EmbeddingsUsage(
                prompt_tokens=input_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )
        if DEBUG:
            logger.info("Proxy response :" + response.model_dump_json())
        return response


class CohereEmbeddingsModel(BedrockEmbeddingsModel):
    def _parse_args(self, embeddings_request: EmbeddingsRequest) -> dict:
        texts = []
        if isinstance(embeddings_request.input, str):
            texts = [embeddings_request.input]
        elif isinstance(embeddings_request.input, list):
            texts = embeddings_request.input
        elif isinstance(embeddings_request.input, Iterable):
            # For encoded input
            # The workaround is to use tiktoken to decode to get the original text.
            encodings = []
            for inner in embeddings_request.input:
                if isinstance(inner, int):
                    # Iterable[int]
                    encodings.append(inner)
                else:
                    # Iterable[Iterable[int]]
                    text = ENCODER.decode(list(inner))
                    texts.append(text)
            if encodings:
                texts.append(ENCODER.decode(encodings))

        # Maximum of 2048 characters
        args = {
            "texts": texts,
            "input_type": "search_document",
            "truncate": "END",  # "NONE|START|END"
        }
        return args

    def embed(self, embeddings_request: EmbeddingsRequest) -> EmbeddingsResponse:
        response = self._invoke_model(
            args=self._parse_args(embeddings_request), model_id=embeddings_request.model
        )
        response_body = json.loads(response.get("body").read())
        if DEBUG:
            logger.info("Bedrock response body: " + str(response_body))

        return self._create_response(
            embeddings=response_body["embeddings"],
            model=embeddings_request.model,
            encoding_format=embeddings_request.encoding_format,
        )


class TitanEmbeddingsModel(BedrockEmbeddingsModel):
    def _parse_args(self, embeddings_request: EmbeddingsRequest) -> dict:
        if isinstance(embeddings_request.input, str):
            input_text = embeddings_request.input
        elif (
            isinstance(embeddings_request.input, list)
            and len(embeddings_request.input) == 1
        ):
            input_text = embeddings_request.input[0]
        else:
            raise ValueError(
                "Amazon Titan Embeddings models support only single strings as input."
            )
        args = {
            "inputText": input_text,
            # Note: inputImage is not supported!
        }
        if embeddings_request.model == "amazon.titan-embed-image-v1":
            args["embeddingConfig"] = (
                embeddings_request.embedding_config
                if embeddings_request.embedding_config
                else {"outputEmbeddingLength": 1024}
            )
        return args

    def embed(self, embeddings_request: EmbeddingsRequest) -> EmbeddingsResponse:
        response = self._invoke_model(
            args=self._parse_args(embeddings_request), model_id=embeddings_request.model
        )
        response_body = json.loads(response.get("body").read())
        if DEBUG:
            logger.info("Bedrock response body: " + str(response_body))

        return self._create_response(
            embeddings=[response_body["embedding"]],
            model=embeddings_request.model,
            input_tokens=response_body["inputTextTokenCount"],
        )


def get_embeddings_model(model_id: str) -> BedrockEmbeddingsModel:
    model_name = SUPPORTED_BEDROCK_EMBEDDING_MODELS.get(model_id, "")
    if DEBUG:
        logger.info("model name is " + model_name)
    match model_name:
        case "Cohere Embed Multilingual" | "Cohere Embed English":
            return CohereEmbeddingsModel()
        case "Titan Embeddings G2 - Text":
            return TitanEmbeddingsModel()
        case _:
            logger.error("Unsupported model id " + model_id)
            raise HTTPException(
                status_code=400,
                detail="Unsupported embedding model id " + model_id,
            )
