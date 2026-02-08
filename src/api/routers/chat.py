from typing import Annotated

from fastapi import APIRouter, Body, Depends
from fastapi.responses import StreamingResponse

from api.auth import api_key_auth
from api.models.bedrock import BedrockModel
from api.schema import ChatRequest, ChatResponse, ChatStreamResponse, Error, ResponsesRequest
from api.setting import DEFAULT_MODEL

router = APIRouter(
    prefix="",
    dependencies=[Depends(api_key_auth)],
    # responses={404: {"description": "Not found"}},
)


@router.post(
    "/chat/completions", response_model=ChatResponse | ChatStreamResponse | Error, response_model_exclude_unset=True
)
async def chat_completions(
    chat_request: Annotated[
        ChatRequest,
        Body(
            examples=[
                {
                    "model": "anthropic.claude-3-sonnet-20240229-v1:0",
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": "Hello!"},
                    ],
                }
            ],
        ),
    ],
):
    if chat_request.model.lower().startswith("gpt-"):
        chat_request.model = DEFAULT_MODEL

    model = BedrockModel()
    model.validate(chat_request)
    if chat_request.stream:
        return StreamingResponse(content=model.chat_stream(chat_request), media_type="text/event-stream")
    return await model.chat(chat_request)


@router.post("/responses")
async def create_response(
    response_request: Annotated[
        ResponsesRequest,
        Body(
            examples=[
                {
                    "model": "anthropic.claude-3-sonnet-20240229-v1:0",
                    "input": "Hello!",
                }
            ],
        ),
    ],
):
    model = BedrockModel()
    chat_request = model.build_chat_request_from_responses(response_request)

    if chat_request.model.lower().startswith("gpt-"):
        chat_request.model = DEFAULT_MODEL

    # Exception will be raised if model not supported.
    model.validate(chat_request)

    response_id = model.generate_response_id()
    if response_request.stream:
        return StreamingResponse(
            content=model.responses_stream(chat_request, response_request, response_id),
            media_type="text/event-stream",
        )

    chat_response = await model.chat(chat_request)
    return model.chat_response_to_responses(response_request, chat_response, response_id)
