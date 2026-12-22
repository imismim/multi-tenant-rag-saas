from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.dependencies import require_role
from app.api.schemas.chat import ChatRequest, DeltaEvent, DoneEvent, ErrorEvent, SourcesEvent
from app.core.dependencies import get_answer_service
from app.domain.entities import Membership, WorkspaceRole
from app.services.answers import (
    AnswerDelta,
    AnswerDone,
    AnswerEvent,
    AnswerFailed,
    AnswerService,
    AnswerSources,
)

router = APIRouter(prefix="/workspaces/{workspace_id}/chat", tags=["chat"])

AsMember = Annotated[Membership, Depends(require_role(WorkspaceRole.MEMBER))]
Answers = Annotated[AnswerService, Depends(get_answer_service)]


@router.post(
    "",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "The answer, streamed"}},
)
async def chat(body: ChatRequest, actor: AsMember, service: Answers) -> StreamingResponse:
    """Answer `question` from the workspace's documents, as server-sent events.

    The events are `sources`, any number of `delta`, then `done`; or `error` as the last one
    if the model fails. Errors before the stream starts are ordinary JSON errors.

    `actor` comes before `service`: a non-member gets 404 even when chat is unavailable.
    """
    events = await service.answer(actor, body.question)
    return StreamingResponse(
        _server_sent(events),
        media_type="text/event-stream",
        # X-Accel-Buffering: nginx would otherwise collect the answer before passing it on.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _server_sent(events: AsyncGenerator[AnswerEvent]) -> AsyncGenerator[str]:
    async with aclosing(events):  # a client that disconnects also ends the model request
        async for event in events:
            name, data = _named(event)
            # JSON escapes line breaks, so the data is always one line.
            yield f"event: {name}\ndata: {data.model_dump_json()}\n\n"


def _named(event: AnswerEvent) -> tuple[str, BaseModel]:
    match event:
        case AnswerSources():
            return "sources", SourcesEvent.of(event)
        case AnswerDelta(text):
            return "delta", DeltaEvent(text=text)
        case AnswerDone():
            return "done", DoneEvent.of(event)
        case AnswerFailed(code, message):
            return "error", ErrorEvent(code=code, message=message)
