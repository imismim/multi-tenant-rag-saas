from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.dependencies import require_role
from app.api.schemas.search import SearchRequest, SearchResponse
from app.core.dependencies import get_search_service
from app.domain.entities import Membership, WorkspaceRole
from app.services.search import SearchService

router = APIRouter(prefix="/workspaces/{workspace_id}/search", tags=["search"])

AsMember = Annotated[Membership, Depends(require_role(WorkspaceRole.MEMBER))]
Search = Annotated[SearchService, Depends(get_search_service)]


@router.post("", response_model=SearchResponse)
async def search(body: SearchRequest, actor: AsMember, service: Search) -> SearchResponse:
    """The workspace's most relevant chunks for `query`, best first, with their sources.

    `actor` comes before `service`: a non-member gets 404 even when search is unavailable.
    """
    return SearchResponse.of(await service.search(actor, body.query, body.top_k))
