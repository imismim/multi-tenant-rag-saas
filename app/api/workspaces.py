from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import CurrentUserId, require_role
from app.api.schemas.workspaces import WorkspaceRequest, WorkspaceResponse
from app.core.dependencies import get_workspace_service
from app.domain.entities import Membership, WorkspaceRole
from app.services.workspaces import WorkspaceService

router = APIRouter(prefix="/workspaces", tags=["workspaces"])

Workspaces = Annotated[WorkspaceService, Depends(get_workspace_service)]
AsMember = Annotated[Membership, Depends(require_role(WorkspaceRole.MEMBER))]
AsOwner = Annotated[Membership, Depends(require_role(WorkspaceRole.OWNER))]


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_workspace(
    body: WorkspaceRequest, user_id: CurrentUserId, workspaces: Workspaces
) -> WorkspaceResponse:
    return WorkspaceResponse.of(await workspaces.create(user_id, body.name))


@router.get("")
async def list_workspaces(
    user_id: CurrentUserId, workspaces: Workspaces
) -> list[WorkspaceResponse]:
    return [WorkspaceResponse.of(item) for item in await workspaces.list_for_user(user_id)]


@router.get("/{workspace_id}")
async def get_workspace(actor: AsMember, workspaces: Workspaces) -> WorkspaceResponse:
    return WorkspaceResponse.of(await workspaces.get(actor))


@router.patch("/{workspace_id}")
async def rename_workspace(
    body: WorkspaceRequest, actor: AsOwner, workspaces: Workspaces
) -> WorkspaceResponse:
    return WorkspaceResponse.of(await workspaces.rename(actor, body.name))


@router.delete("/{workspace_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_workspace(actor: AsOwner, workspaces: Workspaces) -> Response:
    await workspaces.delete(actor)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
