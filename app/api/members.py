import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import require_role
from app.api.schemas.members import AddMemberRequest, ChangeRoleRequest, MemberResponse
from app.core.dependencies import get_membership_service
from app.domain.entities import Membership, WorkspaceRole
from app.services.memberships import MembershipService

router = APIRouter(prefix="/workspaces/{workspace_id}/members", tags=["members"])

Members = Annotated[MembershipService, Depends(get_membership_service)]
AsMember = Annotated[Membership, Depends(require_role(WorkspaceRole.MEMBER))]
AsAdmin = Annotated[Membership, Depends(require_role(WorkspaceRole.ADMIN))]


@router.get("")
async def list_members(actor: AsMember, members: Members) -> list[MemberResponse]:
    return [MemberResponse.of(member) for member in await members.list_members(actor)]


@router.post("", status_code=status.HTTP_201_CREATED)
async def add_member(body: AddMemberRequest, actor: AsAdmin, members: Members) -> MemberResponse:
    return MemberResponse.of(await members.add(actor, body.email, body.role))


@router.patch("/{user_id}")
async def change_role(
    user_id: uuid.UUID, body: ChangeRoleRequest, actor: AsAdmin, members: Members
) -> MemberResponse:
    return MemberResponse.of(await members.change_role(actor, user_id, body.role))


# Minimum role is member: anyone may leave; removing others needs admin (checked in the service).
@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_member(user_id: uuid.UUID, actor: AsMember, members: Members) -> Response:
    await members.remove(actor, user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
