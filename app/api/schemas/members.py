import uuid
from datetime import datetime

from pydantic import BaseModel

from app.api.schemas.common import Email
from app.domain.entities import Member, WorkspaceRole


class AddMemberRequest(BaseModel):
    email: Email
    role: WorkspaceRole


class ChangeRoleRequest(BaseModel):
    role: WorkspaceRole


class MemberResponse(BaseModel):
    user_id: uuid.UUID
    email: str
    name: str
    role: WorkspaceRole
    created_at: datetime  # when they joined the workspace

    @classmethod
    def of(cls, member: Member) -> "MemberResponse":
        return cls(
            user_id=member.user_id,
            email=member.email,
            name=member.name,
            role=member.role,
            created_at=member.created_at,
        )
