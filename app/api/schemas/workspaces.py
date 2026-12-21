import uuid
from datetime import datetime

from pydantic import BaseModel

from app.api.schemas.common import Name
from app.domain.entities import UserWorkspace, WorkspaceRole


class WorkspaceRequest(BaseModel):
    name: Name


class WorkspaceResponse(BaseModel):
    id: uuid.UUID
    name: str
    created_at: datetime
    role: WorkspaceRole  # the caller's role in this workspace

    @classmethod
    def of(cls, item: UserWorkspace) -> "WorkspaceResponse":
        workspace = item.workspace
        return cls(
            id=workspace.id, name=workspace.name, created_at=workspace.created_at, role=item.role
        )
