import uuid
from collections.abc import Awaitable, Callable
from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.dependencies import get_access_token_codec, get_workspace_service
from app.core.security import AccessTokenCodec
from app.domain.entities import Membership, WorkspaceRole
from app.domain.errors import AuthenticationError
from app.services.workspaces import WorkspaceService

# auto_error=False: a missing token becomes our 401 body instead of FastAPI's 403.
_bearer = HTTPBearer(auto_error=False)


def get_current_user_id(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    access_tokens: Annotated[AccessTokenCodec, Depends(get_access_token_codec)],
) -> uuid.UUID:
    """Verify the bearer access token. No DB lookup."""
    if credentials is None:
        raise AuthenticationError("Missing bearer token.", code="invalid_token")
    return access_tokens.verify(credentials.credentials)


CurrentUserId = Annotated[uuid.UUID, Depends(get_current_user_id)]


def require_role(min_role: WorkspaceRole) -> Callable[..., Awaitable[Membership]]:
    """Dependency for routes under `/workspaces/{workspace_id}`: the caller's membership.

    Non-members get 404 and members below `min_role` get 403; the service decides,
    this dependency never queries the database itself.
    """

    async def dependency(
        workspace_id: uuid.UUID,
        user_id: CurrentUserId,
        workspaces: Annotated[WorkspaceService, Depends(get_workspace_service)],
    ) -> Membership:
        return await workspaces.authorize(workspace_id, user_id, min_role)

    return dependency
