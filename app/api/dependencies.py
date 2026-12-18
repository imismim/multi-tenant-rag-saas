import uuid
from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.dependencies import get_access_token_codec
from app.core.security import AccessTokenCodec
from app.domain.errors import AuthenticationError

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
