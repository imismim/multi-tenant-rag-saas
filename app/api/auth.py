from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api.dependencies import CurrentUserId
from app.api.schemas.auth import (
    LoginRequest,
    RefreshTokenRequest,
    RegisterRequest,
    TokenPairResponse,
    UserResponse,
)
from app.core.dependencies import get_auth_service
from app.domain.entities import User
from app.services.auth import AuthService, TokenPair

router = APIRouter(prefix="/auth", tags=["auth"])

Auth = Annotated[AuthService, Depends(get_auth_service)]


def _user(user: User) -> UserResponse:
    return UserResponse(id=user.id, email=user.email, name=user.name, created_at=user.created_at)


def _tokens(pair: TokenPair) -> TokenPairResponse:
    return TokenPairResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        expires_in=pair.expires_in,
    )


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register(body: RegisterRequest, auth: Auth) -> UserResponse:
    user = await auth.register(email=body.email, password=body.password, name=body.name)
    return _user(user)


@router.post("/login")
async def login(body: LoginRequest, auth: Auth) -> TokenPairResponse:
    return _tokens(await auth.login(email=body.email, password=body.password))


@router.post("/refresh")
async def refresh(body: RefreshTokenRequest, auth: Auth) -> TokenPairResponse:
    return _tokens(await auth.refresh(body.refresh_token))


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(body: RefreshTokenRequest, auth: Auth) -> Response:
    await auth.logout(body.refresh_token)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me")
async def me(user_id: CurrentUserId, auth: Auth) -> UserResponse:
    return _user(await auth.get_user(user_id))
