import asyncio
import uuid
from dataclasses import dataclass

from app.core.security import AccessTokenCodec, PasswordHasher
from app.domain.entities import User
from app.domain.errors import AuthenticationError, InvalidInputError
from app.repositories.users import UserRepository
from app.services.refresh_tokens import RefreshTokenService


@dataclass(frozen=True, slots=True)
class TokenPair:
    access_token: str
    refresh_token: str
    expires_in: int  # access token lifetime, seconds


class AuthService:
    """Registration, login and the token lifecycle.

    Argon2 is CPU-bound by design, so hashing runs in a worker thread to keep the event
    loop free.
    """

    def __init__(
        self,
        *,
        users: UserRepository,
        password_hasher: PasswordHasher,
        access_tokens: AccessTokenCodec,
        refresh_tokens: RefreshTokenService,
        password_min_length: int,
    ) -> None:
        self._users = users
        self._hasher = password_hasher
        self._access_tokens = access_tokens
        self._refresh_tokens = refresh_tokens
        self._password_min_length = password_min_length

    async def register(self, *, email: str, password: str, name: str) -> User:
        if len(password) < self._password_min_length:
            raise InvalidInputError(
                f"Password must be at least {self._password_min_length} characters."
            )
        password_hash = await asyncio.to_thread(self._hasher.hash, password)
        return await self._users.add(email=email, name=name, password_hash=password_hash)

    async def login(self, *, email: str, password: str) -> TokenPair:
        user = await self._users.get_by_email(email)
        if user is None:
            # Same cost as a real check, so timing does not reveal registered emails.
            await asyncio.to_thread(self._hasher.verify_dummy, password)
            raise _invalid_credentials()
        if not await asyncio.to_thread(self._hasher.verify, user.password_hash, password):
            raise _invalid_credentials()
        return self._pair(user.id, await self._refresh_tokens.issue(user.id))

    async def refresh(self, refresh_token: str) -> TokenPair:
        rotated = await self._refresh_tokens.rotate(refresh_token)
        return self._pair(rotated.user_id, rotated.token)

    async def logout(self, refresh_token: str) -> None:
        await self._refresh_tokens.revoke(refresh_token)

    async def get_user(self, user_id: uuid.UUID) -> User:
        user = await self._users.get(user_id)
        if user is None:
            raise AuthenticationError("Invalid or expired token.", code="invalid_token")
        return user

    def _pair(self, user_id: uuid.UUID, refresh_token: str) -> TokenPair:
        return TokenPair(
            access_token=self._access_tokens.issue(user_id),
            refresh_token=refresh_token,
            expires_in=int(self._access_tokens.ttl.total_seconds()),
        )


def _invalid_credentials() -> AuthenticationError:
    return AuthenticationError("Invalid email or password.")
