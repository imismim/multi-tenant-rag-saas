import uuid

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import USERS_EMAIL_UNIQUE_INDEX, UserModel
from app.domain.entities import User, normalize_email
from app.domain.errors import ConflictError


def _to_entity(model: UserModel) -> User:
    return User(
        id=model.id,
        email=model.email,
        name=model.name,
        password_hash=model.password_hash,
        created_at=model.created_at,
    )


class UserRepository:
    """Users are global (not tenant data), so queries here take no `workspace_id`."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, *, email: str, name: str, password_hash: str) -> User:
        """Insert a user; raise `ConflictError("email_taken")` if the email is registered."""
        model = UserModel(email=normalize_email(email), name=name, password_hash=password_hash)
        try:
            # A savepoint, so a duplicate leaves the surrounding transaction usable.
            async with self._session.begin_nested():
                self._session.add(model)
        except IntegrityError as exc:
            if USERS_EMAIL_UNIQUE_INDEX in str(exc.orig):
                raise ConflictError(
                    "This email is already registered.", code="email_taken"
                ) from exc
            raise
        return _to_entity(model)

    async def get(self, user_id: uuid.UUID) -> User | None:
        model = await self._session.get(UserModel, user_id)
        return _to_entity(model) if model is not None else None

    async def get_by_email(self, email: str) -> User | None:
        model = await self._session.scalar(
            select(UserModel).where(func.lower(UserModel.email) == normalize_email(email))
        )
        return _to_entity(model) if model is not None else None
