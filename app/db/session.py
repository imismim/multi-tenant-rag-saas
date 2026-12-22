from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool


def create_engine(database_url: str, *, pooled: bool = True) -> AsyncEngine:
    """`pooled=False` opens a connection per session: for engines used from more than one
    event loop (the worker runs each task in a new loop); pooled connections belong to a loop.
    """
    if not pooled:
        return create_async_engine(database_url, poolclass=NullPool)
    return create_async_engine(database_url, pool_pre_ping=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    # expire_on_commit=False: async code must not lazy-load attributes after commit.
    return async_sessionmaker(engine, expire_on_commit=False)
