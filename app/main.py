from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import auth, chat, documents, health, members, search, workspaces
from app.api.errors import register_exception_handlers
from app.core.config import Settings, get_settings
from app.core.dependencies import AppResources, build_resources
from app.core.logging import configure_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    """App factory. Run with `uvicorn app.main:create_app --factory`.

    There is no module-level `app`, so importing this module never reads settings.
    """
    settings = settings or get_settings()
    configure_logging(settings.log_level)
    resources = build_resources(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        current: AppResources = app.state.resources
        await current.start()
        yield
        await current.aclose()

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.state.resources = resources
    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(workspaces.router)
    app.include_router(members.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(chat.router)
    return app
