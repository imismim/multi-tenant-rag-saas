"""The Celery app of the indexing worker.

Run: `celery -A app.workers.celery_app worker -l info -Q indexing`. Settings are read lazily,
when Celery first needs its configuration, so importing this module reads nothing.
"""

from typing import Any

from celery import Celery
from celery.signals import setup_logging, worker_init

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.core.worker import WorkerConfigError, check_worker_settings
from app.domain.indexing import INDEXING_QUEUE

logger = get_logger(__name__)

HARD_TIME_LIMIT_MARGIN_SECONDS = 60


def celery_config(settings: Settings) -> dict[str, Any]:  # Any: Celery settings are mixed
    return {
        "broker_url": settings.celery_broker_url,
        "broker_connection_retry_on_startup": True,
        # Acknowledge after the task ends; a message whose worker died is delivered again.
        "task_acks_late": True,
        "task_reject_on_worker_lost": True,
        "worker_prefetch_multiplier": 1,
        "task_ignore_result": True,  # no result backend
        "task_serializer": "json",
        "accept_content": ["json"],
        "task_default_queue": INDEXING_QUEUE,
        "task_soft_time_limit": settings.indexing_time_limit_seconds,
        "task_time_limit": settings.indexing_time_limit_seconds + HARD_TIME_LIMIT_MARGIN_SECONDS,
    }


celery_app = Celery("rag", include=["app.workers.tasks"])
celery_app.add_defaults(lambda: celery_config(get_settings()))


def check_worker_startup(settings: Settings) -> None:
    """Stop the worker before it consumes anything if its settings cannot index."""
    try:
        check_worker_settings(settings)
    except WorkerConfigError as exc:
        logger.critical("worker cannot start", extra={"reason": str(exc)})
        # SystemExit, not an Exception: Celery logs and ignores exceptions from signals.
        raise SystemExit(str(exc)) from None


# Celery is untyped, so its decorators are too.
@worker_init.connect  # type: ignore[untyped-decorator]
def _on_worker_init(**_: object) -> None:
    check_worker_startup(get_settings())


@setup_logging.connect  # type: ignore[untyped-decorator]
def _on_setup_logging(**_: object) -> None:
    """JSON logs like the web app's, instead of Celery's own format."""
    configure_logging(get_settings().log_level)
