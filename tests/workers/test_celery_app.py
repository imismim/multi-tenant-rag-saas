"""The Celery app's configuration and task registration. No broker."""

from typing import Any

import pytest

from app.core.config import Settings
from app.domain.indexing import INDEX_DOCUMENT_TASK, INDEXING_QUEUE
from app.workers.celery_app import celery_app, celery_config, check_worker_startup
from app.workers.tasks import index_document

BASE: dict[str, Any] = {
    "database_url": "postgresql+asyncpg://unused@localhost/unused",
    "redis_url": "redis://localhost:6379/0",
    "jwt_secret": "x" * 32,
    "celery_broker_url": "amqp://user:pass@rabbitmq:5672//",
}


def make_settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **{**BASE, **overrides})


def test_config_follows_the_spec() -> None:
    config = celery_config(make_settings(indexing_time_limit_seconds=900))

    assert config["broker_url"] == "amqp://user:pass@rabbitmq:5672//"
    assert config["task_acks_late"] is True
    assert config["task_reject_on_worker_lost"] is True
    assert config["worker_prefetch_multiplier"] == 1
    assert config["task_ignore_result"] is True
    assert config["task_serializer"] == "json"
    assert config["accept_content"] == ["json"]
    assert config["task_default_queue"] == INDEXING_QUEUE == "indexing"
    assert config["task_soft_time_limit"] == 900
    assert config["task_time_limit"] == 960  # the hard limit is 60 s more


def test_the_task_is_registered_under_its_wire_name() -> None:
    registered = celery_app.tasks[INDEX_DOCUMENT_TASK]

    assert index_document.name == registered.name == INDEX_DOCUMENT_TASK == "index_document"
    # Retries are bounded by INDEXING_MAX_ATTEMPTS in the task itself.
    assert registered.max_retries is None


def test_the_worker_refuses_to_start_without_a_voyage_api_key() -> None:
    with pytest.raises(SystemExit, match="VOYAGE_API_KEY"):
        check_worker_startup(make_settings())
    with pytest.raises(SystemExit, match="VOYAGE_API_KEY"):
        check_worker_startup(make_settings(voyage_api_key="  "))


def test_the_worker_starts_with_a_voyage_api_key() -> None:
    check_worker_startup(make_settings(voyage_api_key="pa-key"))
