from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from typing import ClassVar

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.dependencies import AppResources, build_resources
from app.db.models import EMBEDDING_DIMENSION, ChunkModel, WorkspaceModel
from evals.dataset import Dataset, Question
from evals.retrieval import index_corpus, run_retrieval
from tests.fakes import FakeReranker

pytestmark = pytest.mark.db

LAMP, HUB, SHIPPING = "Lamps last four years.", "Hubs need a cable.", "Parcels take a week."
DATASET = Dataset(
    documents={"lamp.md": LAMP.encode(), "hub.md": HUB.encode(), "ship.md": SHIPPING.encode()},
    questions=[
        Question("words", "need a cable", "hub.md", "need a cable", (("cable",),), ("en",)),
        Question("meaning", "warranty", "lamp.md", "four years", (("four",),), ("en",)),
        Question("none", "football", None, None, (), ("en",)),
    ],
)


class TopicEmbedder:
    """One axis per topic; 'warranty' is close to the lamp, football nearest to shipping."""

    AXES: ClassVar[dict[str, tuple[float, float, float]]] = {
        LAMP: (1.0, 0.0, 0.0),
        HUB: (0.0, 1.0, 0.0),
        SHIPPING: (0.0, 0.0, 1.0),
        "need a cable": (0.0, 0.5, 1.0),  # vector search alone prefers the wrong chunk
        "warranty": (1.0, 0.2, 0.1),
        "football": (0.1, 0.2, 1.0),
    }

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [await self.embed_query(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [*self.AXES[text], *[0.0] * (EMBEDDING_DIMENSION - 3)]


@pytest.fixture
async def resources(docker_settings: Settings) -> AsyncIterator[AppResources]:
    reranker = FakeReranker()
    reranker.scores = {LAMP: 0.8, HUB: 0.7, SHIPPING: 0.1}
    built = build_resources(docker_settings)
    yield replace(built, embedder=TopicEmbedder(), reranker=reranker)
    await built.aclose()


async def test_each_strategy_is_ranked_on_its_own(
    session: AsyncSession, resources: AppResources
) -> None:
    embedder = TopicEmbedder()
    actor = await index_corpus(session, resources, embedder, DATASET)

    run = await run_retrieval(session, resources, embedder, actor, DATASET.questions)

    assert run.ranks == {
        "vector": {"words": 2, "meaning": 1},
        "text": {"words": 1, "meaning": None},
        "hybrid": {"words": 1, "meaning": 1},
        "hybrid+rerank": {"words": 2, "meaning": 1},
    }
    assert run.without_text_match == ["meaning"]
    assert run.best_scores == {"words": 0.8, "meaning": 0.8, "none": 0.8}


async def test_chunk_ids_are_the_same_in_every_run_and_nothing_is_kept(
    session: AsyncSession, resources: AppResources
) -> None:
    async def ids() -> list[object]:
        await index_corpus(session, resources, TopicEmbedder(), DATASET)
        return list(await session.scalars(select(ChunkModel.id).order_by(ChunkModel.id)))

    first = await ids()
    await session.rollback()
    remaining = await session.scalar(
        select(func.count()).select_from(WorkspaceModel).where(WorkspaceModel.name == "evals")
    )
    assert remaining == 0

    assert await ids() == first
    assert len(first) == 3
