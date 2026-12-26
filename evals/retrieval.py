"""The retrieval run: index the corpus, then rank it for every question with each strategy."""

import hashlib
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from sqlalchemy import Text, Uuid, cast, func, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import AppResources, get_search_service
from app.db.models import ChunkModel
from app.domain.chunking import chunk_pages
from app.domain.entities import ChunkHit, Membership, NewChunk, WorkspaceRole
from app.domain.parsing import extract_pages
from app.domain.ports import Embedder
from app.domain.uploads import CONTENT_TYPES
from app.repositories.chunks import ChunkRepository
from app.repositories.documents import DocumentRepository
from app.repositories.workspaces import WorkspaceRepository
from evals.dataset import Dataset, Question, first_relevant_rank
from evals.metrics import hit_rate, mean_reciprocal_rank

STRATEGIES = ("vector", "text", "hybrid", "hybrid+rerank")
DEPTH = 10  # results ranked per question
METRICS: dict[str, Callable[[Sequence[int | None]], float]] = {
    "hit@1": lambda ranks: hit_rate(ranks, 1),
    "hit@3": lambda ranks: hit_rate(ranks, 3),
    "hit@8": lambda ranks: hit_rate(ranks, 8),
    "mrr@10": lambda ranks: mean_reciprocal_rank(ranks, DEPTH),
}

type Metrics = dict[str, dict[str, float]]  # strategy -> metric name -> value


@dataclass(frozen=True, slots=True)
class RetrievalRun:
    ranks: dict[str, dict[str, int | None]]  # strategy -> id of an answerable question -> rank
    best_scores: dict[str, float]  # question id -> best rerank score, unanswerable ones too
    without_text_match: list[str]  # ids of answerable questions


async def index_corpus(
    session: AsyncSession, resources: AppResources, embedder: Embedder, dataset: Dataset
) -> Membership:
    """Store the corpus in a new workspace, as indexing would; return a member of it."""
    settings = resources.settings
    workspace = await WorkspaceRepository(session).add(name="evals")
    documents, chunks = DocumentRepository(session), ChunkRepository(session)
    content_type = CONTENT_TYPES[".md"]
    for filename, content in dataset.documents.items():
        document_id = uuid.uuid5(uuid.NAMESPACE_URL, filename)
        await documents.add(
            workspace.id,
            document_id=document_id,
            filename=filename,
            content_type=content_type,
            size_bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
            uploaded_by=None,
        )
        pieces = chunk_pages(
            extract_pages(content, content_type),
            size=settings.chunk_size_chars,
            overlap=settings.chunk_overlap_chars,
            max_chunks=settings.max_chunks_per_document,
        )
        vectors = await embedder.embed_documents([piece.text for piece in pieces])
        await chunks.replace(
            workspace.id,
            document_id,
            [
                NewChunk(ordinal=piece.ordinal, page=piece.page, text=piece.text, embedding=vector)
                for piece, vector in zip(pieces, vectors, strict=True)
            ],
        )
    # Equal scores are ordered by chunk id, which is random: fix the ids, or the metrics
    # would differ from run to run.
    name = cast(ChunkModel.document_id, Text) + ":" + cast(ChunkModel.ordinal, Text)
    await session.execute(
        update(ChunkModel)
        .where(ChunkModel.workspace_id == workspace.id)
        .values(id=cast(func.md5(name), Uuid))
        .execution_options(synchronize_session=False)
    )
    return Membership(
        workspace_id=workspace.id,
        user_id=uuid.uuid4(),
        role=WorkspaceRole.MEMBER,
        created_at=datetime.now(UTC),
    )


async def run_retrieval(
    session: AsyncSession,
    resources: AppResources,
    embedder: Embedder,
    actor: Membership,
    questions: Sequence[Question],
) -> RetrievalRun:
    """`resources` holds the adapters search uses, `embedder` among them."""
    settings = resources.settings
    chunks = ChunkRepository(session)
    fused = get_search_service(session, replace(resources, reranker=None))
    reranked = get_search_service(session, resources)
    run = RetrievalRun(
        ranks={strategy: {} for strategy in STRATEGIES}, best_scores={}, without_text_match=[]
    )
    for question in questions:
        after_rerank = (await reranked.search(actor, question.text, DEPTH)).results
        if after_rerank and (score := after_rerank[0].rerank_score) is not None:
            run.best_scores[question.id] = score
        if not question.answerable:
            continue
        by_text = await chunks.text_search(actor.workspace_id, question.text, limit=DEPTH)
        if not by_text:
            run.without_text_match.append(question.id)
        by_vector = await chunks.vector_search(
            actor.workspace_id,
            await embedder.embed_query(question.text),
            limit=DEPTH,
            ef_search=settings.search_hnsw_ef_search,
        )
        before_rerank = (await fused.search(actor, question.text, DEPTH)).results
        rankings: dict[str, list[ChunkHit]] = {
            "vector": by_vector,
            "text": by_text,
            "hybrid": [result.chunk for result in before_rerank],
            "hybrid+rerank": [result.chunk for result in after_rerank],
        }
        for strategy, hits in rankings.items():
            ranked = [(hit.filename, hit.text) for hit in hits]
            run.ranks[strategy][question.id] = first_relevant_rank(question, ranked)
    return run


def metrics(run: RetrievalRun, ids: Sequence[str]) -> Metrics:
    """Every metric of every strategy over the questions `ids`."""
    return {
        strategy: {
            name: round(metric([ranks[id_] for id_ in ids]), 4) for name, metric in METRICS.items()
        }
        for strategy, ranks in run.ranks.items()
    }
