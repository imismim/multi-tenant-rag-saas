"""`python -m evals.run`: measure retrieval on the eval dataset. See `docs/specs/phase-6.md`."""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

from alembic import command
from alembic.config import Config

from app.core.config import Settings
from app.core.dependencies import build_resources, get_answer_service, get_search_service
from app.services.search import SearchResult, SearchService
from evals.answers import RecordedSearch, answers_report, run_answers
from evals.cache import CachedEmbedder, CachedReranker, EvalError, ResponseCache
from evals.dataset import DatasetError, load_dataset
from evals.report import CHECKED_STRATEGIES, regressions, retrieval_report
from evals.retrieval import index_corpus, metrics, run_retrieval

ROOT = Path(__file__).parent
BASELINE = ROOT / "baseline.json"


def main(argv: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(argv)
    settings = Settings()
    if settings.test_database_url is None:
        sys.stderr.write("TEST_DATABASE_URL must be set.\n")
        return 2
    if options.answers and settings.gemini_api_key is None:
        sys.stderr.write("--answers needs GEMINI_API_KEY.\n")
        return 2
    _migrate(settings.test_database_url)
    # The app's own wiring, but on the test database and always with the reranker.
    settings = settings.model_copy(
        update={"database_url": settings.test_database_url, "rerank_enabled": True}
    )
    try:
        return asyncio.run(_run(settings, options))
    except (DatasetError, EvalError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2


async def _run(settings: Settings, options: argparse.Namespace) -> int:
    dataset = load_dataset(ROOT)
    embeddings = ResponseCache(ROOT / "cache" / "embeddings.jsonl")
    scores = ResponseCache(ROOT / "cache" / "rerank_scores.jsonl")
    live = build_resources(settings)
    embedder = CachedEmbedder(
        embeddings,
        live.embedder,
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
    )
    reranker = CachedReranker(scores, live.reranker, model=settings.rerank_model)
    resources = replace(live, embedder=embedder, reranker=reranker)
    try:
        # Never committed: closing the session rolls everything back.
        async with resources.session_factory() as session:
            actor = await index_corpus(session, resources, embedder, dataset)
            run = await run_retrieval(session, resources, embedder, actor, dataset.questions)
            found: dict[str, SearchResult] = {}
            if options.answers:
                search = get_search_service(session, resources)
                for question in dataset.questions:
                    found[question.text] = await search.search(
                        actor, question.text, settings.chat_context_chunks
                    )
        sys.stdout.write(retrieval_report(run, dataset.questions))
        if options.answers:
            # The stand-in has the one method the answer service calls.
            recorded = cast(SearchService, RecordedSearch(found))
            results = await run_answers(
                get_answer_service(resources, recorded),
                actor,
                dataset.questions,
                progress=sys.stderr.write,
            )
            sys.stdout.write("\n" + answers_report(results))
    finally:
        await resources.aclose()

    if options.prune:
        removed = embeddings.prune() + scores.prune()
        sys.stdout.write(f"\nRemoved {removed} unused cache entries.\n")

    current = metrics(run, [question.id for question in dataset.questions if question.answerable])
    if options.update_baseline:
        accepted = {strategy: current[strategy] for strategy in CHECKED_STRATEGIES}
        BASELINE.write_text(json.dumps(accepted, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write("\nBaseline updated.\n")
    if options.check:
        worse = regressions(current, json.loads(BASELINE.read_text(encoding="utf-8")))
        if worse:
            sys.stderr.write("\nBelow the baseline:\n" + "\n".join(worse) + "\n")
            return 1
        sys.stdout.write("\nNo metric is below the baseline.\n")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument(
        "--check", action="store_true", help="fail if a hybrid metric is below baseline.json"
    )
    baseline.add_argument("--update-baseline", action="store_true", help="write baseline.json")
    parser.add_argument(
        "--answers", action="store_true", help="also answer every question with the chat model"
    )
    parser.add_argument(
        "--prune", action="store_true", help="remove cache entries this run did not use"
    )
    return parser


def _migrate(database_url: str) -> None:
    config = Config(ROOT.parent / "alembic.ini")
    config.attributes["database_url"] = database_url
    config.attributes["configure_logging"] = False
    command.upgrade(config, "head")


if __name__ == "__main__":
    sys.exit(main())
