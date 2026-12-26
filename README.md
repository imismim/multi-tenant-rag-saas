# Multi-tenant RAG platform

A FastAPI backend where users create workspaces, upload documents (PDF, text, Markdown) and ask
questions that are answered with citations. Each workspace sees only its own documents.

- **Ingestion:** Celery tasks parse, chunk and embed uploads in the background.
- **Retrieval:** vector search (pgvector) and PostgreSQL full-text search, merged with
  Reciprocal Rank Fusion, then reranked.
- **Answers:** streamed as server-sent events, with citations. When the documents do not hold the
  answer, the reply says so.

## Quick start

Needs Docker and Python 3.12.

```bash
cp .env.example .env      # set JWT_SECRET, VOYAGE_API_KEY and GEMINI_API_KEY
pip install -e ".[dev]"
docker compose up -d --build
alembic upgrade head      # creates the tables
```

The API is documented at http://localhost:8000/docs.

> **Do not use real tenant data with a free Gemini key.** Google may use prompts and responses of
> the free tier, which contain parts of the uploaded documents, to improve its products, and human
> reviewers may read them. Real data needs a billed key.

> **A Voyage account without a payment method** allows only 3 requests and 10K tokens per minute.
> Reranking then often fails, and search falls back to the order before reranking.

## Retrieval quality

`python -m evals.run` measures each retrieval strategy on 15 invented documents (85 chunks) in
English and Ukrainian. 40 questions have an answer in them and 8 do not. *hit@k* is the share of
questions with the right chunk among the first k results; *mrr@10* rewards ranking it higher.

| Strategy | hit@1 | hit@3 | hit@8 | mrr@10 |
| --- | --- | --- | --- | --- |
| vector | 0.800 | 0.925 | 0.975 | 0.868 |
| text | 0.025 | 0.025 | 0.025 | 0.025 |
| hybrid | 0.800 | 0.925 | 0.975 | 0.868 |
| **hybrid+rerank** (used by the app) | 0.900 | 1.000 | 1.000 | 0.950 |

- **Reranking** gives the largest gain.
- **Full-text search** contributes almost nothing to natural questions: it needs every word of the
  question in one chunk, which happened for 1 question of 40.
- **Matching any word instead was tried and rejected.** Common words flood the ranking, so hybrid
  got worse, and reranking made up for it without ending any higher:

| Full-text matching | text mrr@10 | hybrid mrr@10 | hybrid+rerank mrr@10 |
| --- | --- | --- | --- |
| every word (kept) | 0.025 | 0.868 | 0.950 |
| any word, `ts_rank_cd` | 0.376 | 0.588 | 0.950 |
| any word, `ts_rank` | 0.646 | 0.694 | 0.950 |

The dataset is small (one question is 2.5 points of hit rate) and was written together with the
system. The numbers compare strategies; they do not predict production quality.

Answer quality has not been measured yet: a full `--answers` run calls the chat model up to 44
times, and Gemini's free tier allowed 20 requests per day for the default model in December 2026.

### Running the evals

```bash
python -m evals.run                     # recorded API responses, no key needed
python -m evals.run --check             # fail if a hybrid metric is below the baseline (CI)
python -m evals.run --update-baseline   # accept the current numbers
python -m evals.run --answers           # also check the chat model's answers; needs GEMINI_API_KEY
```

They run on `TEST_DATABASE_URL` (the `db` container) in a transaction that is rolled back. Changed settings or texts need
`VOYAGE_API_KEY` to record new responses. See [the spec](docs/specs/phase-6.md).
