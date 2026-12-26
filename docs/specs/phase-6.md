# Phase 6 spec: evaluation

Goal: `python -m evals.run` measures retrieval quality per strategy on a fixed dataset, so that
retrieval changes are decided by numbers. The first such change, full-text matching, is part of
this phase. The results table goes in the README.

Branch: `feature/evals` (from `develop`).

## Decisions (from the spec interview, 2026-12-22)

| Topic | Decision |
|---|---|
| Corpus | Invented documents about a fictional company, mostly English, some Ukrainian; committed |
| Scope | Retrieval metrics per strategy, plus an optional answer run with rule-based checks; no LLM judge |
| Full-text search | Measure the baseline, then try matching any word; keep it only if it helps (rule below) |
| API limits | Embeddings and rerank scores are cached in the repo; repeat runs need no key |

## Layout

```
evals/
  corpus/          # 15 Markdown documents
  questions.toml   # the dataset
  cache/           # recorded embeddings and rerank scores
  baseline.json    # accepted metrics, compared by --check
  dataset.py  metrics.py  cache.py  retrieval.py  report.py  answers.py  run.py
tests/evals/
```

`evals` is a consumer of `app`; nothing in `app` imports it. No new dependencies: TOML is read
with `tomllib`.

## Dataset

- **Corpus:** 15 documents, 85 chunks in total at the default chunk size. Several cover neighbouring topics (for example two return policies for different
  regions), so that finding the right chunk is not trivial. About 3 are in Ukrainian.
- **Questions:** 40 answerable and 8 unanswerable. Of the answerable ones, about 26 are English,
  8 Ukrainian about Ukrainian documents, and 6 ask in one language about a document in the other.
  Some use the document's words, some paraphrase, some look for an exact term such as a part number.
- The unanswerable questions are half off-topic, half about the company but not covered.

```toml
[[question]]
id = "returns-eu-window"
text = "How long do EU customers have to send a lamp back?"
document = "returns-eu.md"
evidence = "within 23 days of delivery"   # exact quote; omitted when unanswerable
facts = [["23"]]                          # answer run: one alternative of each group must appear
tags = ["en", "paraphrase"]
```

**Relevance is labelled by quote, not by chunk id**, so labels survive a change of chunk size: a
chunk is relevant if it comes from `document` and contains `evidence` (whitespace normalized).
Quotes are at most 150 characters, shorter than the chunk overlap. Tests check that every quote
exists in its document and in at least one chunk at the default settings.

## Retrieval run (default)

1. Open one transaction on `TEST_DATABASE_URL`, create a workspace, chunk and embed the corpus
   with the app's own code and settings, and store it through the repositories.
2. Run every question through each strategy.
3. Roll back. Nothing stays in the database.

Equal scores are ordered by chunk id, which is random, so the run gives chunks fixed ids inside
its transaction; otherwise the metrics would change from run to run.

| Strategy | How |
|---|---|
| `vector` | `ChunkRepository.vector_search` |
| `text` | `ChunkRepository.text_search` |
| `hybrid` | `SearchService` without a reranker |
| `hybrid+rerank` | `SearchService` with the reranker, as in production |

Metrics over the answerable questions: hit rate at 1, 3 and 8 (8 is what chat uses) and MRR at 10.
Also printed: the same per language group, the questions each strategy missed, and how many
questions got no full-text match at all.

**Relevance threshold:** for `CHAT_MIN_RERANK_SCORE`, the run prints the best rerank score of
answerable and unanswerable questions, and how many of each a few thresholds would refuse. The
0.4 default changes only if another value is clearly better.

Options: `--check` exits with an error if a metric of `hybrid` or `hybrid+rerank` is below
`baseline.json`; `--update-baseline` writes it. CI runs `--check`.

## Cache

- `CachedEmbedder` and `CachedReranker` wrap the ports. The key is a hash of model, input type,
  dimension and text (for reranking: model, query and text), so changed settings or texts miss
  the cache instead of returning stale values.
- On a miss with `VOYAGE_API_KEY` set, the real adapter is called, retried when the rate
  limit is hit, and the result is saved at once: an interrupted run continues where it stopped.
  Without a key a miss is an error that says so; CI has no key.
- Vectors are stored as 32-bit floats. Entries a run no longer uses are removed with `--prune`.

- A failed rerank stops the run. `SearchService` would otherwise fall back to the fused order and
  the run would record wrong numbers for `hybrid+rerank`.

**Rate limit (checked 2026-12-22):** without a payment method Voyage allows 3 requests and 10K
tokens per minute, and refuses a rerank of 40 chunks outright. Decision: add a payment method.
The running app is affected as well: until then its reranking fails and search returns the fused
order.

## Answer run (`--answers`)

Runs every question through `AnswerService` with the real Gemini model; needs `GEMINI_API_KEY`.
Not cached, not in CI, because answers vary between runs. Only the invented corpus is sent.

| Check | Passes when |
|---|---|
| Citation | a cited chunk contains the evidence |
| Facts | every group in `facts` has an alternative in the answer (case-insensitive) |
| Refusal | an unanswerable question gets `insufficient_context`, and an answerable one does not |

Temporary model failures are retried a few times and then reported as errors, separately from
wrong answers.

## Full-text change

Today every word of the question must appear in a chunk. The candidate matches chunks with **any**
word and lets the ranking sort them.

- **Kept if** `hybrid` MRR at 10 improves and `hybrid+rerank` hit rate at 8 does not drop.
  Otherwise the code stays as it is and the README reports what was tried.
- **Trade-off if kept:** `/search` loses web search syntax (quoted phrases, `-word`, `or`),
  because "any word" and "not this word" do not combine sensibly.
- No migration: the `tsv` column stays the same. Before and after numbers go in the PR.

## README

A first, short `README.md`: what the project is, how to start it, the results table with the
command that produces it, and the Gemini free-tier data warning promised in Phase 5. The
architecture diagram and full guide stay in Phase 7.

## Limits of these numbers

85 chunks and 48 questions show large differences, not small ones: one question is 2.5
points of hit rate. The dataset is written by the same author as the system and is also used to
choose the full-text variant, so the results compare strategies; they do not predict production
quality.

## Tests (test-first)

- Unit: metrics on hand-computed rankings; dataset validation (missing quote, duplicate id,
  unknown document); relevance matching; cache hit, miss, miss without a key, interrupted run;
  answer checks; `--check` passing and failing.
- DB-backed: the run over a tiny corpus with fakes gives the expected table and leaves no rows
  behind; if the full-text change is kept, repository tests for any-word matching, ranking and
  workspace isolation.

## Out of scope

LLM-judged answers; comparing embedding models or chunk sizes (the tool allows it later);
language-specific stemming; evals on real user data.

## Definition of done

- `python -m evals.run` prints metrics per strategy, without an API key, from the committed cache.
- The full-text decision is made by the rule above, with before and after numbers.
- One answer run is recorded in the README.
- The README has the results table; CI runs `--check`; the full check passes.
