"""`Reranker` on the Voyage AI rerank API (`POST {base_url}/rerank`).

The API returns results sorted by score; they are mapped back to the input order by `index`.
The API key is sent in the `Authorization` header only; it never appears in errors or logs,
and neither do the query or the texts.
"""

import math
from collections.abc import Sequence

import httpx

from app.domain.errors import PermanentFailureError, TemporaryFailureError

_UNAVAILABLE = "The reranking service is unavailable."
_REJECTED_KEY = "The reranking service rejected the API key."
_REJECTED_REQUEST = "The reranking service rejected the request."


class VoyageReranker:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/rerank"
        self._model = model
        self._timeout = timeout_seconds

    async def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        try:
            response = await self._client.post(
                self._url,
                json={
                    "query": query,
                    "documents": list(texts),
                    "model": self._model,
                    # Over-long inputs are cut to the model's limits instead of failing.
                    "truncation": True,
                },
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self._timeout,
            )
        except httpx.TransportError as exc:  # timeouts, refused or dropped connections
            raise TemporaryFailureError(_UNAVAILABLE) from exc
        status = response.status_code
        if status == 429 or status >= 500:
            raise TemporaryFailureError(_UNAVAILABLE)
        if status in (401, 403):
            raise PermanentFailureError(_REJECTED_KEY)
        if status != 200:
            raise PermanentFailureError(_REJECTED_REQUEST)
        scores = _scores(response, len(texts))
        if scores is None:
            raise PermanentFailureError(_REJECTED_REQUEST)
        return scores


def _scores(response: httpx.Response, count: int) -> list[float] | None:
    """One finite score per input, in input order; None if the response is not exactly that."""
    try:
        data = response.json()["data"]
        by_index = {item["index"]: item["relevance_score"] for item in data}
    except (ValueError, KeyError, TypeError):
        return None
    if len(data) != count or sorted(by_index) != list(range(count)):
        return None
    scores = [by_index[index] for index in range(count)]
    if not all(
        isinstance(score, int | float) and not isinstance(score, bool) and math.isfinite(score)
        for score in scores
    ):
        return None
    return [float(score) for score in scores]
