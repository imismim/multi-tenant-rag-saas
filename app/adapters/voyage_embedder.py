"""`Embedder` on the Voyage AI embeddings API (served by the Atlas Embedding and Reranking API).

Plain `httpx`: one POST to `{base_url}/embeddings` per batch of texts. The API key is sent in
the `Authorization` header only; it never appears in errors or logs, and neither do texts.
"""

import math
from collections.abc import Sequence

import httpx

from app.domain.errors import PermanentFailureError, TemporaryFailureError

_UNAVAILABLE = "The embedding service is unavailable."
_REJECTED_KEY = "The embedding service rejected the API key."
_REJECTED_REQUEST = "The embedding service rejected the request."


class VoyageEmbedder:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        api_key: str,
        base_url: str,
        model: str,
        dimension: int,
        batch_size: int,
        timeout_seconds: float,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/embeddings"
        self._model = model
        self._dimension = dimension
        self._batch_size = batch_size
        self._timeout = timeout_seconds

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(await self._embed_batch(batch, input_type="document"))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        [vector] = await self._embed_batch([text], input_type="query")
        return vector

    async def _embed_batch(self, texts: Sequence[str], *, input_type: str) -> list[list[float]]:
        try:
            response = await self._client.post(
                self._url,
                json={
                    "input": list(texts),
                    "model": self._model,
                    "input_type": input_type,
                    "output_dimension": self._dimension,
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
        vectors = self._vectors(response, len(texts))
        if vectors is None:
            raise PermanentFailureError(_REJECTED_REQUEST)
        return vectors

    def _vectors(self, response: httpx.Response, count: int) -> list[list[float]] | None:
        """The response's vectors in input order, or None unless it holds exactly one valid
        vector of the configured dimension for each input."""
        try:
            data = response.json()["data"]
            by_index = {item["index"]: item["embedding"] for item in data}
        except (ValueError, KeyError, TypeError):
            return None
        if len(data) != count or sorted(by_index) != list(range(count)):
            return None
        vectors = [by_index[index] for index in range(count)]
        if not all(self._is_vector(vector) for vector in vectors):
            return None
        return [[float(value) for value in vector] for vector in vectors]

    def _is_vector(self, value: object) -> bool:
        return (
            isinstance(value, list)
            and len(value) == self._dimension
            and all(
                isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)
                for x in value
            )
        )
