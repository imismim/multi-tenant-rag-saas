import json
from typing import Any

from httpx import AsyncClient, Response


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def assert_error(response: Response, status: int, code: str) -> None:
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


async def upload(
    client: AsyncClient,
    workspace_id: str,
    headers: dict[str, str],
    filename: str = "notes.txt",
    content: bytes = b"Some notes.",
    content_type: str = "application/octet-stream",
) -> Response:
    """POST one file as multipart field `file`; the client's content type is deliberately vague."""
    return await client.post(
        f"/workspaces/{workspace_id}/documents",
        files={"file": (filename, content, content_type)},
        headers=headers,
    )


def sse_events(response: Response) -> list[tuple[str, Any]]:
    """The (event name, decoded data) pairs of a server-sent events response."""
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in response.text.removesuffix("\n\n").split("\n\n"):
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events
