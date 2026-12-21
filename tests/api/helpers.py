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
