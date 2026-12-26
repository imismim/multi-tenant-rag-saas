from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from app.adapters.local_file_storage import LocalFileStorage
from app.domain.errors import NotFoundError
from app.domain.ports import FileStorage


async def stream(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


async def failing_stream() -> AsyncIterator[bytes]:
    yield b"partial "
    raise RuntimeError("client went away")


async def read_all(storage: FileStorage, key: str) -> bytes:
    return b"".join([chunk async for chunk in storage.open(key)])


def files_under(root: Path) -> list[Path]:
    return [path for path in root.rglob("*") if path.is_file()]


@pytest.fixture
def storage(tmp_path: Path) -> LocalFileStorage:
    return LocalFileStorage(tmp_path)


async def test_save_open_delete_round_trip(storage: LocalFileStorage, tmp_path: Path) -> None:
    await storage.save("ws/doc", stream(b"hello ", b"world"))

    assert (tmp_path / "ws" / "doc").read_bytes() == b"hello world"
    assert await read_all(storage, "ws/doc") == b"hello world"

    await storage.delete("ws/doc")

    assert files_under(tmp_path) == []


async def test_large_file_is_read_back_in_several_chunks(storage: LocalFileStorage) -> None:
    content = bytes(range(256)) * 1024  # 256 KiB
    await storage.save("ws/doc", stream(content))

    chunks = [chunk async for chunk in storage.open("ws/doc")]

    assert len(chunks) > 1
    assert b"".join(chunks) == content


async def test_saving_again_replaces_the_file(storage: LocalFileStorage) -> None:
    await storage.save("ws/doc", stream(b"old content"))
    await storage.save("ws/doc", stream(b"new"))

    assert await read_all(storage, "ws/doc") == b"new"


async def test_failing_stream_leaves_no_file(storage: LocalFileStorage, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="client went away"):
        await storage.save("ws/doc", failing_stream())

    assert files_under(tmp_path) == []


async def test_failing_stream_keeps_the_previous_file(storage: LocalFileStorage) -> None:
    await storage.save("ws/doc", stream(b"complete"))

    with pytest.raises(RuntimeError):
        await storage.save("ws/doc", failing_stream())

    assert await read_all(storage, "ws/doc") == b"complete"


async def test_open_missing_key_is_not_found(storage: LocalFileStorage) -> None:
    with pytest.raises(NotFoundError):
        await read_all(storage, "ws/missing")


async def test_delete_missing_key_is_silent(storage: LocalFileStorage) -> None:
    await storage.delete("ws/missing")


@pytest.mark.parametrize("key", ["../outside", "ws/../../outside", "/etc/passwd", "", "."])
async def test_keys_outside_the_root_are_rejected(
    storage: LocalFileStorage, tmp_path: Path, key: str
) -> None:
    with pytest.raises(ValueError, match="storage key"):
        await storage.save(key, stream(b"x"))
    with pytest.raises(ValueError, match="storage key"):
        await read_all(storage, key)
    with pytest.raises(ValueError, match="storage key"):
        await storage.delete(key)

    assert not (tmp_path.parent / "outside").exists()
