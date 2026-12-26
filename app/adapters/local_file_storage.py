"""`FileStorage` on the local filesystem: one file per key under a root directory.

Blocking file I/O runs in worker threads (`asyncio.to_thread`) to keep the event loop free.
"""

import asyncio
import os
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import BinaryIO

from app.domain.errors import NotFoundError

READ_CHUNK_BYTES = 64 * 1024


def _create_temp_file(path: Path) -> tuple[BinaryIO, Path]:
    """An empty temp file next to `path`, so the final rename stays on one filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    return os.fdopen(fd, "wb"), Path(temp_name)


def _commit(file: BinaryIO, temp_path: Path, path: Path) -> None:
    file.flush()
    os.fsync(file.fileno())
    file.close()
    temp_path.replace(path)  # atomic: readers see the old file or the new one, never a part


def _discard(file: BinaryIO, temp_path: Path) -> None:
    file.close()
    temp_path.unlink(missing_ok=True)


class LocalFileStorage:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    async def save(self, key: str, chunks: AsyncIterator[bytes]) -> None:
        path = self._path(key)
        file, temp_path = await asyncio.to_thread(_create_temp_file, path)
        try:
            async for chunk in chunks:
                await asyncio.to_thread(file.write, chunk)
            await asyncio.to_thread(_commit, file, temp_path, path)
        except BaseException:  # also on cancellation: never leave a partial file behind
            await asyncio.to_thread(_discard, file, temp_path)
            raise

    async def open(self, key: str) -> AsyncIterator[bytes]:
        path = self._path(key)
        try:
            file = await asyncio.to_thread(path.open, "rb")
        except FileNotFoundError as exc:
            raise NotFoundError("File not found.") from exc
        try:
            while chunk := await asyncio.to_thread(file.read, READ_CHUNK_BYTES):
                yield chunk
        finally:
            file.close()

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._path(key).unlink, missing_ok=True)

    def _path(self, key: str) -> Path:
        """The file for `key`; keys that would resolve outside the root are rejected."""
        path = (self._root / key).resolve()
        if path == self._root or not path.is_relative_to(self._root):
            raise ValueError("Invalid storage key: it must name a file inside the storage root.")
        return path
