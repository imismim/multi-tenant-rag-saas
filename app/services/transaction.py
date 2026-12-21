from collections.abc import Awaitable, Callable

Callback = Callable[[], Awaitable[None]]


class TransactionHooks:
    """Work to do once the request's transaction has ended, one instance per transaction.

    For side effects outside the database that must follow the transaction's outcome,
    such as removing a stored file. The session dependency (`get_session`) runs
    `committed` after a successful commit and `rolled_back` otherwise.
    Callbacks run after the outcome is decided, so they must handle their own errors.
    """

    def __init__(self) -> None:
        self._after_commit: list[Callback] = []
        self._after_rollback: list[Callback] = []

    def after_commit(self, callback: Callback) -> None:
        self._after_commit.append(callback)

    def after_rollback(self, callback: Callback) -> None:
        self._after_rollback.append(callback)

    async def committed(self) -> None:
        await self._run(self._after_commit)

    async def rolled_back(self) -> None:
        await self._run(self._after_rollback)

    async def _run(self, callbacks: list[Callback]) -> None:
        pending = list(callbacks)
        self._after_commit.clear()
        self._after_rollback.clear()
        for callback in pending:
            await callback()
