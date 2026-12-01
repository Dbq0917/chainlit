import asyncio
import functools
from collections import deque
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

from chainlit.context import context
from chainlit.logger import logger
from chainlit.session import WebsocketSession

if TYPE_CHECKING:
    from chainlit.data.base import BaseDataLayer
    from chainlit.step import StepDict


def queue_until_user_message():
    def decorator(method):
        @functools.wraps(method)
        async def wrapper(self, *args, **kwargs):
            if (
                isinstance(context.session, WebsocketSession)
                and not context.session.has_first_interaction
            ):
                # Queue the method invocation waiting for the first user message
                queues = context.session.thread_queues
                method_name = method.__name__
                if method_name not in queues:
                    queues[method_name] = deque()
                queues[method_name].append((method, self, args, kwargs))

            else:
                # Otherwise, Execute the method immediately
                return await method(self, *args, **kwargs)

        return wrapper

    return decorator


class StepWriteQueue:
    """Per-step FIFO queue of data layer writes.

    Serializes create/update/delete calls for a single step so the creation
    always lands before updates and deletions run last, without blocking the
    emit path. A failed creation is recorded and retried before the next
    write so later updates are not silently dropped.
    """

    def __init__(
        self,
        data_layer: "BaseDataLayer",
        on_persisted: Optional[Callable[[], None]] = None,
    ):
        self.data_layer = data_layer
        self.on_persisted = on_persisted
        self._tail: Optional[asyncio.Task] = None
        self._create_queued = False
        self._created = False
        self._failed_create: Optional[StepDict] = None

    def _enqueue(self, operation: Callable[[], Awaitable[None]]) -> None:
        previous = self._tail

        async def runner():
            if previous is not None:
                try:
                    await previous
                except Exception:
                    pass
            await operation()

        self._tail = asyncio.create_task(runner())

    async def _run_create(self, step_dict: "StepDict") -> None:
        try:
            await self.data_layer.create_step(step_dict)
        except Exception as e:
            # Record the failure so the next write can re-create the step
            # instead of hitting a missing row.
            self._failed_create = step_dict
            logger.error(f"Failed to persist step creation: {e!s}")
        else:
            self._created = True
            self._failed_create = None
            if self.on_persisted:
                self.on_persisted()

    async def _ensure_created(self) -> None:
        if not self._created and self._failed_create is not None:
            await self._run_create(self._failed_create)

    def create(self, step_dict: "StepDict") -> None:
        """Queue the step creation. Only the first call is queued."""
        if self._create_queued:
            return
        self._create_queued = True

        async def operation():
            await self._run_create(step_dict)

        self._enqueue(operation)

    def update(self, step_dict: "StepDict") -> None:
        """Queue a step update, re-creating the step first if needed."""

        async def operation():
            await self._ensure_created()
            try:
                await self.data_layer.update_step(step_dict)
            except Exception as e:
                logger.error(f"Failed to persist step update: {e!s}")

        self._enqueue(operation)

    def delete(self, step_id: str) -> None:
        """Queue a step deletion. Runs after all previous writes."""

        async def operation():
            # Nothing to re-create: the row is about to be deleted anyway.
            self._failed_create = None
            try:
                await self.data_layer.delete_step(step_id)
            except Exception as e:
                logger.error(f"Failed to persist step deletion: {e!s}")

        self._enqueue(operation)

    async def wait(self) -> None:
        """Wait until all queued writes have completed."""
        if self._tail is not None:
            try:
                await self._tail
            except Exception:
                pass
