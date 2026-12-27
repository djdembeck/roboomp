from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable

log = logging.getLogger(__name__)

_CLEANUP_RETRY_SECONDS = 15.0


class SlotPool:
    def __init__(self, slot_uids: Iterable[int] = ()) -> None:
        self._slot_uids = tuple(slot_uids)
        if len(self._slot_uids) != len(set(self._slot_uids)):
            raise ValueError("slot UIDs must be unique")

        self._available: asyncio.Queue[int] = asyncio.Queue()
        for slot_uid in self._slot_uids:
            self._available.put_nowait(slot_uid)
        self._checked_out: set[int] = set()
        self._cleanups: set[asyncio.Task[None]] = set()

    @property
    def slot_uids(self) -> tuple[int, ...]:
        return self._slot_uids

    async def acquire(self) -> int | None:
        if not self._slot_uids:
            return None

        slot_uid = await self._available.get()
        self._checked_out.add(slot_uid)
        return slot_uid

    def release(self, slot_uid: int | None) -> None:
        if not self._slot_uids and slot_uid is None:
            return
        if slot_uid is None or slot_uid not in self._checked_out:
            raise ValueError("slot UID was not acquired")

        self._checked_out.remove(slot_uid)
        self._available.put_nowait(slot_uid)

    async def recycle(self, slot_uid: int | None, clean: Callable[[int | None], None]) -> None:
        """Release a slot once `clean` succeeded, so that nothing of its last task meets the next one.

        A slot that cannot be cleaned stays out of use while a background task
        keeps trying; the caller goes on either way.
        """
        if await self._cleaned(slot_uid, clean):
            self.release(slot_uid)
            return
        task = asyncio.create_task(self._recycle_later(slot_uid, clean), name="robomp-slot-cleanup")
        self._cleanups.add(task)
        task.add_done_callback(self._cleanups.discard)

    async def _recycle_later(self, slot_uid: int | None, clean: Callable[[int | None], None]) -> None:
        while True:
            await asyncio.sleep(_CLEANUP_RETRY_SECONDS)
            if await self._cleaned(slot_uid, clean):
                self.release(slot_uid)
                return

    @staticmethod
    async def _cleaned(slot_uid: int | None, clean: Callable[[int | None], None]) -> bool:
        try:
            await asyncio.to_thread(clean, slot_uid)
        except Exception:
            log.exception("slot cleanup failed; keeping the slot out of use", extra={"slot_uid": slot_uid})
            return False
        return True
