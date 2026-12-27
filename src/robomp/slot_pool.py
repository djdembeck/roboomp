from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable

log = logging.getLogger(__name__)
_RECYCLE_RETRY_SECONDS = 5.0


class SlotPool:
    def __init__(self, slot_uids: Iterable[int] = ()) -> None:
        self._slot_uids = tuple(slot_uids)
        if len(self._slot_uids) != len(set(self._slot_uids)):
            raise ValueError("slot UIDs must be unique")

        self._available: asyncio.Queue[int] = asyncio.Queue()
        for slot_uid in self._slot_uids:
            self._available.put_nowait(slot_uid)
        self._checked_out: set[int] = set()
        self._recycling: set[asyncio.Task[None]] = set()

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

    async def recycle(self, slot_uid: int | None, clean: Callable[[int], None]) -> None:
        """Release a slot once `clean(slot_uid)` succeeds; until then it is withheld and cleaned again.

        Returns after the first attempt. A task of its own owns the slot, so a
        cancelled caller neither releases it early nor stops the retries.
        """
        if slot_uid is None:
            self.release(slot_uid)
            return
        tried = asyncio.Event()
        task = asyncio.create_task(self._recycle(slot_uid, clean, tried), name=f"robomp-recycle-{slot_uid}")
        self._recycling.add(task)
        task.add_done_callback(self._recycling.discard)
        await tried.wait()

    async def recycle_idle(self, clean: Callable[[int], None]) -> None:
        """Clean every slot nobody holds before it is handed out, like `recycle`."""
        idle: list[int] = []
        while not self._available.empty():
            idle.append(self._available.get_nowait())
        self._checked_out.update(idle)
        await asyncio.gather(*(self.recycle(slot_uid, clean) for slot_uid in idle))

    async def _recycle(self, slot_uid: int, clean: Callable[[int], None], tried: asyncio.Event) -> None:
        try:
            while True:
                try:
                    await asyncio.to_thread(clean, slot_uid)
                except Exception:
                    log.exception("slot cleanup failed; withholding the slot", extra={"slot_uid": slot_uid})
                else:
                    self.release(slot_uid)
                    return
                tried.set()
                await asyncio.sleep(_RECYCLE_RETRY_SECONDS)
        finally:
            tried.set()
