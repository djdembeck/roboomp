from __future__ import annotations

import asyncio
import threading

import pytest

from robomp import slot_pool
from robomp.slot_pool import SlotPool


@pytest.mark.asyncio
async def test_empty_pool_is_noop() -> None:
    pool = SlotPool()

    assert await pool.acquire() is None
    pool.release(None)


@pytest.mark.asyncio
async def test_acquire_release_reuses_uid() -> None:
    pool = SlotPool([2001])

    assert await pool.acquire() == 2001
    pool.release(2001)

    assert await pool.acquire() == 2001


@pytest.mark.asyncio
async def test_double_release_rejected() -> None:
    pool = SlotPool([2001])

    slot_uid = await pool.acquire()
    pool.release(slot_uid)

    with pytest.raises(ValueError, match="not acquired"):
        pool.release(slot_uid)


def test_duplicate_slots_rejected() -> None:
    with pytest.raises(ValueError, match="unique"):
        SlotPool([2001, 2001])


@pytest.mark.asyncio
async def test_cancelled_recycle_still_retries_a_failed_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(slot_pool, "_RECYCLE_RETRY_SECONDS", 0.01)
    pool = SlotPool([2001])
    uid = await pool.acquire()
    started, finish = threading.Event(), threading.Event()
    attempts: list[int] = []

    def clean(slot_uid: int) -> None:
        attempts.append(slot_uid)
        started.set()
        assert finish.wait(5)
        if len(attempts) < 3:
            raise RuntimeError("process will not die")

    caller = asyncio.create_task(pool.recycle(uid, clean))
    await asyncio.to_thread(started.wait, 5)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(pool.acquire(), timeout=0.05)

    finish.set()
    assert await asyncio.wait_for(pool.acquire(), timeout=2) == 2001
    assert attempts == [2001] * 3


@pytest.mark.asyncio
async def test_concurrent_acquire_waits_until_release() -> None:
    pool = SlotPool([2001])

    first_slot_uid = await pool.acquire()
    second_acquire = asyncio.create_task(pool.acquire())
    await asyncio.sleep(0)

    assert not second_acquire.done()

    pool.release(first_slot_uid)

    assert await second_acquire == 2001
