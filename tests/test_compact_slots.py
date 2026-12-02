"""Compact-mode SlotManager tests: on-demand segments, sizing, slot recycling."""

import os
import uuid

import numpy as np
import pytest

from app import compact
from app.slots import (
    ClaimRejected,
    SlotManager,
    SlotsExhausted,
    STATUS_FREE,
    STATUS_RESERVED,
)


class FakeClock:
    def __init__(self, start: float = 2000.0) -> None:
        self.value = start

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def manager(clock):
    prefix = f"ctest-{uuid.uuid4().hex[:10]}"
    mgr = SlotManager(
        width=8, height=4, capacity=2, prefix=prefix, clock=clock, compact_mode=True
    )
    yield mgr
    mgr.close()


def mask(fill: int) -> np.ndarray:
    return np.full((4, 8), fill, dtype=np.uint8)


def test_free_compact_slots_have_no_segment(manager):
    snap = manager.snapshot()
    assert snap["compact_mode"] is True
    assert snap["compact_cap_bytes"] == 4  # ceil(32 / 8)
    for slot in snap["slots"]:
        assert slot["status"] == STATUS_FREE
        assert slot["segment_size"] == 0
    assert not os.path.exists("/dev/shm") or not [
        n for n in os.listdir("/dev/shm") if n.startswith(manager.prefix)
    ]


def test_reserve_does_not_allocate_segment(manager):
    reservation = manager.reserve()
    slot = manager._slots[reservation.slot_index]
    assert slot.status == STATUS_RESERVED
    assert slot.shm is None
    names = [
        n for n in os.listdir("/dev/shm") if n.startswith(manager.prefix)
    ] if os.path.exists("/dev/shm") else []
    assert names == []


def test_commit_allocates_segment_sized_to_encoding(manager):
    pub = manager.publish(mask(0), ttl_seconds=5, stats={})
    # A 32-pixel flat mask: packed takes 4 bytes, RLE 5, so packed wins but
    # the segment is still far below the cap and allocated only at commit.
    assert pub.segment_size <= compact.max_packed_bytes(32)

    slot = manager._slots[pub.slot_index]
    assert slot.shm is not None
    # Generation-qualified name, not the raw-mode plain slot name.
    assert slot.shm.name == f"{manager.prefix}-{pub.slot_index}-g{slot.generation}"
    assert os.path.exists(f"/dev/shm/{slot.shm.name}")
    assert slot.shm.size == pub.segment_size


def test_rle_is_chosen_when_it_is_smaller(clock):
    # On the production 64x64 geometry a flat mask RLEs into a few bytes.
    prefix = f"rle-{uuid.uuid4().hex[:10]}"
    big = SlotManager(
        width=64, height=64, capacity=1, prefix=prefix, clock=clock, compact_mode=True
    )
    try:
        flat = np.zeros((64, 64), dtype=np.uint8)
        pub = big.publish(flat, ttl_seconds=5, stats={})
        assert pub.encoding == compact.ENCODING_RLE
        assert pub.segment_size <= compact.RLE_BYTES_LIMIT
        claim = big.claim(pub.result_id)
        assert big.drain(pub.result_id, claim.claim_token, chunk_size=99) == flat.tobytes()
    finally:
        big.close()


def test_packed_segment_hits_pixel_over_eight_cap(manager):
    # A high-entropy mask cannot be RLE-eligible; packed must be exactly the
    # ceil(pixels/8) cap bytes.
    rng = np.random.default_rng(0)
    noisy = (rng.random((4, 8)) > 0.3).astype(np.uint8) * 255
    pub = manager.publish(noisy, ttl_seconds=5, stats={})
    assert pub.encoding == compact.ENCODING_PACKED
    assert pub.segment_size == compact.max_packed_bytes(32) == 4


def test_read_chunk_decodes_back_to_original_bytes(manager):
    rng = np.random.default_rng(4)
    noisy = (rng.random((4, 8)) > 0.5).astype(np.uint8) * 255
    pub = manager.publish(noisy, ttl_seconds=5, stats={})
    claim = manager.claim(pub.result_id)
    assert claim.encoding == pub.encoding
    assert claim.segment_size == pub.segment_size
    raw = noisy.tobytes()
    # Every valid offset/length combination reproduces the raw mask window.
    for offset in range(32):
        for length in range(1, 33 - offset):
            got = manager.read_chunk(pub.result_id, claim.claim_token, offset, length)
            assert got == raw[offset : offset + length]


def test_span_reads_are_exact_for_both_encodings(manager):
    bands = np.concatenate(
        [np.full(8, 255 if i % 2 else 0, dtype=np.uint8) for i in range(4)]
    ).reshape(4, 8)
    pub = manager.publish(bands, ttl_seconds=5, stats={})
    claim = manager.claim(pub.result_id)
    raw = bands.tobytes()
    # Chunked drain with a deliberately awkward chunk size must be byte-exact.
    assert manager.drain(pub.result_id, claim.claim_token, chunk_size=7) == raw


def test_rle_span_reads_are_exact_on_large_geometry(clock):
    prefix = f"rlespan-{uuid.uuid4().hex[:10]}"
    big = SlotManager(
        width=64, height=64, capacity=1, prefix=prefix, clock=clock, compact_mode=True
    )
    try:
        bands = np.concatenate(
            [np.full(256, 255 if i % 2 else 0, dtype=np.uint8) for i in range(16)]
        ).reshape(64, 64)
        pub = big.publish(bands, ttl_seconds=5, stats={})
        assert pub.encoding == compact.ENCODING_RLE
        claim = big.claim(pub.result_id)
        raw = bands.tobytes()
        for chunk_size in (1, 7, 63, 512, 4096):
            assert big.drain(pub.result_id, claim.claim_token, chunk_size=chunk_size) == raw
    finally:
        big.close()


def test_claim_digest_is_sha256_of_original_mask(manager):
    import hashlib

    noisy = np.zeros((4, 8), dtype=np.uint8)
    noisy[1, 3] = 255
    pub = manager.publish(noisy, ttl_seconds=5, stats={})
    assert pub.digest == hashlib.sha256(noisy.tobytes()).hexdigest()
    claim = manager.claim(pub.result_id)
    assert claim.digest == pub.digest


def test_release_unlinks_segment_with_the_slot(manager):
    pub = manager.publish(mask(255), ttl_seconds=5, stats={})
    slot = manager._slots[pub.slot_index]
    name = slot.shm.name
    claim = manager.claim(pub.result_id)
    assert manager.release(pub.result_id, claim.claim_token)["released"] is True
    assert not os.path.exists(f"/dev/shm/{name}")
    assert manager.snapshot()["free"] == 2


def test_expiry_reclaims_segment(manager, clock):
    pub = manager.publish(mask(0), ttl_seconds=2, stats={})
    name = manager._slots[pub.slot_index].shm.name
    clock.advance(2.5)
    manager.sweep()
    assert manager.snapshot()["free"] == 2
    assert not os.path.exists(f"/dev/shm/{name}")
    with pytest.raises(ClaimRejected):
        manager.claim(pub.result_id)


def test_idle_claim_reclaims_segment(manager, clock):
    manager.claim_idle_timeout = 3.0
    pub = manager.publish(mask(0), ttl_seconds=10, stats={})
    claim = manager.claim(pub.result_id)
    name = manager._slots[pub.slot_index].shm.name
    clock.advance(4.0)
    manager.sweep()
    assert not os.path.exists(f"/dev/shm/{name}")
    assert manager.snapshot()["free"] == 2
    with pytest.raises(ClaimRejected):
        manager.read_chunk(pub.result_id, claim.claim_token, 0, 4)


def test_slot_reuse_creates_fresh_generation_segment(manager):
    first = manager.publish(mask(0), ttl_seconds=10, stats={})
    first_generation = manager._slots[first.slot_index].generation
    first_claim = manager.claim(first.result_id)
    first_name = manager._slots[first.slot_index].shm.name
    manager.publish(mask(255), ttl_seconds=10, stats={})  # second slot
    manager.release(first.result_id, first_claim.claim_token)
    assert not os.path.exists(f"/dev/shm/{first_name}")

    second = manager.publish(mask(7), ttl_seconds=10, stats={})
    assert second.slot_index == first.slot_index
    reused = manager._slots[second.slot_index]
    new_name = reused.shm.name
    assert new_name != first_name
    assert reused.generation > first_generation
    assert new_name.endswith(f"-g{reused.generation}")
    # A late release with the old token cannot touch the new occupant.
    stale = manager.release(first.result_id, first_claim.claim_token)
    assert stale["released"] is False
    claim2 = manager.claim(second.result_id)
    # Compact storage is binary: any non-zero pixel comes back as a 255 byte.
    assert manager.read_chunk(second.result_id, claim2.claim_token, 0, 32) == b"\xff" * 32
    assert os.path.exists(f"/dev/shm/{new_name}")


def test_full_slots_still_reject_before_inference(manager):
    manager.publish(mask(1), ttl_seconds=10, stats={})
    manager.publish(mask(2), ttl_seconds=10, stats={})
    with pytest.raises(SlotsExhausted):
        manager.reserve()


def test_abort_after_reserve_leaves_no_segment(manager):
    reservation = manager.reserve()
    assert manager.abort(reservation) is True
    names = [n for n in os.listdir("/dev/shm") if n.startswith(manager.prefix)]
    assert names == []
    assert manager.snapshot()["free"] == 2


def test_commit_failure_returns_slot_and_leaves_no_segment(manager):
    reservation = manager.reserve()

    # Wrong-sized mask fails validation before the lock and before any segment
    # is created; matching the raw mode, the caller still aborts the booking.
    bad = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        manager.commit(reservation, bad, ttl_seconds=5, stats={})
    assert manager.abort(reservation) is True
    assert manager.snapshot()["free"] == 2
    names = [n for n in os.listdir("/dev/shm") if n.startswith(manager.prefix)]
    assert names == []
    # The slot is reusable immediately.
    pub = manager.publish(mask(255), ttl_seconds=5, stats={})
    claim = manager.claim(pub.result_id)
    assert manager.read_chunk(pub.result_id, claim.claim_token, 0, 32) == b"\xff" * 32


def test_segment_allocation_failure_returns_slot(manager, monkeypatch):
    import app.slots as slots_module

    reservation = manager.reserve()
    original = slots_module._create_segment

    def boom(name, size):
        raise OSError("simulated shm exhaustion")

    monkeypatch.setattr(slots_module, "_create_segment", boom)
    with pytest.raises(OSError):
        manager.commit(reservation, mask(1), ttl_seconds=5, stats={})
    monkeypatch.setattr(slots_module, "_create_segment", original)
    assert manager.snapshot()["free"] == 2
    names = [n for n in os.listdir("/dev/shm") if n.startswith(manager.prefix)]
    assert names == []
    # A later, healthy commit still works on the returned slot.
    pub = manager.publish(mask(255), ttl_seconds=5, stats={})
    claim = manager.claim(pub.result_id)
    assert manager.read_chunk(pub.result_id, claim.claim_token, 0, 32) == b"\xff" * 32


def test_slow_read_keeps_other_slot_available(manager):
    pub = manager.publish(mask(0), ttl_seconds=10, stats={})
    claim = manager.claim(pub.result_id)
    assert manager.snapshot()["free"] == 1
    # While the first result is held, the empty slot still accepts work.
    other = manager.publish(mask(255), ttl_seconds=10, stats={})
    other_claim = manager.claim(other.result_id)
    first_chunk = manager.read_chunk(pub.result_id, claim.claim_token, 0, 5)
    second_chunk = manager.read_chunk(other.result_id, other_claim.claim_token, 0, 5)
    assert first_chunk == b"\x00" * 5
    assert second_chunk == b"\xff" * 5


def test_close_removes_all_segments(manager):
    pub = manager.publish(mask(0), ttl_seconds=10, stats={})
    name = manager._slots[pub.slot_index].shm.name
    manager.close()
    assert not os.path.exists(f"/dev/shm/{name}")


def test_raw_mode_keeps_one_byte_per_pixel(clock):
    prefix = f"rtest-{uuid.uuid4().hex[:10]}"
    raw_manager = SlotManager(
        width=8, height=4, capacity=2, prefix=prefix, clock=clock, compact_mode=False
    )
    try:
        pub = raw_manager.publish(mask(9), ttl_seconds=5, stats={})
        assert pub.encoding == compact.ENCODING_RAW
        assert pub.segment_size == 32
        claim = raw_manager.claim(pub.result_id)
        assert claim.shm_name == f"{prefix}-{pub.slot_index}"
        assert raw_manager.read_chunk(pub.result_id, claim.claim_token, 0, 32) == b"\x09" * 32
    finally:
        raw_manager.close()
